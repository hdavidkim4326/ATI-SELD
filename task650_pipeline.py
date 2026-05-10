#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from eval_task640 import build_gaps, compare_refs, pick_device, switch_cost_suffix
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    Task640Model,
    action_meta_from_dataset,
    apply_absolute_action,
    build_context_vector,
    export_rollouts,
    previous_yaw_index,
    summarize_rollouts,
)
from task642_pipeline import Task642Gate, base_feature_vector, standardize, subset_lists


EPS = 1e-8


def latest_matching_path(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


def latest_full_checkpoint(teacher_task_id):
    pattern = os.path.join(
        os.getcwd(),
        'policy_models',
        f'task640v2_both_full_t{teacher_task_id}_*',
        'best.pt',
    )
    return latest_matching_path(pattern)


def latest_full_smallval_summary(teacher_task_id):
    pattern = os.path.join(
        os.getcwd(),
        'policy_eval',
        f'task640v2_both_full_t{teacher_task_id}_*_smallval8',
        'summary.json',
    )
    return latest_matching_path(pattern)


def default_paths(run_mode, teacher_task_id):
    run_mode = str(run_mode or 'smoke')
    teacher_task_id = str(teacher_task_id)
    latest_full_ckpt = latest_full_checkpoint(teacher_task_id)
    fallback_ckpt = (
        f'policy_models/task640v2_both_both_smallval_t{teacher_task_id}/best.pt'
        if run_mode == 'smallval'
        else f'policy_models/task640v2_both_both_smoke_t{teacher_task_id}/best.pt'
    )
    base_checkpoint = latest_full_ckpt or fallback_ckpt
    latest_smallval_summary = latest_full_smallval_summary(teacher_task_id)
    if run_mode == 'smallval':
        return {
            'dataset_path': '/tmp/task640_smalltrain2_smallval8.pt',
            'subset_manifest': 'policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json',
            'base_checkpoint': base_checkpoint,
            'task634_ref': 'policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json',
            'task635_ref': 'policy_eval/task635_smoke635_smallval8/summary_with_induced.json',
            'task636_ref': 'policy_eval/task636_smallval636v2/summary.json',
            'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
            'task640v3_ref': 'policy_eval/task640v3_task640v3_smallval_t612/summary.json',
            'task640v2_ref': latest_smallval_summary or 'policy_eval/task640v2_both_both_smallval_t612_reval/summary.json',
        }
    return {
        'dataset_path': '/tmp/task640_smoke.pt',
        'subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'base_checkpoint': base_checkpoint,
        'task634_ref': 'policy_eval/task634_smoke634_smoke/summary.json',
        'task635_ref': 'policy_eval/task635_smoke635/summary.json',
        'task636_ref': 'policy_eval/task636_smoke636/summary.json',
        'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
        'task640v3_ref': 'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
    }


def ref_subset_tag(subset_tag):
    subset_tag = str(subset_tag or '')
    if 'smallval8' in subset_tag:
        return 'smallval8'
    if 'smoke' in subset_tag:
        return 'smoke'
    return subset_tag


def load_task640_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return checkpoint, model


def select_base_action(score, prev_action_id, switch_cost):
    penalized = np.asarray(score, dtype=np.float32).copy()
    for action_id in range(int(penalized.shape[0])):
        if action_id != int(prev_action_id):
            penalized[action_id] -= float(switch_cost)
    return int(np.argmax(penalized))


def circular_distance(a, b, nb_bins):
    diff = abs(int(a) - int(b))
    return float(min(diff, int(nb_bins) - diff))


def stable_entropy(scores):
    scores = np.asarray(scores, dtype=np.float32)
    centered = scores - float(np.max(scores))
    prob = np.exp(centered)
    prob = prob / max(float(np.sum(prob)), EPS)
    return float(-(prob * np.log2(prob + EPS)).sum())


def residual_feature_vector(context, score, base_action, prev_action_id):
    base_feat = base_feature_vector(context, score, base_action)
    prev_onehot = np.zeros((int(score.shape[0]),), dtype=np.float32)
    prev_onehot[int(prev_action_id)] = 1.0
    extra = np.asarray([
        float(base_action == 0),
        float(prev_action_id == 0),
    ], dtype=np.float32)
    return np.concatenate([base_feat, prev_onehot, extra], axis=0).astype(np.float32)


def simulator_file_payload(file_id, file_entry, meta, model, device):
    nb_segments = int(file_entry['task640_patch'].shape[0])
    nb_prev = int(file_entry['task640_prev_yaw_rad'].shape[0])
    action_dim = int(file_entry['task640_action_utilities_raw'].shape[-1])
    context0 = build_context_vector(file_entry, 0, 0, meta, state_variant='task640_base', state_config=None)
    context_dim = int(context0.shape[0])
    context_table = np.zeros((nb_segments, nb_prev, context_dim), dtype=np.float32)
    score_table = np.zeros((nb_segments, nb_prev, action_dim), dtype=np.float32)

    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            context_np = build_context_vector(file_entry, seg_idx, prev_idx, meta, state_variant='task640_base', state_config=None)
            patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][seg_idx], dtype=np.float32)).unsqueeze(0).to(device)
            context = torch.from_numpy(context_np).unsqueeze(0).to(device)
            with torch.no_grad():
                score = model(patch, context)[0].detach().cpu().numpy().astype(np.float32)
            context_table[seg_idx, prev_idx] = context_np
            score_table[seg_idx, prev_idx] = score

    return {
        'file_id': file_id,
        'split': file_entry['split'],
        'segment_idx': np.asarray(file_entry['segment_idx'], dtype=np.int64),
        'start_label_frame': np.asarray(file_entry['start_label_frame'], dtype=np.int64),
        'start_time_s': np.asarray(file_entry['start_time_s'], dtype=np.float32),
        'duration_frames': np.asarray(file_entry['duration_frames'], dtype=np.int64),
        'teacher_yaw_bin': np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64),
        'teacher_yaw_rad': np.asarray(file_entry['teacher_yaw_rad'], dtype=np.float32),
        'ambiguity': np.asarray(file_entry['ambiguity'], dtype=np.float32),
        'l3_conf': np.asarray(file_entry['l3_conf'], dtype=np.float32),
        'task640_prev_yaw_deg': np.asarray(file_entry['task640_prev_yaw_deg'], dtype=np.float32),
        'task640_prev_yaw_rad': np.asarray(file_entry['task640_prev_yaw_rad'], dtype=np.float32),
        'task640_prev_yaw_bin': np.asarray(file_entry['task640_prev_yaw_bin'], dtype=np.int64),
        'task640_action_utilities_raw': np.asarray(file_entry['task640_action_utilities_raw'], dtype=np.float32),
        'task640_teacher_top1_action': np.asarray(file_entry['task640_teacher_top1_action'], dtype=np.int64),
        'task640_teacher_top2_action': np.asarray(file_entry['task640_teacher_top2_action'], dtype=np.int64),
        'task640_teacher_top1_margin': np.asarray(file_entry['task640_teacher_top1_margin'], dtype=np.float32),
        'task640_teacher_top1_hold_margin': np.asarray(file_entry['task640_teacher_top1_hold_margin'], dtype=np.float32),
        'task640_hold_near_best': np.asarray(file_entry['task640_hold_near_best'], dtype=np.int64),
        'task640_best_gain': np.asarray(file_entry['task640_best_gain'], dtype=np.float32),
        'teacher_best_loss': np.asarray(file_entry.get('teacher_best_loss', np.zeros((nb_segments,), dtype=np.float32)), dtype=np.float32),
        'teacher_second_loss': np.asarray(file_entry.get('teacher_second_loss', np.zeros((nb_segments,), dtype=np.float32)), dtype=np.float32),
        'teacher_loss_margin': np.asarray(file_entry.get('teacher_loss_margin', np.zeros((nb_segments,), dtype=np.float32)), dtype=np.float32),
        'teacher_is_silence_hold': np.asarray(file_entry.get('teacher_is_silence_hold', np.zeros((nb_segments,), dtype=np.int64)), dtype=np.int64),
        'context_table': context_table,
        'score_table': score_table,
    }


def build_simulator(args):
    device = pick_device(args.device)
    checkpoint, model = load_task640_model(args.base_checkpoint, device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    subset_info = subset_lists(dataset_payload, args.subset_manifest)
    target_file_ids = sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids']))
    files = {}
    for file_id in target_file_ids:
        files[file_id] = simulator_file_payload(file_id, dataset_payload['files'][file_id], dataset_payload['meta'], model, device)

    sim_payload = {
        'meta': dataset_payload['meta'],
        'teacher_task_id': str(args.teacher_task_id),
        'dataset_path': args.dataset_path,
        'subset_manifest': args.subset_manifest,
        'subset_tag': subset_info['tag'],
        'base_checkpoint': args.base_checkpoint,
        'base_switch_cost': float(args.base_switch_cost),
        'checkpoint_meta': {
            'variant': checkpoint.get('variant'),
            'objective': checkpoint.get('objective'),
            'job_id': checkpoint.get('job_id'),
            'state_variant': checkpoint.get('state_variant'),
            'hidden_dim': checkpoint.get('hidden_dim'),
        },
        'teacher_source': dataset_payload.get('meta', {}).get('teacher_source', 'exported'),
        'strong_teacher_yaw_deg': dataset_payload.get('meta', {}).get('strong_teacher_yaw_deg', []),
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'files': files,
    }
    ensure_dir(os.path.dirname(args.output_path))
    torch.save(sim_payload, args.output_path)
    summary = {
        'task': 'task650',
        'purpose': 'Deterministic residual simulator for KEEP_BASE vs OVERRIDE_HOLD planning on top of task640v2_both',
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'base_switch_cost': float(args.base_switch_cost),
        'teacher_source': sim_payload['meta'].get('teacher_source', 'exported'),
        'strong_teacher_yaw_deg': sim_payload['meta'].get('strong_teacher_yaw_deg', []),
        'subset_tag': subset_info['tag'],
        'num_files': len(files),
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'num_states': int(sum(v['score_table'].shape[0] * v['score_table'].shape[1] * v['score_table'].shape[2] for v in files.values())),
        'simulator_definition': {
            'state': ['file_id', 'segment_idx', 'prev_yaw_idx', 'prev_action_id', 'task640_base_context', 'base_score_vector'],
            'action_space': ['KEEP_BASE', 'OVERRIDE_HOLD'],
            'transition': 'deterministic; KEEP_BASE follows base action transition, OVERRIDE_HOLD keeps previous yaw and sets previous action to hold',
            'reward': 'utility(final_action) - utility(base_action)',
        },
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task650 Simulator\n\n')
        fid.write('- dataset_path: `{}`\n'.format(args.dataset_path))
        fid.write('- base_checkpoint: `{}`\n'.format(args.base_checkpoint))
        fid.write('- base_switch_cost: `{}`\n'.format(args.base_switch_cost))
        fid.write('- subset_tag: `{}`\n'.format(subset_info['tag']))
        fid.write('- num_files: `{}`\n'.format(len(files)))
        fid.write('- train_file_ids: `{}`\n'.format(', '.join(subset_info['train_file_ids'])))
        fid.write('- val_file_ids: `{}`\n'.format(', '.join(subset_info['val_file_ids'])))
        fid.write('- simulator_action_space: `KEEP_BASE, OVERRIDE_HOLD`\n')
        fid.write('- reward: `utility(final_action) - utility(base_action)`\n')
    print(json.dumps({
        'simulator_path': args.output_path,
        'num_files': len(files),
        'subset_tag': subset_info['tag'],
    }, indent=2))


def next_state_from_action(action_id, prev_idx, action_meta, prev_yaw_candidates_rad):
    action_id = int(action_id)
    if int(action_meta['is_hold'][action_id]) == 1:
        return int(prev_idx), 0
    yaw_rad = float(action_meta['yaw_rad'][action_id])
    next_prev_idx = previous_yaw_index(yaw_rad, prev_yaw_candidates_rad)
    return int(next_prev_idx), int(action_id)


def planner_tables(file_payload, meta, switch_cost):
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    utility_table = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)

    values = np.zeros((nb_segments + 1, nb_prev, nb_actions), dtype=np.float32)
    policy = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    base_action_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    hold_gain_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)

    for seg_idx in range(nb_segments - 1, -1, -1):
        for prev_idx in range(nb_prev):
            score = score_table[seg_idx, prev_idx]
            utility = utility_table[seg_idx, prev_idx]
            for prev_action_id in range(nb_actions):
                base_action = select_base_action(score, prev_action_id, switch_cost)
                base_action_table[seg_idx, prev_idx, prev_action_id] = base_action
                hold_gain = float(utility[0] - utility[base_action])
                hold_gain_table[seg_idx, prev_idx, prev_action_id] = hold_gain
                next_keep_prev_idx, next_keep_prev_action = next_state_from_action(base_action, prev_idx, action_meta, prev_yaw_candidates_rad)
                keep_value = float(values[seg_idx + 1, next_keep_prev_idx, next_keep_prev_action])
                hold_value = hold_gain + float(values[seg_idx + 1, prev_idx, 0])
                if hold_value > keep_value:
                    values[seg_idx, prev_idx, prev_action_id] = hold_value
                    policy[seg_idx, prev_idx, prev_action_id] = 1
                else:
                    values[seg_idx, prev_idx, prev_action_id] = keep_value
                    policy[seg_idx, prev_idx, prev_action_id] = 0
    init_prev_idx = previous_yaw_index(0.0, prev_yaw_candidates_rad)
    return {
        'value_table': values,
        'policy_table': policy,
        'base_action_table': base_action_table,
        'hold_gain_table': hold_gain_table,
        'initial_return_gain': float(values[0, init_prev_idx, 0]),
        'initial_prev_idx': int(init_prev_idx),
    }


@dataclass
class RolloutBundle:
    result: RolloutResult
    total_gain: float
    override_rate: float
    override_count: int
    override_nonzero: bool


def rollout_from_tables(
    file_id,
    file_payload,
    meta,
    plan_tables_payload,
    switch_cost,
    mode='base',
    residual_model=None,
    mean=None,
    std=None,
    threshold=0.5,
):
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    base_action_table = np.asarray(plan_tables_payload['base_action_table'], dtype=np.int64)
    policy_table = np.asarray(plan_tables_payload['policy_table'], dtype=np.int64)
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    utility_table = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    nb_segments = int(score_table.shape[0])
    nb_bins = int(meta['nb_bins'])
    bin_step_deg = float(meta['bin_step_deg'])

    prev_idx = int(plan_tables_payload['initial_prev_idx'])
    prev_action_id = 0
    prev_yaw_rad = 0.0
    rows = []
    pred_action_ids = []
    target_action_ids = []
    pred_yaw_rad = []
    target_yaw_rad = []
    pred_yaw_bins = []
    target_yaw_bins = []
    pred_entropy = []
    pred_scores = []
    teacher_utility_raw = []
    teacher_margin = []
    teacher_hold_margin = []
    teacher_hold_near_best = []
    teacher_hold_activation = []
    teacher_top2_action_ids = []
    teacher_best_gain = []
    teacher_ambiguity = []
    teacher_prev_yaw_distance_bins = []
    total_gain = 0.0
    override_count = 0
    override_possible = 0

    for seg_idx in range(nb_segments):
        score = score_table[seg_idx, prev_idx]
        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
        if mode == 'base':
            residual_action = 0
            residual_prob = 0.0
        elif mode == 'planner':
            residual_action = int(policy_table[seg_idx, prev_idx, prev_action_id])
            residual_prob = float(residual_action)
        elif mode == 'imitation':
            feat = residual_feature_vector(
                np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32),
                score,
                base_action,
                prev_action_id,
            )
            feat = ((feat - mean) / std).astype(np.float32)
            with torch.no_grad():
                x = torch.from_numpy(feat).unsqueeze(0).to(next(residual_model.parameters()).device)
                residual_prob = float(torch.sigmoid(residual_model(x)[0, 0]).item())
            residual_action = int(residual_prob >= float(threshold))
        else:
            raise ValueError(f'Unsupported rollout mode: {mode}')

        final_action = 0 if (residual_action == 1 and base_action != 0) else base_action
        override_count += int(residual_action == 1 and base_action != 0)
        override_possible += int(base_action != 0)
        gain = float(utility_table[seg_idx, prev_idx, final_action] - utility_table[seg_idx, prev_idx, base_action])
        total_gain += gain

        yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(final_action, prev_yaw_rad, action_meta, bin_step_deg, nb_bins)
        target_action = int(file_payload['task640_teacher_top1_action'][seg_idx, prev_idx])
        target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
            target_action,
            float(file_payload['task640_prev_yaw_rad'][prev_idx]),
            action_meta,
            bin_step_deg,
            nb_bins,
        )
        prob = np.exp(score - float(np.max(score)))
        prob = prob / (float(np.sum(prob)) + EPS)
        entropy = float(-(prob * np.log2(prob + EPS)).sum())
        teacher_hold_nb = int(file_payload['task640_hold_near_best'][seg_idx, prev_idx])
        teacher_prev_dist = circular_distance(file_payload['task640_prev_yaw_bin'][prev_idx], file_payload['teacher_yaw_bin'][seg_idx], nb_bins)
        row = {
            'file_id': file_id,
            'segment_idx': int(file_payload['segment_idx'][seg_idx]),
            'start_label_frame': int(file_payload['start_label_frame'][seg_idx]),
            'start_time_s': float(file_payload['start_time_s'][seg_idx]),
            'duration_frames': int(file_payload['duration_frames'][seg_idx]),
            'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
            'prev_yaw_bin': int(file_payload['task640_prev_yaw_bin'][prev_idx]),
            'base_action_id': int(base_action),
            'base_action': action_meta['names'][base_action],
            'residual_action': 'OVERRIDE_HOLD' if residual_action == 1 else 'KEEP_BASE',
            'residual_prob': float(residual_prob),
            'chosen_action_id': int(final_action),
            'chosen_action': action_meta['names'][final_action],
            'target_action_id': int(target_action),
            'target_action': action_meta['names'][target_action],
            'yaw_rad': float(yaw_rad),
            'yaw_deg': float(yaw_deg),
            'yaw_bin': int(yaw_bin),
            'target_yaw_rad': float(target_yaw_ref),
            'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
            'target_yaw_bin': int(target_yaw_bin_ref),
            'reward_gain': float(gain),
            'top1_top2_margin': float(file_payload['task640_teacher_top1_margin'][seg_idx, prev_idx]),
            'top1_hold_margin': float(file_payload['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
            'hold_near_best': teacher_hold_nb,
            'conditional_hold_activation': 0,
            'pred_entropy': entropy,
        }
        for action_name, action_score in zip(action_meta['names'], score.tolist()):
            row[f'score_{action_name}'] = float(action_score)
        rows.append(row)

        pred_action_ids.append(int(final_action))
        target_action_ids.append(int(target_action))
        pred_yaw_rad.append(float(yaw_rad))
        target_yaw_rad.append(float(file_payload['teacher_yaw_rad'][seg_idx]))
        pred_yaw_bins.append(int(yaw_bin))
        target_yaw_bins.append(int(file_payload['teacher_yaw_bin'][seg_idx]))
        pred_entropy.append(entropy)
        pred_scores.append(np.asarray(score, dtype=np.float32))
        teacher_utility_raw.append(np.asarray(utility_table[seg_idx, prev_idx], dtype=np.float32))
        teacher_margin.append(float(file_payload['task640_teacher_top1_margin'][seg_idx, prev_idx]))
        teacher_hold_margin.append(float(file_payload['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]))
        teacher_hold_near_best.append(teacher_hold_nb)
        teacher_hold_activation.append(0)
        teacher_top2_action_ids.append(int(file_payload['task640_teacher_top2_action'][seg_idx, prev_idx]))
        teacher_best_gain.append(float(file_payload['task640_best_gain'][seg_idx, prev_idx]))
        teacher_ambiguity.append(float(file_payload['ambiguity'][seg_idx]))
        teacher_prev_yaw_distance_bins.append(float(teacher_prev_dist))

        prev_idx, prev_action_id = next_state_from_action(final_action, prev_idx, action_meta, prev_yaw_candidates_rad)
        prev_yaw_rad = float(yaw_rad)

    return RolloutBundle(
        result=RolloutResult(
            file_id=file_id,
            rows=rows,
            pred_action_ids=pred_action_ids,
            target_action_ids=target_action_ids,
            pred_yaw_rad=pred_yaw_rad,
            target_yaw_rad=target_yaw_rad,
            pred_yaw_bins=pred_yaw_bins,
            target_yaw_bins=target_yaw_bins,
            pred_score_entropy=pred_entropy,
            pred_scores=pred_scores,
            teacher_utility_raw=teacher_utility_raw,
            teacher_top1_margin=teacher_margin,
            teacher_top1_hold_margin=teacher_hold_margin,
            teacher_hold_near_best=teacher_hold_near_best,
            teacher_hold_activation=teacher_hold_activation,
            teacher_top2_action_ids=teacher_top2_action_ids,
            teacher_best_gain=teacher_best_gain,
            teacher_ambiguity=teacher_ambiguity,
            teacher_prev_yaw_distance_bins=teacher_prev_yaw_distance_bins,
        ),
        total_gain=float(total_gain),
        override_rate=(float(override_count) / float(max(override_possible, 1))),
        override_count=int(override_count),
        override_nonzero=bool(override_count > 0),
    )


def evaluate_rollout_bundle(
    rollout_results,
    rollout_dir,
    induced_output_dir,
    teacher_task_id,
    evaluator_job_id,
    subset_file_ids=None,
    subset_tag='all',
    oracle_suffix_tag='',
    force_rebuild=False,
):
    export_rollouts(rollout_dir, rollout_results)
    return evaluate_induced_seld_from_rollout_dir(
        rollout_dir=rollout_dir,
        evaluator_task_id=str(teacher_task_id),
        evaluator_job_id=str(evaluator_job_id),
        device=torch.device('cpu'),
        subset_file_ids=subset_file_ids,
        subset_tag=subset_tag,
        oracle_suffix_tag=oracle_suffix_tag,
        force_rebuild=force_rebuild,
        induced_output_dir=induced_output_dir,
    )


def plan_subset(sim_payload, split_name, switch_cost, output_root, teacher_task_id, evaluator_job_id, refs, label):
    meta = sim_payload['meta']
    file_ids = sim_payload[f'{split_name}_file_ids']
    planner_results = []
    base_results = []
    planner_gain = 0.0
    planner_override_count = 0
    planner_override_possible = 0
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        tables = planner_tables(file_payload, meta, switch_cost=switch_cost)
        planner_bundle = rollout_from_tables(
            file_id,
            file_payload,
            meta,
            tables,
            switch_cost=switch_cost,
            mode='planner',
        )
        base_bundle = rollout_from_tables(
            file_id,
            file_payload,
            meta,
            tables,
            switch_cost=switch_cost,
            mode='base',
        )
        planner_results.append(planner_bundle.result)
        base_results.append(base_bundle.result)
        planner_gain += planner_bundle.total_gain
        planner_override_count += planner_bundle.override_count
        planner_override_possible += int(sum(1 for row in planner_bundle.result.rows if row['base_action_id'] != 0))

    planner_rollout_dir = os.path.join(output_root, f'{label}_planner')
    base_rollout_dir = os.path.join(output_root, f'{label}_base')
    planner_induced = evaluate_rollout_bundle(
        planner_results,
        planner_rollout_dir,
        os.path.join(output_root, f'{label}_planner_induced'),
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=f'{sim_payload["subset_tag"]}_{label}',
        oracle_suffix_tag=f'task650_planner_{sim_payload["subset_tag"]}_{label}',
        force_rebuild=True,
    )
    base_induced = evaluate_rollout_bundle(
        base_results,
        base_rollout_dir,
        os.path.join(output_root, f'{label}_base_induced'),
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=f'{sim_payload["subset_tag"]}_{label}',
        oracle_suffix_tag=f'task650_base_{sim_payload["subset_tag"]}_{label}',
        force_rebuild=True,
    )
    planner_imitation = summarize_rollouts(planner_results, meta)
    base_imitation = summarize_rollouts(base_results, meta)
    planner_summary = {
        'planner_gain_over_base': float(planner_gain),
        'planner_override_rate': float(planner_override_count) / float(max(planner_override_possible, 1)),
        'planner_override_count': int(planner_override_count),
        'base_return': 0.0,
        'planner_return': float(planner_gain),
        'imitation_metrics': planner_imitation,
        'induced_seld': planner_induced,
        'comparison_gaps': build_gaps(planner_induced, refs),
    }
    base_summary = {
        'imitation_metrics': base_imitation,
        'induced_seld': base_induced,
        'comparison_gaps': build_gaps(base_induced, refs),
    }
    return planner_summary, base_summary, planner_results, base_results


def save_planner_markdown(path, summary):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as fid:
        fid.write('# Task650 Planner Summary\n\n')
        fid.write('- subset_tag: `{}`\n'.format(summary['subset_tag']))
        fid.write('- switch_cost: `{}`\n'.format(summary['switch_cost']))
        fid.write('- simulator_path: `{}`\n'.format(summary['simulator_path']))
        fid.write('- base_checkpoint: `{}`\n'.format(summary['base_checkpoint']))
        fid.write('- planner_gain_over_base: `{:.6f}`\n'.format(summary['planner_val']['planner_gain_over_base']))
        fid.write('- planner_override_rate: `{:.6f}`\n'.format(summary['planner_val']['planner_override_rate']))
        fid.write('- planner_induced_seld: `{:.6f}`\n'.format(summary['planner_val']['induced_seld']['SELD']))
        fid.write('- base_induced_seld: `{:.6f}`\n'.format(summary['base_val']['induced_seld']['SELD']))
        fid.write('- planner_hold_ratio: `{:.6f}`\n'.format(summary['planner_val']['imitation_metrics']['hold_ratio']))
        fid.write('- base_hold_ratio: `{:.6f}`\n'.format(summary['base_val']['imitation_metrics']['hold_ratio']))
        fid.write('- planner_hold_near_best_hold_chosen_ratio: `{}`\n'.format(summary['planner_val']['imitation_metrics']['hold_near_best_hold_chosen_ratio']))
        fid.write('- planner_gap_to_lag_prev_teacher: `{:+.6f}`\n'.format(summary['planner_val']['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', float('nan'))))
        fid.write('\n## Interpretation\n')
        fid.write(summary['interpretation'])
        fid.write('\n')


def cmd_build(args):
    build_simulator(args)


def cmd_plan(args):
    sim_payload = torch.load(args.simulator_path, map_location='cpu', weights_only=False)
    subset_tag = sim_payload['subset_tag']
    refs = compare_refs(
        ref_subset_tag(subset_tag),
        task634_ref=args.task634_ref_summary,
        task635_ref=args.task635_ref_summary,
        task636_ref=args.task636_ref_summary,
        task639v3_ref=args.task639v3_ref_summary,
        task640v3_ref=args.task640v3_ref_summary,
        task640v2_ref=args.task640v2_ref_summary,
    )
    output_root = args.output_root
    ensure_dir(output_root)
    planner_train, base_train, _, _ = plan_subset(
        sim_payload,
        split_name='train',
        switch_cost=float(args.switch_cost),
        output_root=os.path.join(output_root, 'train'),
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        refs=refs,
        label='train',
    )
    planner_val, base_val, planner_results, base_results = plan_subset(
        sim_payload,
        split_name='val',
        switch_cost=float(args.switch_cost),
        output_root=os.path.join(output_root, 'val'),
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        refs=refs,
        label='val',
    )

    action_names = list(sim_payload['meta']['task640_action_names'])
    planner_policy_tables = {}
    base_action_tables = {}
    for file_id in sim_payload['val_file_ids'] + sim_payload['train_file_ids']:
        tables = planner_tables(sim_payload['files'][file_id], sim_payload['meta'], switch_cost=float(args.switch_cost))
        planner_policy_tables[file_id] = tables['policy_table']
        base_action_tables[file_id] = tables['base_action_table']

    summary = {
        'task': 'task650',
        'purpose': 'Planner-first residual RL validation using exact DP over KEEP_BASE vs OVERRIDE_HOLD',
        'subset_tag': subset_tag,
        'simulator_path': args.simulator_path,
        'base_checkpoint': sim_payload['base_checkpoint'],
        'switch_cost': float(args.switch_cost),
        'residual_action_space': ['KEEP_BASE', 'OVERRIDE_HOLD'],
        'reward_definition': 'utility(final_action) - utility(base_action)',
        'planner_method': 'backward dynamic programming on deterministic residual simulator',
        'planner_train': planner_train,
        'planner_val': planner_val,
        'base_train': base_train,
        'base_val': base_val,
        'headroom_exists': bool(
            planner_val['planner_gain_over_base'] > 0.0
            and float(planner_val['induced_seld']['SELD']) < float(base_val['induced_seld']['SELD'])
        ),
        'interpretation': (
            'Exact planner compares KEEP_BASE vs OVERRIDE_HOLD on the deterministic simulator. '
            'If planner gain and planner induced SELD do not beat the base rollout, this residual RL formulation has no usable headroom.'
        ),
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    save_planner_markdown(args.summary_md, summary)
    torch.save({
        'simulator_path': args.simulator_path,
        'subset_tag': subset_tag,
        'switch_cost': float(args.switch_cost),
        'planner_policy_tables': planner_policy_tables,
        'base_action_tables': base_action_tables,
        'summary': summary,
    }, args.plan_payload_path)
    print(json.dumps({
        'plan_payload_path': args.plan_payload_path,
        'subset_tag': subset_tag,
        'planner_val_seld': planner_val['induced_seld']['SELD'],
        'base_val_seld': base_val['induced_seld']['SELD'],
        'planner_gain_over_base': planner_val['planner_gain_over_base'],
        'headroom_exists': summary['headroom_exists'],
    }, indent=2))


class ResidualDataset(torch.utils.data.Dataset):
    def __init__(self, sim_payload, plan_payload, split_name='train'):
        self.features = []
        self.labels = []
        for file_id in sim_payload[f'{split_name}_file_ids']:
            file_payload = sim_payload['files'][file_id]
            policy_table = np.asarray(plan_payload['planner_policy_tables'][file_id], dtype=np.int64)
            base_action_table = np.asarray(plan_payload['base_action_tables'][file_id], dtype=np.int64)
            context_table = np.asarray(file_payload['context_table'], dtype=np.float32)
            score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
            nb_segments, nb_prev, nb_actions = policy_table.shape
            for seg_idx in range(nb_segments):
                for prev_idx in range(nb_prev):
                    for prev_action_id in range(nb_actions):
                        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                        feat = residual_feature_vector(
                            context_table[seg_idx, prev_idx],
                            score_table[seg_idx, prev_idx],
                            base_action,
                            prev_action_id,
                        )
                        self.features.append(feat)
                        self.labels.append(float(policy_table[seg_idx, prev_idx, prev_action_id]))
        self.features = np.asarray(self.features, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.float32)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        return {
            'feature': torch.from_numpy(self.features[index]),
            'label': torch.tensor([self.labels[index]], dtype=torch.float32),
        }


def train_residual_policy(sim_payload, plan_payload, device, hidden_dim=64, batch_size=256, max_epochs=20, lr=1e-3, weight_decay=1e-4):
    train_ds = ResidualDataset(sim_payload, plan_payload, split_name='train')
    val_ds = ResidualDataset(sim_payload, plan_payload, split_name='val')
    train_x_std, val_x_std, mean, std = standardize(train_ds.features, val_ds.features)
    train_ds.features = train_x_std
    val_ds.features = val_x_std

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
    model = Task642Gate(input_dim=int(train_ds.features.shape[1]), hidden_dim=hidden_dim, dropout=0.1).to(device)
    pos = float(np.sum(train_ds.labels == 1.0))
    neg = float(np.sum(train_ds.labels == 0.0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best = None
    best_state = None
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        for batch in train_loader:
            x = batch['feature'].to(device)
            y = batch['label'].to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        val_losses = []
        probs = []
        labels = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch['feature'].to(device)
                y = batch['label'].to(device)
                logits = model(x)
                val_losses.append(float(criterion(logits, y).item()))
                probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
                labels.append(y.cpu().numpy().reshape(-1))
        probs = np.concatenate(probs) if probs else np.zeros((0,), dtype=np.float32)
        labels = np.concatenate(labels) if labels else np.zeros((0,), dtype=np.float32)
        pred = (probs >= 0.5).astype(np.float32)
        summary = {
            'epoch': int(epoch),
            'val_loss': float(np.mean(val_losses)) if val_losses else 0.0,
            'val_accuracy': float(np.mean(pred == labels)) if labels.size else 0.0,
            'val_positive_rate': float(np.mean(pred)) if pred.size else 0.0,
            'train_positive_ratio': float(np.mean(train_ds.labels)) if train_ds.labels.size else 0.0,
            'val_positive_ratio': float(np.mean(labels)) if labels.size else 0.0,
        }
        if best is None or summary['val_loss'] < best['val_loss']:
            best = summary
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, mean, std, best


def cmd_train(args):
    plan_payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    sim_path = plan_payload['simulator_path']
    sim_payload = torch.load(sim_path, map_location='cpu', weights_only=False)
    if not plan_payload['summary']['headroom_exists']:
        summary = {
            'status': 'skipped',
            'reason': 'planner headroom gate failed',
            'plan_payload_path': args.plan_payload_path,
            'planner_val': plan_payload['summary']['planner_val'],
            'base_val': plan_payload['summary']['base_val'],
        }
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, 'w', encoding='utf-8') as fid:
            json.dump(summary, fid, indent=2)
        with open(args.summary_md, 'w', encoding='utf-8') as fid:
            fid.write('# Task650 Imitation Skipped\n\n')
            fid.write('- reason: `planner headroom gate failed`\n')
        print(json.dumps(summary, indent=2))
        return

    device = pick_device(args.device)
    model, mean, std, train_summary = train_residual_policy(
        sim_payload=sim_payload,
        plan_payload=plan_payload,
        device=device,
        hidden_dim=int(args.hidden_dim),
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    ensure_dir(os.path.dirname(args.checkpoint_path))
    torch.save({
        'model_state': model.state_dict(),
        'mean': mean,
        'std': std,
        'hidden_dim': int(args.hidden_dim),
        'input_dim': int(mean.shape[-1]),
        'plan_payload_path': args.plan_payload_path,
        'simulator_path': sim_path,
        'train_summary': train_summary,
    }, args.checkpoint_path)
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump({
            'status': 'trained',
            'checkpoint_path': args.checkpoint_path,
            'plan_payload_path': args.plan_payload_path,
            'train_summary': train_summary,
        }, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task650 Imitation Training\n\n')
        fid.write('- checkpoint_path: `{}`\n'.format(args.checkpoint_path))
        fid.write('- val_loss: `{:.6f}`\n'.format(train_summary['val_loss']))
        fid.write('- val_accuracy: `{:.6f}`\n'.format(train_summary['val_accuracy']))
        fid.write('- val_positive_rate: `{:.6f}`\n'.format(train_summary['val_positive_rate']))
    print(json.dumps({
        'checkpoint_path': args.checkpoint_path,
        'train_summary': train_summary,
    }, indent=2))


def cmd_eval(args):
    plan_payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    sim_payload = torch.load(plan_payload['simulator_path'], map_location='cpu', weights_only=False)
    refs = compare_refs(
        ref_subset_tag(sim_payload['subset_tag']),
        task634_ref=args.task634_ref_summary,
        task635_ref=args.task635_ref_summary,
        task636_ref=args.task636_ref_summary,
        task639v3_ref=args.task639v3_ref_summary,
        task640v3_ref=args.task640v3_ref_summary,
        task640v2_ref=args.task640v2_ref_summary,
    )
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    device = pick_device(args.device)
    input_dim = int(checkpoint.get('input_dim') or checkpoint['model_state']['net.0.weight'].shape[1])
    if input_dim <= 1:
        input_dim = int(checkpoint['model_state']['net.0.weight'].shape[1])
    residual_model = Task642Gate(input_dim=input_dim, hidden_dim=int(checkpoint['hidden_dim']), dropout=0.1).to(device)
    residual_model.load_state_dict(checkpoint['model_state'])
    residual_model.eval()
    mean = np.asarray(checkpoint['mean'], dtype=np.float32)
    std = np.asarray(checkpoint['std'], dtype=np.float32)

    planner_results = []
    total_gain = 0.0
    override_count = 0
    override_possible = 0
    for file_id in sim_payload['val_file_ids']:
        file_payload = sim_payload['files'][file_id]
        file_plan = {
            'base_action_table': plan_payload['base_action_tables'][file_id],
            'policy_table': plan_payload['planner_policy_tables'][file_id],
            'initial_prev_idx': previous_yaw_index(0.0, np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)),
        }
        bundle = rollout_from_tables(
            file_id,
            file_payload,
            sim_payload['meta'],
            file_plan,
            switch_cost=float(args.switch_cost),
            mode='imitation',
            residual_model=residual_model,
            mean=mean,
            std=std,
            threshold=float(args.threshold),
        )
        planner_results.append(bundle.result)
        total_gain += bundle.total_gain
        override_count += bundle.override_count
        override_possible += int(sum(1 for row in bundle.result.rows if row['base_action_id'] != 0))

    rollout_dir = args.rollout_dir
    induced_output_dir = args.induced_output_dir
    induced = evaluate_rollout_bundle(
        planner_results,
        rollout_dir,
        induced_output_dir,
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        subset_file_ids=sim_payload['val_file_ids'],
        subset_tag=sim_payload['subset_tag'],
        oracle_suffix_tag=f'task650_eval_{sim_payload["subset_tag"]}',
        force_rebuild=True,
    )
    imitation_metrics = summarize_rollouts(planner_results, sim_payload['meta'])
    comparison_gaps = build_gaps(induced, refs)
    summary = {
        'task': 'task650',
        'status': 'evaluated',
        'checkpoint': args.checkpoint_path,
        'plan_payload_path': args.plan_payload_path,
        'subset_tag': sim_payload['subset_tag'],
        'threshold': float(args.threshold),
        'switch_cost': float(args.switch_cost),
        'induced_seld': induced,
        'imitation_metrics': imitation_metrics,
        'planner_imitation_gain_over_base': float(total_gain),
        'planner_imitation_override_rate': float(override_count) / float(max(override_possible, 1)),
        'comparison_gaps': comparison_gaps,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=[
            'subset_tag', 'threshold', 'switch_cost', 'induced_seld', 'hold_ratio', 'switch_rate',
            'final_abs_yaw_mae', 'override_rate', 'planner_imitation_gain_over_base',
            'gap_to_task640v2', 'gap_to_lag_prev_teacher'
        ])
        writer.writeheader()
        writer.writerow({
            'subset_tag': sim_payload['subset_tag'],
            'threshold': float(args.threshold),
            'switch_cost': float(args.switch_cost),
            'induced_seld': float(induced['SELD']),
            'hold_ratio': float(imitation_metrics['hold_ratio']),
            'switch_rate': float(imitation_metrics['switch_rate']),
            'final_abs_yaw_mae': float(imitation_metrics['final_absolute_yaw_sequence_mae']),
            'override_rate': float(summary['planner_imitation_override_rate']),
            'planner_imitation_gain_over_base': float(summary['planner_imitation_gain_over_base']),
            'gap_to_task640v2': comparison_gaps.get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': comparison_gaps.get('gap_to_lag_prev_teacher_SELD'),
        })
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task650 Planner Imitation Eval\n\n')
        fid.write('- induced_seld: `{:.6f}`\n'.format(induced['SELD']))
        fid.write('- hold_ratio: `{:.6f}`\n'.format(imitation_metrics['hold_ratio']))
        fid.write('- switch_rate: `{:.6f}`\n'.format(imitation_metrics['switch_rate']))
        fid.write('- final_absolute_yaw_mae: `{:.6f}`\n'.format(imitation_metrics['final_absolute_yaw_sequence_mae']))
        fid.write('- override_rate: `{:.6f}`\n'.format(summary['planner_imitation_override_rate']))
        fid.write('- planner_imitation_gain_over_base: `{:.6f}`\n'.format(summary['planner_imitation_gain_over_base']))
        fid.write('- gap_to_task640v2: `{:+.6f}`\n'.format(comparison_gaps.get('gap_to_task640v2_SELD', float('nan'))))
        fid.write('- gap_to_lag_prev_teacher: `{:+.6f}`\n'.format(comparison_gaps.get('gap_to_lag_prev_teacher_SELD', float('nan'))))
    print(json.dumps({
        'subset_tag': sim_payload['subset_tag'],
        'induced_seld': induced['SELD'],
        'hold_ratio': imitation_metrics['hold_ratio'],
        'override_rate': summary['planner_imitation_override_rate'],
        'gap_to_task640v2': comparison_gaps.get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': comparison_gaps.get('gap_to_lag_prev_teacher_SELD'),
    }, indent=2))


def build_argparser():
    parser = argparse.ArgumentParser(description='Task650 planner-first residual RL validation package')
    sub = parser.add_subparsers(dest='cmd', required=True)

    build = sub.add_parser('build')
    build.add_argument('--teacher-task-id', default='612')
    build.add_argument('--dataset-path', required=True)
    build.add_argument('--base-checkpoint', required=True)
    build.add_argument('--subset-manifest', required=True)
    build.add_argument('--base-switch-cost', type=float, default=0.005)
    build.add_argument('--device', default='auto')
    build.add_argument('--output-path', required=True)
    build.add_argument('--summary-json', required=True)
    build.add_argument('--summary-md', required=True)
    build.set_defaults(func=cmd_build)

    plan = sub.add_parser('plan')
    plan.add_argument('--teacher-task-id', default='612')
    plan.add_argument('--evaluator-job-id', default='oracle612')
    plan.add_argument('--simulator-path', required=True)
    plan.add_argument('--switch-cost', type=float, default=0.005)
    plan.add_argument('--output-root', required=True)
    plan.add_argument('--plan-payload-path', required=True)
    plan.add_argument('--summary-json', required=True)
    plan.add_argument('--summary-md', required=True)
    plan.add_argument('--task634-ref-summary', default='')
    plan.add_argument('--task635-ref-summary', default='')
    plan.add_argument('--task636-ref-summary', default='')
    plan.add_argument('--task639v3-ref-summary', default='')
    plan.add_argument('--task640v3-ref-summary', default='')
    plan.add_argument('--task640v2-ref-summary', default='')
    plan.set_defaults(func=cmd_plan)

    train = sub.add_parser('train')
    train.add_argument('--plan-payload-path', required=True)
    train.add_argument('--device', default='auto')
    train.add_argument('--hidden-dim', type=int, default=64)
    train.add_argument('--batch-size', type=int, default=256)
    train.add_argument('--max-epochs', type=int, default=20)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--summary-md', required=True)
    train.set_defaults(func=cmd_train)

    eval_p = sub.add_parser('eval')
    eval_p.add_argument('--teacher-task-id', default='612')
    eval_p.add_argument('--evaluator-job-id', default='oracle612')
    eval_p.add_argument('--plan-payload-path', required=True)
    eval_p.add_argument('--checkpoint-path', required=True)
    eval_p.add_argument('--device', default='auto')
    eval_p.add_argument('--threshold', type=float, default=0.5)
    eval_p.add_argument('--switch-cost', type=float, default=0.005)
    eval_p.add_argument('--rollout-dir', required=True)
    eval_p.add_argument('--induced-output-dir', required=True)
    eval_p.add_argument('--summary-json', required=True)
    eval_p.add_argument('--summary-md', required=True)
    eval_p.add_argument('--summary-csv', required=True)
    eval_p.add_argument('--task634-ref-summary', default='')
    eval_p.add_argument('--task635-ref-summary', default='')
    eval_p.add_argument('--task636-ref-summary', default='')
    eval_p.add_argument('--task639v3-ref-summary', default='')
    eval_p.add_argument('--task640v3-ref-summary', default='')
    eval_p.add_argument('--task640v2-ref-summary', default='')
    eval_p.set_defaults(func=cmd_eval)
    return parser


if __name__ == '__main__':
    parser = build_argparser()
    args = parser.parse_args()
    args.func(args)
