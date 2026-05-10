#!/usr/bin/env python3
import argparse
import csv
import json
import os

import numpy as np
import torch

from eval_task640 import build_gaps, compare_refs, pick_device
from task63_policy import ensure_dir
from task640_model import action_meta_from_dataset, previous_yaw_index, summarize_rollouts
from task642_pipeline import subset_lists
from task650_pipeline import (
    evaluate_rollout_bundle,
    load_task640_model,
    next_state_from_action,
    ref_subset_tag,
    rollout_from_tables,
    select_base_action,
    simulator_file_payload,
)


ACTION_IDS = {
    'hold': 0,
    'yaw_m90': 1,
    'yaw_m60': 2,
    'yaw_m30': 3,
    'yaw_0': 4,
    'yaw_p30': 5,
    'yaw_p60': 6,
    'yaw_p90': 7,
}


VARIANT_CONFIGS = {
    'short_horizon_base': {
        'description': 'Task651 short-horizon reward 그대로 사용한다.',
        'action_penalty': 0.0,
        'suppressed_actions': [],
        'dist_thresh': None,
        'dist_penalty': 0.0,
        'dist_scale_buckets': [],
        'margin_gate': None,
        'positive_filter_only': True,
    },
    'action_suppressed': {
        'description': 'yaw_m30 / yaw_p30 base action에서 positive hold gain을 보수적으로 깎는다.',
        'action_penalty': 0.01,
        'suppressed_actions': [ACTION_IDS['yaw_m30'], ACTION_IDS['yaw_p30']],
        'dist_thresh': None,
        'dist_penalty': 0.0,
        'dist_scale_buckets': [],
        'margin_gate': None,
        'positive_filter_only': True,
    },
    'action_plus_distance': {
        'description': 'action suppression에 더해 prev_vs_base_yaw_dist > 45도면 additional penalty를 적용한다.',
        'action_penalty': 0.01,
        'suppressed_actions': [ACTION_IDS['yaw_m30'], ACTION_IDS['yaw_p30']],
        'dist_thresh': 45.0,
        'dist_penalty': 0.01,
        'dist_scale_buckets': [],
        'margin_gate': None,
        'positive_filter_only': True,
    },
    'conservative_full': {
        'description': 'action suppression + distance scaling + top1_hold_margin gating을 모두 적용하는 보수형 reward다.',
        'action_penalty': 0.02,
        'suppressed_actions': [ACTION_IDS['yaw_m30'], ACTION_IDS['yaw_p30']],
        'dist_thresh': None,
        'dist_penalty': 0.0,
        'dist_scale_buckets': [
            (45.0, 1.0),
            (75.0, 0.5),
            (360.0, 0.25),
        ],
        'margin_gate': (0.005, 0.015),
        'positive_filter_only': True,
    },
}


def variant_config(name):
    if name not in VARIANT_CONFIGS:
        raise KeyError(f'Unknown reward variant: {name}')
    return VARIANT_CONFIGS[name]


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def compute_short_h_tables(file_payload, meta, switch_cost, horizon, gamma):
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    utility_table = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)

    base_action_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    q_h1 = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
    q_h = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
    v_prev = np.zeros((nb_segments + 1, nb_prev, nb_actions), dtype=np.float32)

    for h in range(1, int(horizon) + 1):
        v_cur = np.zeros_like(v_prev)
        q_cur = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
        for seg_idx in range(nb_segments - 1, -1, -1):
            for prev_idx in range(nb_prev):
                score = score_table[seg_idx, prev_idx]
                utility = utility_table[seg_idx, prev_idx]
                for prev_action_id in range(nb_actions):
                    base_action = select_base_action(score, prev_action_id, switch_cost)
                    base_action_table[seg_idx, prev_idx, prev_action_id] = base_action
                    hold_gain = float(utility[0] - utility[base_action])
                    next_keep_prev_idx, next_keep_prev_action = next_state_from_action(
                        base_action, prev_idx, action_meta, prev_yaw_candidates_rad
                    )
                    keep_value = float(gamma) * float(v_prev[seg_idx + 1, next_keep_prev_idx, next_keep_prev_action])
                    hold_value = hold_gain + float(gamma) * float(v_prev[seg_idx + 1, prev_idx, 0])
                    q_cur[seg_idx, prev_idx, prev_action_id, 0] = keep_value
                    q_cur[seg_idx, prev_idx, prev_action_id, 1] = hold_value
                    v_cur[seg_idx, prev_idx, prev_action_id] = max(keep_value, hold_value)
        if h == 1:
            q_h1 = q_cur.copy()
        if h == int(horizon):
            q_h = q_cur.copy()
        v_prev = v_cur

    init_prev_idx = previous_yaw_index(0.0, prev_yaw_candidates_rad)
    return {
        'q_h1': q_h1,
        'q_h': q_h,
        'value_table_h': v_prev,
        'policy_table_h': np.argmax(q_h, axis=-1).astype(np.int64),
        'base_action_table': base_action_table,
        'initial_prev_idx': int(init_prev_idx),
        'initial_return_gain_h': float(v_prev[0, init_prev_idx, 0]),
    }


def reward_scale_from_distance(distance_deg, config):
    for upper, scale in config.get('dist_scale_buckets', []):
        if float(distance_deg) < float(upper):
            return float(scale)
    return 1.0


def reward_scale_from_margin(margin, config):
    gate = config.get('margin_gate')
    if gate is None:
        return 1.0
    m1, m2 = gate
    margin = float(margin)
    if margin < float(m1):
        return 1.0
    if margin < float(m2):
        return 0.5
    return 0.0


def redesign_hold_gain(raw_hold_gain, base_action, prev_vs_base_yaw_dist_deg, top1_hold_margin, config):
    gain = float(raw_hold_gain)
    if config.get('positive_filter_only', True) and gain <= 0.0:
        return gain

    scale = 1.0
    penalty = 0.0
    if int(base_action) in config.get('suppressed_actions', []):
        penalty += float(config.get('action_penalty', 0.0))
    if config.get('dist_thresh') is not None and float(prev_vs_base_yaw_dist_deg) > float(config['dist_thresh']):
        penalty += float(config.get('dist_penalty', 0.0))
    scale *= reward_scale_from_distance(prev_vs_base_yaw_dist_deg, config)
    scale *= reward_scale_from_margin(top1_hold_margin, config)
    redesigned = gain * scale - penalty
    if gain <= 0.0:
        return min(redesigned, gain)
    return min(redesigned, gain)


def compute_redesigned_tables(file_payload, meta, short_tables, switch_cost, horizon, gamma, config):
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    utility_table = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    prev_yaw_candidates_deg = np.asarray(file_payload['task640_prev_yaw_deg'], dtype=np.float32)
    top1_hold_margin_table = np.asarray(file_payload['task640_teacher_top1_hold_margin'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    base_action_table = np.asarray(short_tables['base_action_table'], dtype=np.int64)

    local_hold_gain = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    redesigned_local_gain = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    positive_mask = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    filtered_positive_mask = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    prev_vs_base_yaw_dist_deg = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)

    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            prev_yaw_deg = float(prev_yaw_candidates_deg[prev_idx])
            margin = float(top1_hold_margin_table[seg_idx, prev_idx])
            utility = utility_table[seg_idx, prev_idx]
            for prev_action_id in range(nb_actions):
                base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                raw_gain = float(utility[0] - utility[base_action])
                if base_action == 0:
                    base_yaw_deg = prev_yaw_deg
                else:
                    base_yaw_deg = float(action_meta['yaw_deg'][int(base_action)])
                yaw_dist = abs(((base_yaw_deg - prev_yaw_deg + 180.0) % 360.0) - 180.0)
                redesigned_gain = redesign_hold_gain(raw_gain, base_action, yaw_dist, margin, config)
                local_hold_gain[seg_idx, prev_idx, prev_action_id] = raw_gain
                redesigned_local_gain[seg_idx, prev_idx, prev_action_id] = redesigned_gain
                positive_mask[seg_idx, prev_idx, prev_action_id] = int(raw_gain > 0.0)
                filtered_positive_mask[seg_idx, prev_idx, prev_action_id] = int(redesigned_gain > 0.0)
                prev_vs_base_yaw_dist_deg[seg_idx, prev_idx, prev_action_id] = yaw_dist

    q_h1 = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
    q_h = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
    v_prev = np.zeros((nb_segments + 1, nb_prev, nb_actions), dtype=np.float32)

    for h in range(1, int(horizon) + 1):
        v_cur = np.zeros_like(v_prev)
        q_cur = np.zeros((nb_segments, nb_prev, nb_actions, 2), dtype=np.float32)
        for seg_idx in range(nb_segments - 1, -1, -1):
            for prev_idx in range(nb_prev):
                score = score_table[seg_idx, prev_idx]
                for prev_action_id in range(nb_actions):
                    base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                    redesigned_gain = float(redesigned_local_gain[seg_idx, prev_idx, prev_action_id])
                    next_keep_prev_idx, next_keep_prev_action = next_state_from_action(
                        base_action, prev_idx, action_meta, prev_yaw_candidates_rad
                    )
                    keep_value = float(gamma) * float(v_prev[seg_idx + 1, next_keep_prev_idx, next_keep_prev_action])
                    hold_value = redesigned_gain + float(gamma) * float(v_prev[seg_idx + 1, prev_idx, 0])
                    q_cur[seg_idx, prev_idx, prev_action_id, 0] = keep_value
                    q_cur[seg_idx, prev_idx, prev_action_id, 1] = hold_value
                    v_cur[seg_idx, prev_idx, prev_action_id] = max(keep_value, hold_value)
        if h == 1:
            q_h1 = q_cur.copy()
        if h == int(horizon):
            q_h = q_cur.copy()
        v_prev = v_cur

    init_prev_idx = previous_yaw_index(0.0, prev_yaw_candidates_rad)
    return {
        'q_h1': q_h1,
        'q_h': q_h,
        'value_table_h': v_prev,
        'policy_table_h': np.argmax(q_h, axis=-1).astype(np.int64),
        'initial_prev_idx': int(init_prev_idx),
        'initial_return_gain_h': float(v_prev[0, init_prev_idx, 0]),
        'local_hold_gain': local_hold_gain,
        'redesigned_local_gain': redesigned_local_gain,
        'positive_mask': positive_mask,
        'filtered_positive_mask': filtered_positive_mask,
        'prev_vs_base_yaw_dist_deg': prev_vs_base_yaw_dist_deg,
    }


def build_reward_cache(args):
    config = variant_config(args.variant)
    device = pick_device(args.device)
    checkpoint, model = load_task640_model(args.base_checkpoint, device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    subset_info = subset_lists(dataset_payload, args.subset_manifest)
    target_file_ids = sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids']))

    files = {}
    summary_rows = []
    short_adv_all = []
    redesigned_adv_all = []
    one_step_adv_all = []
    pos_to_neg = 0
    neg_to_pos = 0
    same_sign = 0
    zero_cases = 0

    for file_id in target_file_ids:
        file_payload = simulator_file_payload(
            file_id, dataset_payload['files'][file_id], dataset_payload['meta'], model, device
        )
        short_tables = compute_short_h_tables(
            file_payload,
            dataset_payload['meta'],
            switch_cost=float(args.switch_cost),
            horizon=int(args.horizon),
            gamma=float(args.gamma),
        )
        redesigned_tables = compute_redesigned_tables(
            file_payload,
            dataset_payload['meta'],
            short_tables=short_tables,
            switch_cost=float(args.switch_cost),
            horizon=int(args.horizon),
            gamma=float(args.gamma),
            config=config,
        )
        file_payload.update(short_tables)
        file_payload.update({
            'q_h1_short': short_tables['q_h1'],
            'q_h_short': short_tables['q_h'],
            'value_table_short': short_tables['value_table_h'],
            'policy_table_short': short_tables['policy_table_h'],
            'q_h1': redesigned_tables['q_h1'],
            'q_h': redesigned_tables['q_h'],
            'value_table_h': redesigned_tables['value_table_h'],
            'policy_table_h': redesigned_tables['policy_table_h'],
            'initial_return_gain_h': redesigned_tables['initial_return_gain_h'],
            'initial_prev_idx': redesigned_tables['initial_prev_idx'],
            'local_hold_gain': redesigned_tables['local_hold_gain'],
            'redesigned_local_gain': redesigned_tables['redesigned_local_gain'],
            'positive_mask': redesigned_tables['positive_mask'],
            'filtered_positive_mask': redesigned_tables['filtered_positive_mask'],
            'prev_vs_base_yaw_dist_deg': redesigned_tables['prev_vs_base_yaw_dist_deg'],
            'reward_variant': args.variant,
            'reward_variant_config': config,
        })
        files[file_id] = file_payload

        one_step_adv = np.asarray(short_tables['q_h1'][..., 1] - short_tables['q_h1'][..., 0], dtype=np.float32)
        short_adv = np.asarray(short_tables['q_h'][..., 1] - short_tables['q_h'][..., 0], dtype=np.float32)
        redesigned_adv = np.asarray(redesigned_tables['q_h'][..., 1] - redesigned_tables['q_h'][..., 0], dtype=np.float32)
        one_step_adv_all.append(one_step_adv.reshape(-1))
        short_adv_all.append(short_adv.reshape(-1))
        redesigned_adv_all.append(redesigned_adv.reshape(-1))

        sign_short = np.sign(short_adv)
        sign_red = np.sign(redesigned_adv)
        pos_to_neg += int(np.sum((sign_short > 0) & (sign_red < 0)))
        neg_to_pos += int(np.sum((sign_short < 0) & (sign_red > 0)))
        same_sign += int(np.sum((sign_short == sign_red) & (sign_short != 0)))
        zero_cases += int(np.sum((sign_short == 0) | (sign_red == 0)))

        summary_rows.append({
            'file_id': file_id,
            'split': file_payload['split'],
            'num_states': int(one_step_adv.size),
            'one_step_positive_ratio': float(np.mean(one_step_adv > 0.0)),
            'short_positive_ratio': float(np.mean(short_adv > 0.0)),
            'redesigned_positive_ratio': float(np.mean(redesigned_adv > 0.0)),
            'mean_one_step_gain': float(np.mean(one_step_adv)),
            'mean_short_gain': float(np.mean(short_adv)),
            'mean_redesigned_gain': float(np.mean(redesigned_adv)),
            'mean_red_minus_short': float(np.mean(redesigned_adv - short_adv)),
            'short_pos_to_red_neg': int(np.sum((sign_short > 0) & (sign_red < 0))),
            'short_neg_to_red_pos': int(np.sum((sign_short < 0) & (sign_red > 0))),
            'same_sign_nonzero': int(np.sum((sign_short == sign_red) & (sign_short != 0))),
            'zero_cases': int(np.sum((sign_short == 0) | (sign_red == 0))),
        })

    one_step_adv_all = np.concatenate(one_step_adv_all) if one_step_adv_all else np.zeros((0,), dtype=np.float32)
    short_adv_all = np.concatenate(short_adv_all) if short_adv_all else np.zeros((0,), dtype=np.float32)
    redesigned_adv_all = np.concatenate(redesigned_adv_all) if redesigned_adv_all else np.zeros((0,), dtype=np.float32)

    cache_payload = {
        'task': 'task653',
        'teacher_task_id': str(args.teacher_task_id),
        'variant': args.variant,
        'variant_config': config,
        'dataset_path': args.dataset_path,
        'subset_manifest': args.subset_manifest,
        'subset_tag': subset_info['tag'],
        'base_checkpoint': args.base_checkpoint,
        'switch_cost': float(args.switch_cost),
        'horizon': int(args.horizon),
        'gamma': float(args.gamma),
        'checkpoint_meta': {
            'variant': checkpoint.get('variant'),
            'objective': checkpoint.get('objective'),
            'job_id': checkpoint.get('job_id'),
            'state_variant': checkpoint.get('state_variant'),
            'hidden_dim': checkpoint.get('hidden_dim'),
        },
        'meta': dataset_payload['meta'],
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'files': files,
    }
    ensure_dir(os.path.dirname(args.output_path))
    torch.save(cache_payload, args.output_path)

    summary = {
        'task': 'task653',
        'purpose': 'Reward redesign cache for planner-first validation on top of task640v2_both.',
        'variant': args.variant,
        'variant_config': config,
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'subset_tag': subset_info['tag'],
        'switch_cost': float(args.switch_cost),
        'horizon': int(args.horizon),
        'gamma': float(args.gamma),
        'num_files': len(files),
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'reward_definition': {
            'one_step': 'utility(override_action) - utility(base_action)',
            'short_horizon': 'task651 H-step discounted residual gain',
            'redesigned': 'task651 backbone with action suppression, distance-aware suppression, and optional margin gating applied to positive hold gains only',
        },
        'positive_ratio': {
            'one_step': float(np.mean(one_step_adv_all > 0.0)) if one_step_adv_all.size else 0.0,
            'short_horizon': float(np.mean(short_adv_all > 0.0)) if short_adv_all.size else 0.0,
            'redesigned': float(np.mean(redesigned_adv_all > 0.0)) if redesigned_adv_all.size else 0.0,
        },
        'sign_flip_stats': {
            'num_states': int(short_adv_all.size),
            'short_positive_ratio': float(np.mean(short_adv_all > 0.0)) if short_adv_all.size else 0.0,
            'redesigned_positive_ratio': float(np.mean(redesigned_adv_all > 0.0)) if redesigned_adv_all.size else 0.0,
            'mean_short_gain': float(np.mean(short_adv_all)) if short_adv_all.size else 0.0,
            'mean_redesigned_gain': float(np.mean(redesigned_adv_all)) if short_adv_all.size else 0.0,
            'mean_red_minus_short': float(np.mean(redesigned_adv_all - short_adv_all)) if short_adv_all.size else 0.0,
            'short_pos_to_red_neg': int(pos_to_neg),
            'short_neg_to_red_pos': int(neg_to_pos),
            'same_sign_nonzero': int(same_sign),
            'zero_cases': int(zero_cases),
        },
        'per_file': summary_rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task653 Reward Cache\n\n')
        fid.write(f'- variant: `{args.variant}`\n')
        fid.write(f'- description: {config["description"]}\n')
        fid.write(f'- subset_tag: `{subset_info["tag"]}`\n')
        fid.write(f'- switch_cost: `{float(args.switch_cost):.6f}`\n')
        fid.write(f'- horizon: `{int(args.horizon)}`\n')
        fid.write(f'- gamma: `{float(args.gamma):.4f}`\n')
        fid.write(f'- one_step_positive_ratio: `{summary["positive_ratio"]["one_step"]:.6f}`\n')
        fid.write(f'- short_horizon_positive_ratio: `{summary["positive_ratio"]["short_horizon"]:.6f}`\n')
        fid.write(f'- redesigned_positive_ratio: `{summary["positive_ratio"]["redesigned"]:.6f}`\n')
        fid.write(f'- short_pos_to_red_neg: `{pos_to_neg}`\n')
        fid.write(f'- short_neg_to_red_pos: `{neg_to_pos}`\n')
    write_csv(
        args.summary_csv,
        summary_rows,
        list(summary_rows[0].keys()) if summary_rows else ['file_id', 'split', 'num_states'],
    )
    print(json.dumps({
        'reward_cache_path': args.output_path,
        'variant': args.variant,
        'subset_tag': subset_info['tag'],
        'redesigned_positive_ratio': summary['positive_ratio']['redesigned'],
        'short_positive_ratio': summary['positive_ratio']['short_horizon'],
    }, indent=2))


def plan_subset(cache_payload, split_name, output_root, teacher_task_id, evaluator_job_id, refs, label):
    meta = cache_payload['meta']
    file_ids = cache_payload[f'{split_name}_file_ids']
    planner_results = []
    base_results = []
    planner_gain = 0.0
    planner_override_count = 0
    planner_override_possible = 0
    for file_id in file_ids:
        file_payload = cache_payload['files'][file_id]
        tables = {
            'base_action_table': file_payload['base_action_table'],
            'policy_table': file_payload['policy_table_h'],
            'initial_prev_idx': int(file_payload['initial_prev_idx']),
        }
        planner_bundle = rollout_from_tables(
            file_id,
            file_payload,
            meta,
            tables,
            switch_cost=float(cache_payload['switch_cost']),
            mode='planner',
        )
        base_bundle = rollout_from_tables(
            file_id,
            file_payload,
            meta,
            tables,
            switch_cost=float(cache_payload['switch_cost']),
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
        subset_tag=f'{cache_payload["subset_tag"]}_{label}',
        oracle_suffix_tag=f'task653_planner_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}',
        force_rebuild=True,
    )
    base_induced = evaluate_rollout_bundle(
        base_results,
        base_rollout_dir,
        os.path.join(output_root, f'{label}_base_induced'),
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=f'{cache_payload["subset_tag"]}_{label}',
        oracle_suffix_tag=f'task653_base_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}',
        force_rebuild=True,
    )
    planner_imitation = summarize_rollouts(planner_results, meta)
    base_imitation = summarize_rollouts(base_results, meta)
    planner_summary = {
        'planner_gain_over_base': float(planner_gain),
        'planner_override_rate': float(planner_override_count) / float(max(planner_override_possible, 1)),
        'planner_override_count': int(planner_override_count),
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
    return planner_summary, base_summary


def cmd_build_cache(args):
    build_reward_cache(args)


def cmd_plan(args):
    cache_payload = torch.load(args.reward_cache_path, map_location='cpu', weights_only=False)
    subset_tag = cache_payload['subset_tag']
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
    planner_train, base_train = plan_subset(
        cache_payload,
        split_name='train',
        output_root=os.path.join(output_root, 'train'),
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        refs=refs,
        label='train',
    )
    planner_val, base_val = plan_subset(
        cache_payload,
        split_name='val',
        output_root=os.path.join(output_root, 'val'),
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        refs=refs,
        label='val',
    )

    summary = {
        'task': 'task653',
        'purpose': 'Planner-first reward redesign validation using exact H-step residual planning over KEEP_BASE vs OVERRIDE_HOLD.',
        'variant': cache_payload['variant'],
        'variant_config': cache_payload['variant_config'],
        'subset_tag': subset_tag,
        'reward_cache_path': args.reward_cache_path,
        'base_checkpoint': cache_payload['base_checkpoint'],
        'switch_cost': float(cache_payload['switch_cost']),
        'horizon': int(cache_payload['horizon']),
        'gamma': float(cache_payload['gamma']),
        'residual_action_space': ['KEEP_BASE', 'OVERRIDE_HOLD'],
        'reward_definition': {
            'short_horizon_backbone': 'task651 H-step discounted residual gain',
            'redesign': cache_payload['variant_config'],
        },
        'planner_method': 'finite-horizon exact planning with redesigned reward cache',
        'planner_train': planner_train,
        'planner_val': planner_val,
        'base_train': base_train,
        'base_val': base_val,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task653 Planner Summary\n\n')
        fid.write(f'- variant: `{cache_payload["variant"]}`\n')
        fid.write(f'- subset_tag: `{subset_tag}`\n')
        fid.write(f'- planner_val_seld: `{planner_val["induced_seld"]["SELD"]:.6f}`\n')
        fid.write(f'- base_val_seld_on_same_subset: `{base_val["induced_seld"]["SELD"]:.6f}`\n')
        fid.write(f'- planner_gain_over_base: `{planner_val["planner_gain_over_base"]:.6f}`\n')
        fid.write(f'- planner_override_rate: `{planner_val["planner_override_rate"]:.6f}`\n')
        fid.write(f'- planner_hold_ratio: `{planner_val["imitation_metrics"]["hold_ratio"]:.6f}`\n')
    write_csv(
        args.summary_csv,
        [{
            'variant': cache_payload['variant'],
            'subset_tag': subset_tag,
            'planner_val_seld': float(planner_val['induced_seld']['SELD']),
            'base_val_seld': float(base_val['induced_seld']['SELD']),
            'planner_gain_over_base': float(planner_val['planner_gain_over_base']),
            'planner_override_rate': float(planner_val['planner_override_rate']),
            'planner_hold_ratio': float(planner_val['imitation_metrics']['hold_ratio']),
            'planner_switch_rate': float(planner_val['imitation_metrics']['switch_rate']),
            'planner_final_abs_yaw_mae': float(planner_val['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'gap_to_task640v2': planner_val['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': planner_val['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        }],
        [
            'variant',
            'subset_tag',
            'planner_val_seld',
            'base_val_seld',
            'planner_gain_over_base',
            'planner_override_rate',
            'planner_hold_ratio',
            'planner_switch_rate',
            'planner_final_abs_yaw_mae',
            'gap_to_task640v2',
            'gap_to_lag_prev_teacher',
        ],
    )
    print(json.dumps({
        'variant': cache_payload['variant'],
        'subset_tag': subset_tag,
        'planner_val_seld': planner_val['induced_seld']['SELD'],
        'base_val_seld': base_val['induced_seld']['SELD'],
        'planner_gain_over_base': planner_val['planner_gain_over_base'],
    }, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task653 planner-first reward redesign validation.')
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    build = subparsers.add_parser('build-cache')
    build.add_argument('--teacher-task-id', required=True)
    build.add_argument('--variant', required=True, choices=sorted(VARIANT_CONFIGS))
    build.add_argument('--dataset-path', required=True)
    build.add_argument('--base-checkpoint', required=True)
    build.add_argument('--subset-manifest', required=True)
    build.add_argument('--switch-cost', type=float, default=0.005)
    build.add_argument('--horizon', type=int, default=3)
    build.add_argument('--gamma', type=float, default=0.9)
    build.add_argument('--device', default='auto')
    build.add_argument('--output-path', required=True)
    build.add_argument('--summary-json', required=True)
    build.add_argument('--summary-md', required=True)
    build.add_argument('--summary-csv', required=True)
    build.set_defaults(func=cmd_build_cache)

    plan = subparsers.add_parser('plan')
    plan.add_argument('--teacher-task-id', required=True)
    plan.add_argument('--evaluator-job-id', required=True)
    plan.add_argument('--reward-cache-path', required=True)
    plan.add_argument('--output-root', required=True)
    plan.add_argument('--summary-json', required=True)
    plan.add_argument('--summary-md', required=True)
    plan.add_argument('--summary-csv', required=True)
    plan.add_argument('--task634-ref-summary', default='')
    plan.add_argument('--task635-ref-summary', default='')
    plan.add_argument('--task636-ref-summary', default='')
    plan.add_argument('--task639v3-ref-summary', default='')
    plan.add_argument('--task640v3-ref-summary', default='')
    plan.add_argument('--task640v2-ref-summary', default='')
    plan.set_defaults(func=cmd_plan)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
