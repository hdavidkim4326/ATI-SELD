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
from task642_pipeline import Task642Gate, subset_lists
from task650_pipeline import (
    default_paths,
    evaluate_rollout_bundle,
    load_task640_model,
    next_state_from_action,
    ref_subset_tag,
    rollout_from_tables,
    select_base_action,
    simulator_file_payload,
    train_residual_policy,
)


def build_reward_cache(args):
    device = pick_device(args.device)
    checkpoint, model = load_task640_model(args.base_checkpoint, device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    subset_info = subset_lists(dataset_payload, args.subset_manifest)
    target_file_ids = sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids']))

    files = {}
    summary_rows = []
    one_step_adv_all = []
    horizon_adv_all = []
    pos_to_neg = 0
    neg_to_pos = 0
    same_sign = 0
    zero_cases = 0

    for file_id in target_file_ids:
        file_payload = simulator_file_payload(file_id, dataset_payload['files'][file_id], dataset_payload['meta'], model, device)
        cache_tables = compute_h_step_tables(
            file_payload,
            dataset_payload['meta'],
            switch_cost=float(args.switch_cost),
            horizon=int(args.horizon),
            gamma=float(args.gamma),
        )
        file_payload.update(cache_tables)
        files[file_id] = file_payload

        one_step_adv = np.asarray(cache_tables['q_h1'][..., 1] - cache_tables['q_h1'][..., 0], dtype=np.float32)
        horizon_adv = np.asarray(cache_tables['q_h'][..., 1] - cache_tables['q_h'][..., 0], dtype=np.float32)
        one_step_adv_all.append(one_step_adv.reshape(-1))
        horizon_adv_all.append(horizon_adv.reshape(-1))

        sign1 = np.sign(one_step_adv)
        signh = np.sign(horizon_adv)
        pos_to_neg += int(np.sum((sign1 > 0) & (signh < 0)))
        neg_to_pos += int(np.sum((sign1 < 0) & (signh > 0)))
        same_sign += int(np.sum((sign1 == signh) & (sign1 != 0)))
        zero_cases += int(np.sum((sign1 == 0) | (signh == 0)))

        summary_rows.append({
            'file_id': file_id,
            'split': file_payload['split'],
            'num_states': int(one_step_adv.size),
            'one_step_positive_ratio': float(np.mean(one_step_adv > 0.0)),
            'h_step_positive_ratio': float(np.mean(horizon_adv > 0.0)),
            'one_step_mean': float(np.mean(one_step_adv)),
            'h_step_mean': float(np.mean(horizon_adv)),
            'mean_delta_h_minus_1': float(np.mean(horizon_adv - one_step_adv)),
            'pos_to_neg': int(np.sum((sign1 > 0) & (signh < 0))),
            'neg_to_pos': int(np.sum((sign1 < 0) & (signh > 0))),
            'same_sign_nonzero': int(np.sum((sign1 == signh) & (sign1 != 0))),
            'zero_cases': int(np.sum((sign1 == 0) | (signh == 0))),
        })

    one_step_adv_all = np.concatenate(one_step_adv_all) if one_step_adv_all else np.zeros((0,), dtype=np.float32)
    horizon_adv_all = np.concatenate(horizon_adv_all) if horizon_adv_all else np.zeros((0,), dtype=np.float32)
    cache_payload = {
        'task': 'task651',
        'teacher_task_id': str(args.teacher_task_id),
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
        'task': 'task651',
        'purpose': 'Short-horizon residual gain cache for KEEP_BASE vs OVERRIDE_HOLD on top of task640v2_both.',
        'dataset_path': args.dataset_path,
        'base_checkpoint': args.base_checkpoint,
        'subset_tag': subset_info['tag'],
        'switch_cost': float(args.switch_cost),
        'horizon': int(args.horizon),
        'gamma': float(args.gamma),
        'num_files': len(files),
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'simulator_definition': {
            'state': ['file_id', 'segment_idx', 'prev_yaw_idx', 'prev_action_id', 'task640_base_context', 'base_score_vector'],
            'action_space': ['KEEP_BASE', 'OVERRIDE_HOLD'],
            'transition': 'deterministic; KEEP_BASE follows the base action transition, OVERRIDE_HOLD keeps previous yaw and sets previous action to hold',
        },
        'reward_definition': {
            'one_step': 'utility(override_action) - utility(base_action)',
            'h_step': 'max over residual actions for H-step discounted cumulative gain relative to the base rollout',
        },
        'sign_flip_stats': {
            'num_states': int(one_step_adv_all.size),
            'one_step_positive_ratio': float(np.mean(one_step_adv_all > 0.0)) if one_step_adv_all.size else 0.0,
            'h_step_positive_ratio': float(np.mean(horizon_adv_all > 0.0)) if horizon_adv_all.size else 0.0,
            'one_step_mean': float(np.mean(one_step_adv_all)) if one_step_adv_all.size else 0.0,
            'h_step_mean': float(np.mean(horizon_adv_all)) if horizon_adv_all.size else 0.0,
            'mean_delta_h_minus_1': float(np.mean(horizon_adv_all - one_step_adv_all)) if one_step_adv_all.size else 0.0,
            'pos_to_neg': int(pos_to_neg),
            'neg_to_pos': int(neg_to_pos),
            'same_sign_nonzero': int(same_sign),
            'zero_cases': int(zero_cases),
        },
        'per_file': summary_rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task651 Reward Cache\n\n')
        fid.write(f'- subset_tag: `{subset_info["tag"]}`\n')
        fid.write(f'- base_checkpoint: `{args.base_checkpoint}`\n')
        fid.write(f'- switch_cost: `{float(args.switch_cost):.6f}`\n')
        fid.write(f'- horizon: `{int(args.horizon)}`\n')
        fid.write(f'- gamma: `{float(args.gamma):.4f}`\n')
        fid.write(f'- one_step_positive_ratio: `{summary["sign_flip_stats"]["one_step_positive_ratio"]:.6f}`\n')
        fid.write(f'- h_step_positive_ratio: `{summary["sign_flip_stats"]["h_step_positive_ratio"]:.6f}`\n')
        fid.write(f'- pos_to_neg: `{pos_to_neg}`\n')
        fid.write(f'- neg_to_pos: `{neg_to_pos}`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(summary_rows[0].keys()) if summary_rows else ['file_id'])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(json.dumps({
        'reward_cache_path': args.output_path,
        'subset_tag': subset_info['tag'],
        'num_files': len(files),
        'horizon': int(args.horizon),
        'gamma': float(args.gamma),
    }, indent=2))


def compute_h_step_tables(file_payload, meta, switch_cost, horizon, gamma):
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
                    next_keep_prev_idx, next_keep_prev_action = next_state_from_action(base_action, prev_idx, action_meta, prev_yaw_candidates_rad)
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
        oracle_suffix_tag=f'task651_planner_{cache_payload["subset_tag"]}_{label}',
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
        oracle_suffix_tag=f'task651_base_{cache_payload["subset_tag"]}_{label}',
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

    planner_policy_tables = {}
    base_action_tables = {}
    for file_id in cache_payload['train_file_ids'] + cache_payload['val_file_ids']:
        planner_policy_tables[file_id] = cache_payload['files'][file_id]['policy_table_h']
        base_action_tables[file_id] = cache_payload['files'][file_id]['base_action_table']

    current_task640v2 = refs.get('task640v2')
    headroom_exists = bool(
        planner_val['planner_gain_over_base'] > 0.0 and current_task640v2 is not None and float(planner_val['induced_seld']['SELD']) <= float(current_task640v2)
    )
    summary = {
        'task': 'task651',
        'purpose': 'Planner-first short-horizon reward validation using exact H-step residual planning over KEEP_BASE vs OVERRIDE_HOLD',
        'subset_tag': subset_tag,
        'reward_cache_path': args.reward_cache_path,
        'base_checkpoint': cache_payload['base_checkpoint'],
        'switch_cost': float(cache_payload['switch_cost']),
        'horizon': int(cache_payload['horizon']),
        'gamma': float(cache_payload['gamma']),
        'residual_action_space': ['KEEP_BASE', 'OVERRIDE_HOLD'],
        'reward_definition': {
            'one_step': 'utility(override_action) - utility(base_action)',
            'h_step': 'optimal H-step discounted residual gain with gamma',
        },
        'planner_method': 'finite-horizon exact planning with cached Q_H(s, a)',
        'planner_train': planner_train,
        'planner_val': planner_val,
        'base_train': base_train,
        'base_val': base_val,
        'headroom_exists': headroom_exists,
        'interpretation': (
            'Task651 replaces task650 one-step gain with a cached H-step residual gain. '
            'If the exact planner still cannot beat current task640v2_both on the requested split, the reward is still misaligned and RL should stop.'
        ),
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task651 Planner Summary\n\n')
        fid.write(f'- subset_tag: `{subset_tag}`\n')
        fid.write(f'- reward_cache_path: `{args.reward_cache_path}`\n')
        fid.write(f'- horizon: `{int(cache_payload["horizon"]):d}`\n')
        fid.write(f'- gamma: `{float(cache_payload["gamma"]):.4f}`\n')
        fid.write(f'- planner_val_seld: `{planner_val["induced_seld"]["SELD"]:.6f}`\n')
        fid.write(f'- base_val_seld_on_same_subset: `{base_val["induced_seld"]["SELD"]:.6f}`\n')
        fid.write(f'- planner_gain_over_base: `{planner_val["planner_gain_over_base"]:.6f}`\n')
        fid.write(f'- planner_override_rate: `{planner_val["planner_override_rate"]:.6f}`\n')
        fid.write(f'- planner_hold_ratio: `{planner_val["imitation_metrics"]["hold_ratio"]:.6f}`\n')
        fid.write(f'- headroom_exists: `{headroom_exists}`\n')
    torch.save({
        'reward_cache_path': args.reward_cache_path,
        'subset_tag': subset_tag,
        'switch_cost': float(cache_payload['switch_cost']),
        'horizon': int(cache_payload['horizon']),
        'gamma': float(cache_payload['gamma']),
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
        'headroom_exists': headroom_exists,
    }, indent=2))


def cmd_train(args):
    plan_payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    cache_path = plan_payload['reward_cache_path']
    cache_payload = torch.load(cache_path, map_location='cpu', weights_only=False)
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
            fid.write('# Task651 Imitation Skipped\n\n- reason: `planner headroom gate failed`\n')
        print(json.dumps(summary, indent=2))
        return

    device = pick_device(args.device)
    model, mean, std, train_summary = train_residual_policy(
        sim_payload=cache_payload,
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
        'reward_cache_path': cache_path,
        'train_summary': train_summary,
    }, args.checkpoint_path)
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump({'status': 'trained', 'checkpoint_path': args.checkpoint_path, 'plan_payload_path': args.plan_payload_path, 'train_summary': train_summary}, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task651 Imitation Training\n\n')
        fid.write(f'- checkpoint_path: `{args.checkpoint_path}`\n')
        fid.write(f'- val_loss: `{train_summary["val_loss"]:.6f}`\n')
        fid.write(f'- val_accuracy: `{train_summary["val_accuracy"]:.6f}`\n')
        fid.write(f'- val_positive_rate: `{train_summary["val_positive_rate"]:.6f}`\n')
    print(json.dumps({'checkpoint_path': args.checkpoint_path, 'train_summary': train_summary}, indent=2))


def cmd_eval(args):
    plan_payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    cache_payload = torch.load(plan_payload['reward_cache_path'], map_location='cpu', weights_only=False)
    refs = compare_refs(
        ref_subset_tag(cache_payload['subset_tag']),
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

    rollout_results = []
    total_gain = 0.0
    override_count = 0
    override_possible = 0
    for file_id in cache_payload['val_file_ids']:
        file_payload = cache_payload['files'][file_id]
        tables = {
            'base_action_table': plan_payload['base_action_tables'][file_id],
            'policy_table': plan_payload['planner_policy_tables'][file_id],
            'initial_prev_idx': int(file_payload['initial_prev_idx']),
        }
        bundle = rollout_from_tables(
            file_id,
            file_payload,
            cache_payload['meta'],
            tables,
            switch_cost=float(args.switch_cost),
            mode='imitation',
            residual_model=residual_model,
            mean=mean,
            std=std,
            threshold=float(args.threshold),
        )
        rollout_results.append(bundle.result)
        total_gain += bundle.total_gain
        override_count += bundle.override_count
        override_possible += int(sum(1 for row in bundle.result.rows if row['base_action_id'] != 0))

    induced = evaluate_rollout_bundle(
        rollout_results,
        args.rollout_dir,
        args.induced_output_dir,
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        subset_file_ids=cache_payload['val_file_ids'],
        subset_tag=cache_payload['subset_tag'],
        oracle_suffix_tag=f'task651_eval_{cache_payload["subset_tag"]}',
        force_rebuild=True,
    )
    imitation_metrics = summarize_rollouts(rollout_results, cache_payload['meta'])
    comparison_gaps = build_gaps(induced, refs)
    summary = {
        'task': 'task651',
        'status': 'evaluated',
        'checkpoint': args.checkpoint_path,
        'plan_payload_path': args.plan_payload_path,
        'subset_tag': cache_payload['subset_tag'],
        'threshold': float(args.threshold),
        'switch_cost': float(args.switch_cost),
        'horizon': int(plan_payload['horizon']),
        'gamma': float(plan_payload['gamma']),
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
        writer = csv.DictWriter(fid, fieldnames=['subset_tag', 'threshold', 'switch_cost', 'horizon', 'gamma', 'induced_seld', 'hold_ratio', 'switch_rate', 'final_abs_yaw_mae', 'override_rate', 'planner_imitation_gain_over_base', 'gap_to_task640v2', 'gap_to_lag_prev_teacher'])
        writer.writeheader()
        writer.writerow({
            'subset_tag': cache_payload['subset_tag'],
            'threshold': float(args.threshold),
            'switch_cost': float(args.switch_cost),
            'horizon': int(plan_payload['horizon']),
            'gamma': float(plan_payload['gamma']),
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
        fid.write('# Task651 Planner Imitation Eval\n\n')
        fid.write(f'- induced_seld: `{induced["SELD"]:.6f}`\n')
        fid.write(f'- hold_ratio: `{imitation_metrics["hold_ratio"]:.6f}`\n')
        fid.write(f'- override_rate: `{summary["planner_imitation_override_rate"]:.6f}`\n')
        fid.write(f'- planner_imitation_gain_over_base: `{summary["planner_imitation_gain_over_base"]:.6f}`\n')
    print(json.dumps({
        'subset_tag': cache_payload['subset_tag'],
        'induced_seld': induced['SELD'],
        'hold_ratio': imitation_metrics['hold_ratio'],
        'override_rate': summary['planner_imitation_override_rate'],
        'gap_to_task640v2': comparison_gaps.get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': comparison_gaps.get('gap_to_lag_prev_teacher_SELD'),
    }, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task651 short-horizon planner-first residual RL validation.')
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    build = subparsers.add_parser('build-cache')
    build.add_argument('--teacher-task-id', required=True)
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

    train = subparsers.add_parser('train')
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

    eval_parser = subparsers.add_parser('eval')
    eval_parser.add_argument('--teacher-task-id', required=True)
    eval_parser.add_argument('--evaluator-job-id', required=True)
    eval_parser.add_argument('--plan-payload-path', required=True)
    eval_parser.add_argument('--checkpoint-path', required=True)
    eval_parser.add_argument('--device', default='auto')
    eval_parser.add_argument('--threshold', type=float, default=0.5)
    eval_parser.add_argument('--switch-cost', type=float, default=0.005)
    eval_parser.add_argument('--rollout-dir', required=True)
    eval_parser.add_argument('--induced-output-dir', required=True)
    eval_parser.add_argument('--summary-json', required=True)
    eval_parser.add_argument('--summary-md', required=True)
    eval_parser.add_argument('--summary-csv', required=True)
    eval_parser.add_argument('--task634-ref-summary', default='')
    eval_parser.add_argument('--task635-ref-summary', default='')
    eval_parser.add_argument('--task636-ref-summary', default='')
    eval_parser.add_argument('--task639v3-ref-summary', default='')
    eval_parser.add_argument('--task640v3-ref-summary', default='')
    eval_parser.add_argument('--task640v2-ref-summary', default='')
    eval_parser.set_defaults(func=cmd_eval)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
