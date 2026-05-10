import argparse
import csv
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import torch

from task820_state_features import build_state_vector_variant
from task830_pipeline import (
    DELTA_ACTIONS_DEG,
    NONZERO_ACTION_IDXS,
    ZERO_ACTION_IDX,
    DenseSeldReward,
    analyze_shortcut_counterfactuals_bandit,
    clip_angle_rad_to_range,
    compute_local_file_metrics,
    default_paths,
    deterministic_initial_yaw_deg,
    ensure_dir,
    evaluate_induced_seld_local,
    extract_seld_scalar,
    histogram_entropy,
    load_bandit_policy,
    load_simulator,
    parse_float_tuple,
    pick_device,
    read_ref_summary,
    set_seed,
    summarize_scalar_list,
    write_policy_rollout_csv_bandit,
)
from task830e_scorer_abstain import train_variant

ROOT = '/home/hdavidkim/Audio/ATI_Audio_Prior'
EPS = 1e-8


def resolve_path(path):
    if path is None:
        return None
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT, path)


def reward_table_for_state(reward_env, file_id, seg_idx, start_label_frame, duration_frames, current_yaw_rad):
    rewards = []
    for delta_deg in DELTA_ACTIONS_DEG:
        next_yaw = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
        reward_val, _, _ = reward_env.segment_improvement(
            file_id=file_id,
            seg_idx=int(seg_idx),
            start_label_frame=int(start_label_frame),
            duration_frames=int(duration_frames),
            yaw_before_rad=float(current_yaw_rad),
            yaw_after_rad=float(next_yaw),
        )
        rewards.append(float(reward_val))
    rewards = np.asarray(rewards, dtype=np.float32)
    order = np.argsort(rewards)[::-1]
    best_idx = int(order[0])
    second_idx = int(order[1])
    reward_margin = float(rewards[best_idx] - rewards[second_idx])
    nonzero_advantage = float(np.max(rewards[list(NONZERO_ACTION_IDXS)]) - rewards[ZERO_ACTION_IDX])
    return rewards, best_idx, reward_margin, nonzero_advantage


def scorer_margin_action(model, state_vec, tau, device, nonzero_action_indices=NONZERO_ACTION_IDXS):
    with torch.no_grad():
        scores = model.score_all_actions(torch.from_numpy(state_vec).unsqueeze(0).float().to(device)).cpu().numpy()[0].astype(np.float32, copy=False)
    nonzero_action_indices = tuple(int(v) for v in nonzero_action_indices)
    nonzero_scores = scores[np.asarray(nonzero_action_indices, dtype=np.int64)]
    best_nonzero_local = int(np.argmax(nonzero_scores))
    best_nonzero_idx = int(nonzero_action_indices[best_nonzero_local])
    margin = float(scores[best_nonzero_idx] - scores[ZERO_ACTION_IDX])
    action_idx = int(best_nonzero_idx if margin > float(tau) else ZERO_ACTION_IDX)
    return action_idx, margin, scores


def collect_refresh_split(
    sim_payload,
    file_ids,
    reward_env,
    model,
    state_variant,
    tau,
    initial_yaw_choices_deg,
    device,
    seed,
    split_name,
):
    features = []
    reward_tables = []
    best_actions = []
    reward_margins = []
    nonzero_advantages = []
    file_arr = []
    seg_arr = []
    yaw_arr = []
    prev_action_arr = []
    source_action_arr = []
    source_margin_arr = []
    rows = []

    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        current_yaw_deg = deterministic_initial_yaw_deg(
            file_id=file_id,
            seed=seed,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            split_name=split_name,
        )
        current_yaw_rad = math.radians(float(current_yaw_deg))
        prev_action_idx = int(ZERO_ACTION_IDX)
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for seg_idx in range(nseg):
            state_vec, _ = build_state_vector_variant(
                state_variant,
                reward_env,
                file_payload,
                int(seg_idx),
                current_yaw_rad,
                prev_action_idx,
                DELTA_ACTIONS_DEG,
            )
            start_label_frame = int(file_payload['start_label_frame'][seg_idx])
            duration_frames = int(file_payload['duration_frames'][seg_idx])
            rewards, best_idx, reward_margin, nonzero_advantage = reward_table_for_state(
                reward_env=reward_env,
                file_id=str(file_id),
                seg_idx=int(seg_idx),
                start_label_frame=start_label_frame,
                duration_frames=duration_frames,
                current_yaw_rad=current_yaw_rad,
            )
            source_action_idx, source_margin, source_scores = scorer_margin_action(
                model=model,
                state_vec=state_vec,
                tau=tau,
                device=device,
                nonzero_action_indices=NONZERO_ACTION_IDXS,
            )

            features.append(state_vec.astype(np.float32, copy=False))
            reward_tables.append(rewards.astype(np.float32, copy=False))
            best_actions.append(int(best_idx))
            reward_margins.append(float(reward_margin))
            nonzero_advantages.append(float(nonzero_advantage))
            file_arr.append(str(file_id))
            seg_arr.append(int(seg_idx))
            yaw_arr.append(float(math.degrees(current_yaw_rad)))
            prev_action_arr.append(int(prev_action_idx))
            source_action_arr.append(int(source_action_idx))
            source_margin_arr.append(float(source_margin))
            rows.append({
                'split': split_name,
                'file': str(file_id),
                'seg_idx': int(seg_idx),
                'current_yaw_deg': float(math.degrees(current_yaw_rad)),
                'prev_action_idx': int(prev_action_idx),
                'source_action_idx': int(source_action_idx),
                'source_margin': float(source_margin),
                'source_score_m15': float(source_scores[0]),
                'source_score_0': float(source_scores[1]),
                'source_score_p15': float(source_scores[2]),
                'r_m15': float(rewards[0]),
                'r_0': float(rewards[1]),
                'r_p15': float(rewards[2]),
                'best_action_idx': int(best_idx),
                'reward_margin': float(reward_margin),
                'nonzero_advantage': float(nonzero_advantage),
            })

            current_yaw_rad = clip_angle_rad_to_range(
                current_yaw_rad + math.radians(float(DELTA_ACTIONS_DEG[source_action_idx])),
                -90.0,
                90.0,
            )
            prev_action_idx = int(source_action_idx)

    out = {
        'x_state_a': np.stack(features, axis=0).astype(np.float32),
        'reward_table': np.stack(reward_tables, axis=0).astype(np.float32),
        'best_action': np.asarray(best_actions, dtype=np.int64),
        'reward_margin': np.asarray(reward_margins, dtype=np.float32),
        'nonzero_advantage': np.asarray(nonzero_advantages, dtype=np.float32),
        'file_id': np.asarray(file_arr),
        'seg_idx': np.asarray(seg_arr, dtype=np.int64),
        'current_yaw_deg': np.asarray(yaw_arr, dtype=np.float32),
        'prev_action_idx': np.asarray(prev_action_arr, dtype=np.int64),
        'source_action_idx': np.asarray(source_action_arr, dtype=np.int64),
        'source_margin': np.asarray(source_margin_arr, dtype=np.float32),
        'rows': rows,
    }
    return out


def subset_original_split(data, split_name, state_variant, count, seed):
    x = data[f'{split_name}_x_{state_variant}'].astype(np.float32)
    reward_table = data[f'{split_name}_reward_table'].astype(np.float32)
    best_action = data[f'{split_name}_best_action'].astype(np.int64)
    reward_margin = data[f'{split_name}_reward_margin'].astype(np.float32)
    file_id = data[f'{split_name}_file_id']
    seg_idx = data[f'{split_name}_seg_idx'].astype(np.int64)
    current_yaw_deg = data[f'{split_name}_current_yaw_deg'].astype(np.float32)
    prev_action_idx = data[f'{split_name}_prev_action_idx'].astype(np.int64)
    nonzero_advantage = np.max(reward_table[:, list(NONZERO_ACTION_IDXS)], axis=1) - reward_table[:, ZERO_ACTION_IDX]

    rng = np.random.default_rng(int(seed))
    total = int(x.shape[0])
    count = min(int(count), total)
    idx = rng.choice(total, size=count, replace=False)
    idx.sort()
    return {
        'x_state_a': x[idx],
        'reward_table': reward_table[idx],
        'best_action': best_action[idx],
        'reward_margin': reward_margin[idx],
        'nonzero_advantage': nonzero_advantage[idx].astype(np.float32),
        'file_id': file_id[idx],
        'seg_idx': seg_idx[idx],
        'current_yaw_deg': current_yaw_deg[idx],
        'prev_action_idx': prev_action_idx[idx],
        'source_action_idx': np.full((count,), -1, dtype=np.int64),
        'source_margin': np.zeros((count,), dtype=np.float32),
        'rows': [],
    }


def concat_payloads(payload_a, payload_b):
    out = {}
    for key in ['x_state_a', 'reward_table', 'best_action', 'reward_margin', 'nonzero_advantage', 'file_id', 'seg_idx', 'current_yaw_deg', 'prev_action_idx', 'source_action_idx', 'source_margin']:
        out[key] = np.concatenate([payload_a[key], payload_b[key]], axis=0)
    out['rows'] = list(payload_a.get('rows', [])) + list(payload_b.get('rows', []))
    return out


def summarize_payload(payload):
    best_action = np.asarray(payload['best_action'], dtype=np.int64)
    reward_margin = np.asarray(payload['reward_margin'], dtype=np.float32)
    nonzero_advantage = np.asarray(payload['nonzero_advantage'], dtype=np.float32)
    source_action = np.asarray(payload['source_action_idx'], dtype=np.int64)
    out = {
        'count': int(best_action.shape[0]),
        'best_action_histogram': np.bincount(best_action, minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        'best_action_plus15_ratio': float(np.mean(best_action == 2)),
        'best_action_hold_ratio': float(np.mean(best_action == 1)),
        'reward_margin_summary': summarize_scalar_list(reward_margin),
        'nonzero_advantage_summary': summarize_scalar_list(nonzero_advantage),
        'nonzero_better_than_keep_rate': float(np.mean(nonzero_advantage > 0.0)),
    }
    valid_source = source_action >= 0
    if np.any(valid_source):
        out['source_action_histogram'] = np.bincount(source_action[valid_source], minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist()
        out['source_plus15_ratio'] = float(np.mean(source_action[valid_source] == 2))
        out['source_hold_ratio'] = float(np.mean(source_action[valid_source] == 1))
        out['source_margin_summary'] = summarize_scalar_list(np.asarray(payload['source_margin'], dtype=np.float32)[valid_source])
    return out


def histogram_l1(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = a / np.clip(np.sum(a), EPS, None)
    b = b / np.clip(np.sum(b), EPS, None)
    return float(np.sum(np.abs(a - b)))


def save_refresh_dataset(dataset_npz, metadata_csv, summary_json, original_data, refreshed_train, refreshed_val, mixed_train, mixed_val, source_info, mix_ratio):
    ensure_dir(os.path.dirname(dataset_npz))
    np.savez_compressed(
        dataset_npz,
        delta_actions_deg=np.asarray(DELTA_ACTIONS_DEG, dtype=np.float32),
        train_x_state_a=mixed_train['x_state_a'],
        val_x_state_a=mixed_val['x_state_a'],
        train_reward_table=mixed_train['reward_table'],
        val_reward_table=mixed_val['reward_table'],
        train_best_action=mixed_train['best_action'],
        val_best_action=mixed_val['best_action'],
        train_reward_margin=mixed_train['reward_margin'],
        val_reward_margin=mixed_val['reward_margin'],
        train_file_id=mixed_train['file_id'],
        val_file_id=mixed_val['file_id'],
        train_seg_idx=mixed_train['seg_idx'],
        val_seg_idx=mixed_val['seg_idx'],
        train_current_yaw_deg=mixed_train['current_yaw_deg'],
        val_current_yaw_deg=mixed_val['current_yaw_deg'],
        train_prev_action_idx=mixed_train['prev_action_idx'],
        val_prev_action_idx=mixed_val['prev_action_idx'],
    )

    with open(metadata_csv, 'w', encoding='utf-8', newline='') as f:
        fieldnames = [
            'dataset_split',
            'source',
            'file',
            'seg_idx',
            'current_yaw_deg',
            'prev_action_idx',
            'source_action_idx',
            'source_margin',
            'r_m15',
            'r_0',
            'r_p15',
            'best_action_idx',
            'reward_margin',
            'nonzero_advantage',
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dataset_split, rows in [('train_refreshed', refreshed_train['rows']), ('val_refreshed', refreshed_val['rows'])]:
            for row in rows:
                writer.writerow({
                    'dataset_split': dataset_split,
                    'source': 'refreshed',
                    **{k: row.get(k) for k in fieldnames if k not in ('dataset_split', 'source')},
                })

    original_train_summary = {
        'count': int(original_data['train_best_action'].shape[0]),
        'best_action_histogram': np.bincount(original_data['train_best_action'].astype(np.int64), minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        'reward_margin_summary': summarize_scalar_list(original_data['train_reward_margin'].astype(np.float32)),
        'nonzero_advantage_summary': summarize_scalar_list(
            np.max(original_data['train_reward_table'].astype(np.float32)[:, list(NONZERO_ACTION_IDXS)], axis=1)
            - original_data['train_reward_table'].astype(np.float32)[:, ZERO_ACTION_IDX]
        ),
    }
    original_val_summary = {
        'count': int(original_data['val_best_action'].shape[0]),
        'best_action_histogram': np.bincount(original_data['val_best_action'].astype(np.int64), minlength=len(DELTA_ACTIONS_DEG)).astype(int).tolist(),
        'reward_margin_summary': summarize_scalar_list(original_data['val_reward_margin'].astype(np.float32)),
        'nonzero_advantage_summary': summarize_scalar_list(
            np.max(original_data['val_reward_table'].astype(np.float32)[:, list(NONZERO_ACTION_IDXS)], axis=1)
            - original_data['val_reward_table'].astype(np.float32)[:, ZERO_ACTION_IDX]
        ),
    }
    refreshed_train_summary = summarize_payload(refreshed_train)
    refreshed_val_summary = summarize_payload(refreshed_val)
    mixed_train_summary = summarize_payload(mixed_train)
    mixed_val_summary = summarize_payload(mixed_val)

    summary = {
        'task': 'task830f',
        'branch_type': 'closed_loop_dataset_refresh_sanity_check',
        'dataset_npz': dataset_npz,
        'metadata_csv': metadata_csv,
        'mix_ratio_refreshed': float(mix_ratio),
        'source_policy': source_info,
        'original_train': original_train_summary,
        'original_val': original_val_summary,
        'refreshed_train': refreshed_train_summary,
        'refreshed_val': refreshed_val_summary,
        'mixed_train': mixed_train_summary,
        'mixed_val': mixed_val_summary,
        'distribution_shift': {
            'train_best_action_hist_l1_original_vs_refreshed': histogram_l1(original_train_summary['best_action_histogram'], refreshed_train_summary['best_action_histogram']),
            'val_best_action_hist_l1_original_vs_refreshed': histogram_l1(original_val_summary['best_action_histogram'], refreshed_val_summary['best_action_histogram']),
            'train_reward_margin_mean_original': float(original_train_summary['reward_margin_summary']['mean']),
            'train_reward_margin_mean_refreshed': float(refreshed_train_summary['reward_margin_summary']['mean']),
            'val_reward_margin_mean_original': float(original_val_summary['reward_margin_summary']['mean']),
            'val_reward_margin_mean_refreshed': float(refreshed_val_summary['reward_margin_summary']['mean']),
            'train_nonzero_advantage_mean_original': float(original_train_summary['nonzero_advantage_summary']['mean']),
            'train_nonzero_advantage_mean_refreshed': float(refreshed_train_summary['nonzero_advantage_summary']['mean']),
            'val_nonzero_advantage_mean_original': float(original_val_summary['nonzero_advantage_summary']['mean']),
            'val_nonzero_advantage_mean_refreshed': float(refreshed_val_summary['nonzero_advantage_summary']['mean']),
        },
    }
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    return summary


def compute_task640_local_by_file(sim_payload, reward_env, split_name, teacher_task_id):
    defaults = default_paths(split_name, teacher_task_id)
    task640_ref = read_ref_summary(defaults['task640v2_ref'])
    rollout_dir = resolve_path(task640_ref.get('rollout_dir')) if task640_ref else None
    if rollout_dir is None or not os.path.isdir(rollout_dir):
        return {}
    rollout_map = {}
    for fn in sorted(os.listdir(rollout_dir)):
        if not fn.endswith('.csv'):
            continue
        yaw_schedule = []
        with open(os.path.join(rollout_dir, fn), newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                yaw_schedule.append(float(row['yaw_rad']))
        rollout_map[fn[:-4]] = {'yaw_schedule': yaw_schedule}
    if not rollout_map:
        return {}
    return {row['file']: row for row in compute_local_file_metrics(sim_payload, reward_env, rollout_map)}


def summarize_actual_wide(summary, model_name):
    row = {'model': model_name}
    for item in summary.get('comparison_rows', []):
        prefix = f"{item['split']}_{item['policy_mode']}"
        row[f'{prefix}_seld'] = item['rl_seld']
        if item['policy_mode'] == 'greedy':
            row[f'{item["split"]}_gap_vs_task640'] = item['gap_vs_task640v2_both']
            row[f'{item["split"]}_gap_vs_task702'] = item['gap_vs_task702_best']
            row[f'{item["split"]}_gap_vs_always_p15'] = item['gap_vs_always_p15']
            row[f'{item["split"]}_gap_vs_fixed_yaw0'] = item['gap_vs_fixed_yaw0']
    return row


def evaluate_refreshed_model(ckpt_path, tau, args):
    device = pick_device(args.device)
    ckpt, model = load_bandit_policy(ckpt_path, device=device)
    ckpt = dict(ckpt)
    ckpt['action_selection_mode'] = 'scorer_margin_abstain'
    ckpt['abstain_threshold'] = float(tau)
    ckpt['nonzero_action_indices'] = list(NONZERO_ACTION_IDXS)
    ckpt['task_tag'] = 'task830f'
    state_variant = str(ckpt['state_variant'])

    fixed_always_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task830_bandit_task830c_abstain_soft_state_a_smoke_t612/summary.json'))
    fixed_always_summaries = fixed_always_ref.get('summaries', {}) if fixed_always_ref else {}
    task820_ref = read_ref_summary(os.path.join(ROOT, 'policy_eval/task820_rlonly_task820_smoke_t612/summary.json'))

    eval_root = os.path.join(ROOT, 'policy_eval/task830_bandit_task830f_refresh_reg_margin_state_a_smoke_t612')
    initial_yaws = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))
    rows = []
    file_delta_rows = []
    summaries = {}

    for split_name in ['smoke', 'smallval']:
        defaults = default_paths(split_name, args.teacher_task_id)
        sim_payload = load_simulator(defaults['simulator_path'])
        file_ids = list(sim_payload.get('val_file_ids', []))
        feat_cache_root = os.path.join(eval_root, split_name, '_feat_label_cache')
        reward_env = DenseSeldReward(args.teacher_task_id, args.evaluator_job_id, args.device)
        greedy_rollout_dir = os.path.join(eval_root, split_name, 'greedy_rollouts')
        sampled_rollout_dir = os.path.join(eval_root, split_name, 'sampled_rollouts')

        greedy_stats, greedy_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, greedy_rollout_dir,
            initial_yaws, deterministic=True, device=device,
            sample_temperature=1.0, seed=args.seed, split_name=f'task830f_greedy_{split_name}',
        )
        sampled_stats, sampled_per_file = write_policy_rollout_csv_bandit(
            sim_payload, file_ids, model, reward_env, ckpt, state_variant, sampled_rollout_dir,
            initial_yaws, deterministic=False, device=device,
            sample_temperature=args.sample_temperature, seed=args.sampled_seed, split_name=f'task830f_sampled_{split_name}',
        )

        greedy_induced = evaluate_induced_seld_local(
            rollout_dir=greedy_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830f_refresh_greedy_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'greedy_induced'),
            feat_label_root=feat_cache_root,
        )
        sampled_induced = evaluate_induced_seld_local(
            rollout_dir=sampled_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=defaults['subset_name'],
            oracle_suffix_tag=f'task830f_refresh_sampled_{split_name}',
            induced_output_dir=os.path.join(eval_root, split_name, 'sampled_induced'),
            feat_label_root=feat_cache_root,
        )

        ref_split = fixed_always_summaries.get(split_name, {})
        fixed_yaw0_induced = ref_split.get('fixed_yaw0_induced', {})
        always_p15_induced = ref_split.get('always_p15_induced', {})
        task640_ref = read_ref_summary(defaults['task640v2_ref'])
        task702_ref = read_ref_summary(
            os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA/smoke/summary.json')
            if split_name == 'smoke' else os.path.join(ROOT, 'policy_eval/task702_cls_h1_h128_selectorA_reval/smallval/summary.json')
        )
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        task820_seld = None
        if task820_ref and split_name in task820_ref.get('summaries', {}):
            task820_seld = float(task820_ref['summaries'][split_name]['greedy_induced']['SELD'])

        shortcut_analysis = analyze_shortcut_counterfactuals_bandit(
            sim_payload=sim_payload,
            file_ids=file_ids,
            model=model,
            reward_env=reward_env,
            policy_cfg=ckpt,
            state_variant=state_variant,
            initial_yaw_choices_deg=initial_yaws,
            device=device,
            sample_temperature=args.sample_temperature,
            sampled_seed=args.sampled_seed,
            split_name=split_name,
            analysis_steps=args.analysis_steps,
        )

        fixed_file_delta_path = os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_reg_margin_state_a_smoke_t612/file_delta.csv')
        fixed_file_delta_rows = []
        if os.path.exists(fixed_file_delta_path):
            with open(fixed_file_delta_path, newline='', encoding='utf-8') as f:
                fixed_file_delta_rows = [r for r in csv.DictReader(f) if r['split'] == split_name]
        fixed_local_by = {r['file']: float(r['fixed_yaw0_seld_local']) for r in fixed_file_delta_rows}
        always_local_by = {r['file']: float(r['always_p15_seld_local']) for r in fixed_file_delta_rows}
        task640_local_by = compute_task640_local_by_file(sim_payload, reward_env, split_name, args.teacher_task_id)
        greedy_local_rows = compute_local_file_metrics(sim_payload, reward_env, greedy_per_file)
        for row in greedy_local_rows:
            file_id = row['file']
            file_delta_rows.append({
                'model': 'refreshed_reg_margin',
                'split': split_name,
                'file': file_id,
                'policy_seld_local': float(row['SELD']),
                'fixed_yaw0_seld_local': fixed_local_by.get(file_id),
                'always_p15_seld_local': always_local_by.get(file_id),
                'task640_seld_local': float(task640_local_by[file_id]['SELD']) if file_id in task640_local_by else None,
                'delta_vs_fixed_yaw0_local': None if file_id not in fixed_local_by else float(row['SELD'] - fixed_local_by[file_id]),
                'delta_vs_always_p15_local': None if file_id not in always_local_by else float(row['SELD'] - always_local_by[file_id]),
                'delta_vs_task640_local': None if file_id not in task640_local_by else float(row['SELD'] - float(task640_local_by[file_id]['SELD'])),
            })

        for policy_mode, induced, stats in [('greedy', greedy_induced, greedy_stats), ('sampled', sampled_induced, sampled_stats)]:
            rows.append({
                'model': 'refreshed_reg_margin',
                'tau': float(tau),
                'split': split_name,
                'policy_mode': policy_mode,
                'rl_seld': float(induced['SELD']),
                'fixed_yaw0_seld': float(fixed_yaw0_induced.get('SELD')),
                'always_p15_seld': float(always_p15_induced.get('SELD')),
                'gap_vs_fixed_yaw0': float(induced['SELD'] - float(fixed_yaw0_induced.get('SELD'))),
                'gap_vs_always_p15': float(induced['SELD'] - float(always_p15_induced.get('SELD'))),
                'task640v2_both_seld': task640_seld,
                'gap_vs_task640v2_both': None if task640_seld is None else float(induced['SELD'] - task640_seld),
                'task702_best_seld': task702_seld,
                'gap_vs_task702_best': None if task702_seld is None else float(induced['SELD'] - task702_seld),
                'task820_greedy_seld': task820_seld,
                'gap_vs_task820_greedy': None if task820_seld is None else float(induced['SELD'] - task820_seld),
                'abstain_rate': float(stats.get('abstain_rate', stats['hold_ratio'])),
                'intervene_rate': float(stats.get('intervene_rate', stats['override_rate'])),
                'intervene_precision': float(stats.get('intervene_precision', 0.0)),
                'false_intervention_rate': float(stats.get('false_intervention_rate', 0.0)),
                'intervention_success_rate': float(stats.get('intervention_success_rate', 0.0)),
                'mean_intervention_gain': float(stats.get('mean_intervention_gain', 0.0)),
                'hold_ratio': float(stats['hold_ratio']),
                'override_rate': float(stats['override_rate']),
                'switch_rate': float(stats['switch_rate']),
                'avg_yaw_change_deg': float(stats['avg_yaw_change_deg']),
                'action_histogram': stats['action_histogram'],
                'action_entropy': histogram_entropy(stats['action_histogram']),
                'state_policy_entropy': float(stats['state_policy_entropy']),
                'prob_margin_mean': float(stats['prob_margin_summary']['mean']),
                'logit_margin_mean': float(stats['logit_margin_summary']['mean']),
                'chosen_prob_mean': float(stats['chosen_prob_summary']['mean']),
                'max_prob_mean': float(stats['max_prob_summary']['mean']),
                'first_action_histogram': stats['first_action_histogram'],
            })

        summaries[split_name] = {
            'greedy_induced': greedy_induced,
            'sampled_induced': sampled_induced,
            'fixed_yaw0_induced': fixed_yaw0_induced,
            'always_p15_induced': always_p15_induced,
            'greedy_rollout_stats': greedy_stats,
            'sampled_rollout_stats': sampled_stats,
            'shortcut_analysis': shortcut_analysis,
        }

    out = {
        'task': 'task830f',
        'branch_type': 'closed_loop_dataset_refresh_eval',
        'checkpoint_path': ckpt_path,
        'state_variant': state_variant,
        'objective': str(ckpt.get('objective')),
        'model_kind': str(ckpt.get('model_kind')),
        'selected_tau': float(tau),
        'summaries': summaries,
        'comparison_rows': rows,
        'file_delta_rows': file_delta_rows,
    }
    ensure_dir(eval_root)
    with open(os.path.join(eval_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(eval_root, 'results.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(eval_root, 'file_delta.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(file_delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(file_delta_rows)
    return out


def build_behavior_rows(model_name, summary):
    rows = []
    for split_name in ['smoke', 'smallval']:
        for policy_mode in ['greedy', 'sampled']:
            shortcut = summary['summaries'][split_name]['shortcut_analysis'][policy_mode]['cross_yaw_state_dependence']
            compare_row = next(
                row for row in summary['comparison_rows']
                if row['split'] == split_name and row['policy_mode'] == policy_mode
            )
            rows.append({
                'model': model_name,
                'split': split_name,
                'policy_mode': policy_mode,
                'action_histogram': compare_row['action_histogram'],
                'plus15_ratio': float(compare_row['action_histogram'][2] / max(sum(compare_row['action_histogram']), 1)),
                'hold_ratio': float(compare_row['hold_ratio']),
                'abstain_rate': float(compare_row['abstain_rate']),
                'intervene_rate': float(compare_row['intervene_rate']),
                'intervene_precision': float(compare_row['intervene_precision']),
                'false_intervention_rate': float(compare_row['false_intervention_rate']),
                'mean_intervention_gain': float(compare_row['mean_intervention_gain']),
                'same_first_action_across_init_yaws_rate': float(shortcut['same_first_action_across_all_initial_yaws_rate']),
                'same_first_three_prefix_across_init_yaws_rate': float(shortcut['same_first_three_prefix_across_all_initial_yaws_rate']),
                'mean_unique_first_actions_per_file': float(shortcut['mean_unique_first_actions_per_file']),
                'state_policy_entropy': float(compare_row['state_policy_entropy']),
                'prob_margin_mean': float(compare_row['prob_margin_mean']),
                'logit_margin_mean': float(compare_row['logit_margin_mean']),
            })
    return rows


def load_original_reg_margin_summary():
    return read_ref_summary(os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_reg_margin_state_a_smoke_t612/summary.json'))


def load_original_reg_margin_file_delta():
    path = os.path.join(ROOT, 'policy_eval/task830_bandit_task830e_reg_margin_state_a_smoke_t612/file_delta.csv')
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['model'] = 'original_reg_margin'
    return rows


def main():
    ap = argparse.ArgumentParser(description='Task830F closed-loop dataset refresh / DAgger-like scorer bandit sanity check')
    ap.add_argument('--teacher-task-id', default='612')
    ap.add_argument('--evaluator-job-id', default='oracle612')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--state-variant', default='state_a')
    ap.add_argument('--dataset-npz', default=os.path.join(ROOT, 'results_l2/task830_bandit/dataset_smoke_t612/dataset.npz'))
    ap.add_argument('--source-checkpoint', default=os.path.join(ROOT, 'results_l2/task830_bandit/task830e_scorer_abstain_state_a_smoke_t612/reg_margin/best.pt'))
    ap.add_argument('--source-variant-name', default='task830e_reg_margin')
    ap.add_argument('--source-abstain-threshold', type=float, default=0.0)
    ap.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    ap.add_argument('--mix-ratio-refreshed', type=float, default=0.5)
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--action-embed-dim', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--max-epochs', type=int, default=40)
    ap.add_argument('--sample-temperature', type=float, default=1.0)
    ap.add_argument('--sampled-seed', type=int, default=19)
    ap.add_argument('--analysis-steps', type=int, default=3)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output-root', default=os.path.join(ROOT, 'results_l2/task830_bandit/task830f_refresh_state_a_smoke_t612'))
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_root)
    initial_yaw_choices_deg = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))
    source_ckpt_path = resolve_path(args.source_checkpoint)
    source_ckpt, source_model = load_bandit_policy(source_ckpt_path, device=pick_device(args.device))
    source_model.eval()

    original_data = np.load(args.dataset_npz, allow_pickle=True)
    smoke_defaults = default_paths('smoke', args.teacher_task_id)
    sim_payload = load_simulator(smoke_defaults['simulator_path'])
    reward_env = DenseSeldReward(args.teacher_task_id, args.evaluator_job_id, args.device)

    refreshed_train = collect_refresh_split(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('train_file_ids', [])),
        reward_env=reward_env,
        model=source_model,
        state_variant=args.state_variant,
        tau=args.source_abstain_threshold,
        initial_yaw_choices_deg=initial_yaw_choices_deg,
        device=pick_device(args.device),
        seed=args.seed,
        split_name='task830f_refresh_train',
    )
    refreshed_val = collect_refresh_split(
        sim_payload=sim_payload,
        file_ids=list(sim_payload.get('val_file_ids', [])),
        reward_env=reward_env,
        model=source_model,
        state_variant=args.state_variant,
        tau=args.source_abstain_threshold,
        initial_yaw_choices_deg=initial_yaw_choices_deg,
        device=pick_device(args.device),
        seed=args.seed,
        split_name='task830f_refresh_val',
    )

    refreshed_fraction = float(args.mix_ratio_refreshed)
    refreshed_fraction = min(max(refreshed_fraction, 1e-3), 1.0)
    train_orig_pick = int(round(refreshed_train['best_action'].shape[0] * (1.0 - refreshed_fraction) / refreshed_fraction))
    val_orig_pick = int(round(refreshed_val['best_action'].shape[0] * (1.0 - refreshed_fraction) / refreshed_fraction))
    original_train_subset = subset_original_split(original_data, 'train', args.state_variant, train_orig_pick, args.seed + 101)
    original_val_subset = subset_original_split(original_data, 'val', args.state_variant, val_orig_pick, args.seed + 202)
    mixed_train = concat_payloads(refreshed_train, original_train_subset)
    mixed_val = concat_payloads(refreshed_val, original_val_subset)

    dataset_npz = os.path.join(args.output_root, 'dataset_refresh_mix50.npz')
    metadata_csv = os.path.join(args.output_root, 'dataset_refresh_rows.csv')
    dataset_summary_json = os.path.join(args.output_root, 'task830f_dataset_refresh_summary.json')
    source_info = {
        'checkpoint_path': source_ckpt_path,
        'variant_name': args.source_variant_name,
        'state_variant': str(source_ckpt.get('state_variant', args.state_variant)),
        'objective': str(source_ckpt.get('objective')),
        'readout': 'scorer_margin_abstain',
        'abstain_threshold': float(args.source_abstain_threshold),
        'selection_reason': 'task830E reg_margin was the best-behaved scorer-abstain variant; reg_rank_margin was numerically stronger on small-val but degenerated to exact always +15, so it is a poor refresh source for a distribution-shift sanity check.',
    }
    dataset_summary = save_refresh_dataset(
        dataset_npz=dataset_npz,
        metadata_csv=metadata_csv,
        summary_json=dataset_summary_json,
        original_data=original_data,
        refreshed_train=refreshed_train,
        refreshed_val=refreshed_val,
        mixed_train=mixed_train,
        mixed_val=mixed_val,
        source_info=source_info,
        mix_ratio=refreshed_fraction,
    )

    train_args = SimpleNamespace(
        teacher_task_id=args.teacher_task_id,
        state_variant=args.state_variant,
        dataset_npz=dataset_npz,
        device=args.device,
        hidden_dim=args.hidden_dim,
        action_embed_dim=args.action_embed_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        rank_delta=0.005,
        rank_loss_weight=0.5,
        tau_candidates=(float(args.source_abstain_threshold),),
        seed=args.seed,
        output_root=args.output_root,
    )
    refresh_variant_name = 'refresh_reg_margin_mix50'
    refreshed_ckpt_path, refreshed_train_summary = train_variant(
        args=train_args,
        variant_name=refresh_variant_name,
        use_rank_aux=False,
        x_train=mixed_train['x_state_a'],
        reward_train=mixed_train['reward_table'],
        x_val=mixed_val['x_state_a'],
        reward_val=mixed_val['reward_table'],
        best_val=mixed_val['best_action'],
    )

    refreshed_actual_summary = evaluate_refreshed_model(
        ckpt_path=refreshed_ckpt_path,
        tau=float(args.source_abstain_threshold),
        args=args,
    )

    original_summary = load_original_reg_margin_summary()
    actual_rows = [
        summarize_actual_wide(original_summary, 'original_reg_margin'),
        summarize_actual_wide(refreshed_actual_summary, 'refreshed_reg_margin'),
    ]
    behavior_rows = build_behavior_rows('original_reg_margin', original_summary) + build_behavior_rows('refreshed_reg_margin', refreshed_actual_summary)
    file_delta_rows = load_original_reg_margin_file_delta() + refreshed_actual_summary['file_delta_rows']

    with open(os.path.join(args.output_root, 'task830f_actual.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(actual_rows[0].keys()))
        writer.writeheader()
        writer.writerows(actual_rows)
    with open(os.path.join(args.output_root, 'task830f_behavior.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(behavior_rows[0].keys()))
        writer.writeheader()
        writer.writerows(behavior_rows)
    with open(os.path.join(args.output_root, 'task830f_file_delta.csv'), 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(file_delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(file_delta_rows)

    original_smallval_greedy = next(row for row in original_summary['comparison_rows'] if row['split'] == 'smallval' and row['policy_mode'] == 'greedy')
    refreshed_smallval_greedy = next(row for row in refreshed_actual_summary['comparison_rows'] if row['split'] == 'smallval' and row['policy_mode'] == 'greedy')
    original_smoke_greedy = next(row for row in original_summary['comparison_rows'] if row['split'] == 'smoke' and row['policy_mode'] == 'greedy')
    refreshed_smoke_greedy = next(row for row in refreshed_actual_summary['comparison_rows'] if row['split'] == 'smoke' and row['policy_mode'] == 'greedy')

    summary = {
        'task': 'task830f',
        'source_policy': source_info,
        'dataset_refresh_summary': dataset_summary,
        'refreshed_train_summary': refreshed_train_summary,
        'original_actual': actual_rows[0],
        'refreshed_actual': actual_rows[1],
        'behavior_rows': behavior_rows,
        'diagnosis': {
            'question': 'Does a single closed-loop dataset refresh reduce fixed offline bandit dataset mismatch enough to improve scorer-margin selective intervention quality?',
            'refresh_helped_smallval_greedy': bool(float(refreshed_smallval_greedy['rl_seld']) < float(original_smallval_greedy['rl_seld']) - 1e-9),
            'refresh_helped_smoke_greedy': bool(float(refreshed_smoke_greedy['rl_seld']) < float(original_smoke_greedy['rl_seld']) - 1e-9),
            'smallval_greedy_delta': float(refreshed_smallval_greedy['rl_seld'] - original_smallval_greedy['rl_seld']),
            'smoke_greedy_delta': float(refreshed_smoke_greedy['rl_seld'] - original_smoke_greedy['rl_seld']),
            'continue_recommendation': 'continue_if_refresh_improves' if float(refreshed_smallval_greedy['rl_seld']) < float(original_smallval_greedy['rl_seld']) else 'stop_or_reframe_task830_line',
        },
    }
    with open(os.path.join(args.output_root, 'task830f_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({
        'output_root': args.output_root,
        'dataset_summary_json': dataset_summary_json,
        'refreshed_checkpoint': refreshed_ckpt_path,
        'original_smallval_greedy_seld': float(original_smallval_greedy['rl_seld']),
        'refreshed_smallval_greedy_seld': float(refreshed_smallval_greedy['rl_seld']),
    }, indent=2))


if __name__ == '__main__':
    main()
