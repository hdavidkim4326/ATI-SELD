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

from eval_task640 import build_gaps, compare_refs, pick_device
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    action_meta_from_dataset,
    apply_absolute_action,
    build_context_vector,
    export_rollouts,
    previous_yaw_index,
    summarize_rollouts,
    wrap_angle_rad,
)
from task642_pipeline import base_feature_vector, standardize, subset_lists
from task650_pipeline import (
    evaluate_rollout_bundle,
    latest_full_checkpoint,
    latest_full_smallval_summary,
    load_task640_model,
    next_state_from_action,
    ref_subset_tag,
    select_base_action,
    simulator_file_payload,
)

EPS = 1e-8
DEFAULT_HORIZONS = (1, 3, 5)


def latest_matching_path(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


def default_paths(run_mode, teacher_task_id):
    run_mode = str(run_mode or 'smoke')
    teacher_task_id = str(teacher_task_id)
    latest_ckpt = latest_full_checkpoint(teacher_task_id)
    latest_smallval = latest_full_smallval_summary(teacher_task_id)
    if run_mode == 'smallval':
        return {
            'dataset_path': os.path.join(os.getcwd(), 'policy_datasets', f'task640_teacher{teacher_task_id}_allprevyaw.pt'),
            'subset_manifest': 'policy_datasets/subsets/task63_smallval8_subset.json',
            'learning_subset_manifest': 'policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json',
            'base_checkpoint': latest_ckpt or f'policy_models/task640v2_both_both_smallval_t{teacher_task_id}/best.pt',
            'simulator_path': f'results_l2/task650_simulator/task650_smallval_t{teacher_task_id}/simulator.pt',
            'task634_ref': 'policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json',
            'task635_ref': 'policy_eval/task635_smoke635_smallval8/summary_with_induced.json',
            'task636_ref': 'policy_eval/task636_smallval636v2/summary.json',
            'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
            'task640v3_ref': 'policy_eval/task640v3_task640v3_smallval_t612/summary.json',
            'task640v2_ref': latest_smallval or f'policy_eval/task640v2_both_both_smallval_t{teacher_task_id}_reval/summary.json',
        }
    return {
        'dataset_path': os.path.join(os.getcwd(), 'policy_datasets', f'task640_teacher{teacher_task_id}_allprevyaw.pt'),
        'subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'learning_subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'base_checkpoint': latest_ckpt or f'policy_models/task640v2_both_both_smoke_t{teacher_task_id}/best.pt',
        'simulator_path': f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}/simulator.pt',
        'task634_ref': 'policy_eval/task634_smoke634_smoke/summary.json',
        'task635_ref': 'policy_eval/task635_smoke635/summary.json',
        'task636_ref': 'policy_eval/task636_smoke636/summary.json',
        'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
        'task640v3_ref': 'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
    }


def parse_horizons(value):
    if not value:
        return list(DEFAULT_HORIZONS)
    result = []
    for token in str(value).split(','):
        token = token.strip()
        if not token:
            continue
        result.append(int(token))
    dedup = []
    for item in result:
        if item not in dedup:
            dedup.append(item)
    return dedup or list(DEFAULT_HORIZONS)


def load_subset_info(manifest_path):
    with open(manifest_path, 'r', encoding='utf-8') as fid:
        payload = json.load(fid)
    all_ids = list(payload.get('all_file_ids') or payload.get('file_ids') or payload.get('files') or [])
    return {
        'tag': payload.get('tag', os.path.splitext(os.path.basename(manifest_path))[0]),
        'train_file_ids': list(payload.get('train_file_ids', [])),
        'val_file_ids': list(payload.get('val_file_ids', all_ids)),
        'all_file_ids': list(all_ids or (list(payload.get('train_file_ids', [])) + list(payload.get('val_file_ids', [])))),
    }


def filtered_sim_payload(sim_payload, subset_manifest):
    if not subset_manifest:
        return sim_payload
    subset_info = load_subset_info(subset_manifest)
    keep_ids = [file_id for file_id in subset_info['all_file_ids'] if file_id in sim_payload['files']]
    return {
        **sim_payload,
        'subset_manifest': subset_manifest,
        'subset_tag': subset_info['tag'],
        'train_file_ids': [file_id for file_id in subset_info['train_file_ids'] if file_id in keep_ids],
        'val_file_ids': [file_id for file_id in subset_info['val_file_ids'] if file_id in keep_ids],
        'files': {file_id: sim_payload['files'][file_id] for file_id in keep_ids},
    }


def build_simulator_from_dataset(dataset_path, subset_manifest, base_checkpoint, device, teacher_task_id):
    checkpoint, model = load_task640_model(base_checkpoint, device)
    dataset_payload = torch.load(dataset_path, map_location='cpu', weights_only=False)
    subset_info = subset_lists(dataset_payload, subset_manifest)
    target_file_ids = sorted(set(subset_info['train_file_ids'] + subset_info['val_file_ids']))
    files = {}
    for file_id in target_file_ids:
        files[file_id] = simulator_file_payload(file_id, dataset_payload['files'][file_id], dataset_payload['meta'], model, device)
    return {
        'meta': dataset_payload['meta'],
        'teacher_task_id': str(teacher_task_id),
        'dataset_path': dataset_path,
        'subset_manifest': subset_manifest,
        'subset_tag': subset_info['tag'],
        'base_checkpoint': base_checkpoint,
        'base_switch_cost': 0.0,
        'checkpoint_meta': {
            'variant': checkpoint.get('variant'),
            'objective': checkpoint.get('objective'),
            'job_id': checkpoint.get('job_id'),
            'state_variant': checkpoint.get('state_variant'),
            'hidden_dim': checkpoint.get('hidden_dim'),
        },
        'train_file_ids': subset_info['train_file_ids'],
        'val_file_ids': subset_info['val_file_ids'],
        'files': files,
    }


def ensure_simulator(args):
    if args.simulator_path and os.path.isfile(args.simulator_path):
        sim_payload = torch.load(args.simulator_path, map_location='cpu', weights_only=False)
        return filtered_sim_payload(sim_payload, args.subset_manifest)
    if not args.dataset_path or not args.base_checkpoint or not args.subset_manifest:
        raise FileNotFoundError('simulator_path missing and dataset/base_checkpoint/subset_manifest were not provided')
    device = pick_device(args.device)
    sim_payload = build_simulator_from_dataset(
        dataset_path=args.dataset_path,
        subset_manifest=args.subset_manifest,
        base_checkpoint=args.base_checkpoint,
        device=device,
        teacher_task_id=args.teacher_task_id,
    )
    if args.generated_simulator_path:
        ensure_dir(os.path.dirname(args.generated_simulator_path))
        torch.save(sim_payload, args.generated_simulator_path)
    return sim_payload


def angular_error_deg(pred_yaw_rad, target_yaw_rad):
    return float(abs(wrap_angle_rad(float(pred_yaw_rad) - float(target_yaw_rad))) * 180.0 / np.pi)


def file_reward_and_transition_tables(file_payload, meta, switch_cost):
    action_meta = action_meta_from_dataset(meta)
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    reward_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    next_prev_idx = np.zeros((nb_prev, nb_actions), dtype=np.int16)
    next_prev_action = np.zeros((nb_actions,), dtype=np.int8)
    base_action_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int8)

    for prev_idx in range(nb_prev):
        prev_yaw_rad = float(prev_yaw_candidates_rad[prev_idx])
        for action_id in range(nb_actions):
            yaw_rad, _, _ = apply_absolute_action(action_id, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
            next_idx, next_action = next_state_from_action(action_id, prev_idx, action_meta, prev_yaw_candidates_rad)
            next_prev_idx[prev_idx, action_id] = int(next_idx)
            next_prev_action[action_id] = int(next_action)
            for seg_idx in range(nb_segments):
                reward_table[seg_idx, prev_idx, action_id] = -angular_error_deg(yaw_rad, file_payload['teacher_yaw_rad'][seg_idx])

    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            score = score_table[seg_idx, prev_idx]
            for prev_action_id in range(nb_actions):
                base_action_table[seg_idx, prev_idx, prev_action_id] = int(select_base_action(score, prev_action_id, switch_cost))

    init_prev_idx = previous_yaw_index(0.0, prev_yaw_candidates_rad)
    return reward_table, next_prev_idx, next_prev_action, base_action_table, int(init_prev_idx)


@dataclass
class FileCacheResult:
    reward_table: np.ndarray
    next_prev_idx: np.ndarray
    next_prev_action: np.ndarray
    base_action_table: np.ndarray
    base_value_tables: dict
    exact_value_tables: dict
    advantage_tables: dict
    greedy_action_tables: dict
    exact_action_tables: dict
    initial_prev_idx: int
    aggregated_state_rows: list


def compute_file_cache(file_payload, meta, switch_cost, horizons, gamma):
    horizons = sorted(int(h) for h in horizons)
    hmax = max(horizons)
    cached_horizons = list(range(1, hmax + 1))
    reward_table, next_prev_idx, next_prev_action, base_action_table, initial_prev_idx = file_reward_and_transition_tables(file_payload, meta, switch_cost)
    nb_segments, nb_prev, nb_actions = reward_table.shape
    base_values = np.zeros((hmax + 1, nb_segments + 1, nb_prev, nb_actions), dtype=np.float32)
    exact_values = np.zeros((hmax + 1, nb_segments + 1, nb_prev, nb_actions), dtype=np.float32)
    exact_policy_all = np.zeros((hmax + 1, nb_segments, nb_prev, nb_actions), dtype=np.int8)
    advantage_tables = {int(h): np.zeros((nb_segments, nb_prev, nb_actions, nb_actions), dtype=np.float16) for h in cached_horizons}
    greedy_action_tables = {int(h): np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int8) for h in cached_horizons}
    exact_action_tables = {int(h): np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int8) for h in cached_horizons}

    for horizon in range(1, hmax + 1):
        for seg_idx in range(nb_segments - 1, -1, -1):
            for prev_idx in range(nb_prev):
                reward_vec = reward_table[seg_idx, prev_idx]
                next_idx_vec = next_prev_idx[prev_idx].astype(np.int64)
                next_action_vec = next_prev_action.astype(np.int64)
                base_follow = reward_vec + float(gamma) * base_values[horizon - 1, seg_idx + 1, next_idx_vec, next_action_vec]
                exact_follow = reward_vec + float(gamma) * exact_values[horizon - 1, seg_idx + 1, next_idx_vec, next_action_vec]
                best_action = int(np.argmax(exact_follow))
                best_value = float(exact_follow[best_action])
                exact_values[horizon, seg_idx, prev_idx, :] = best_value
                exact_policy_all[horizon, seg_idx, prev_idx, :] = best_action
                for prev_action_id in range(nb_actions):
                    base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                    base_values[horizon, seg_idx, prev_idx, prev_action_id] = float(base_follow[base_action])
                for prev_action_id in range(nb_actions):
                    adv = base_follow - float(base_values[horizon, seg_idx, prev_idx, prev_action_id])
                    advantage_tables[horizon][seg_idx, prev_idx, prev_action_id] = adv.astype(np.float16)
                    best_adv_action = int(np.argmax(adv))
                    if float(adv[best_adv_action]) > 0.0:
                        greedy_action_tables[horizon][seg_idx, prev_idx, prev_action_id] = best_adv_action
                    else:
                        greedy_action_tables[horizon][seg_idx, prev_idx, prev_action_id] = base_action_table[seg_idx, prev_idx, prev_action_id]
                exact_action_tables[horizon][seg_idx, prev_idx, :] = exact_policy_all[horizon, seg_idx, prev_idx, :]

    base_traj_rows = []
    prev_idx = int(initial_prev_idx)
    prev_action_id = 0
    for seg_idx in range(nb_segments):
        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
        row = {
            'segment_idx': int(seg_idx),
            'prev_idx': int(prev_idx),
            'prev_action_id': int(prev_action_id),
            'base_action_id': int(base_action),
        }
        for horizon in horizons:
            adv = np.asarray(advantage_tables[horizon][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            best_action = int(np.argmax(adv))
            row[f'h{horizon}_best_action'] = best_action
            row[f'h{horizon}_best_advantage'] = float(adv[best_action])
            for action_id in range(nb_actions):
                row[f'h{horizon}_adv_{action_id}'] = float(adv[action_id])
        base_traj_rows.append(row)
        prev_idx, prev_action_id = next_state_from_action(base_action, prev_idx, action_meta_from_dataset(meta), np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32))

    return FileCacheResult(
        reward_table=reward_table.astype(np.float16),
        next_prev_idx=next_prev_idx,
        next_prev_action=next_prev_action,
        base_action_table=base_action_table,
        base_value_tables={int(h): base_values[int(h)].astype(np.float16) for h in horizons},
        exact_value_tables={int(h): exact_values[int(h)].astype(np.float16) for h in horizons},
        advantage_tables=advantage_tables,
        greedy_action_tables=greedy_action_tables,
        exact_action_tables=exact_action_tables,
        initial_prev_idx=int(initial_prev_idx),
        aggregated_state_rows=base_traj_rows,
    )


def aggregate_advantage_stats(file_caches, sim_payload, horizons, split_name='all'):
    action_names = list(sim_payload['meta']['task640_action_names'])
    stats_rows = []
    best_rows = []
    target_ids = list(sim_payload['files'].keys()) if split_name == 'all' else list(sim_payload[f'{split_name}_file_ids'])
    for horizon in horizons:
        per_action_values = {action_id: [] for action_id in range(len(action_names))}
        per_action_positive = {action_id: 0 for action_id in range(len(action_names))}
        per_action_best = {action_id: 0 for action_id in range(len(action_names))}
        total_states = 0
        for file_id in target_ids:
            cache = file_caches[file_id]
            rows = cache['aggregated_state_rows'] if isinstance(cache, dict) else cache.aggregated_state_rows
            for row in rows:
                total_states += 1
                base_action = int(row['base_action_id'])
                best_action = int(row[f'h{horizon}_best_action'])
                best_adv = float(row[f'h{horizon}_best_advantage'])
                for action_id in range(len(action_names)):
                    adv = float(row[f'h{horizon}_adv_{action_id}'])
                    per_action_values[action_id].append(adv)
                    per_action_positive[action_id] += int(adv > 0.0)
                if best_adv > 0.0 and best_action != base_action:
                    per_action_best[best_action] += 1
        for action_id, action_name in enumerate(action_names):
            values = np.asarray(per_action_values[action_id], dtype=np.float32)
            stats_rows.append({
                'split': split_name,
                'horizon': int(horizon),
                'action_id': int(action_id),
                'action': action_name,
                'mean_advantage': float(np.mean(values)) if values.size else 0.0,
                'median_advantage': float(np.median(values)) if values.size else 0.0,
                'positive_ratio': float(per_action_positive[action_id]) / float(max(total_states, 1)),
                'num_states': int(total_states),
            })
            best_rows.append({
                'split': split_name,
                'horizon': int(horizon),
                'action_id': int(action_id),
                'action': action_name,
                'best_over_base_count': int(per_action_best[action_id]),
                'best_over_base_ratio': float(per_action_best[action_id]) / float(max(total_states, 1)),
            })
    return stats_rows, best_rows


def build_cache_summary_rows(file_caches, sim_payload, horizons):
    action_names = list(sim_payload['meta']['task640_action_names'])
    rows = []
    for file_id, cache in file_caches.items():
        for row in cache.aggregated_state_rows:
            base_action = int(row['base_action_id'])
            base_name = action_names[base_action]
            for horizon in horizons:
                best_action = int(row[f'h{horizon}_best_action'])
                best_adv = float(row[f'h{horizon}_best_advantage'])
                rows.append({
                    'file_id': file_id,
                    'segment_idx': int(row['segment_idx']),
                    'prev_idx': int(row['prev_idx']),
                    'prev_action_id': int(row['prev_action_id']),
                    'base_action_id': int(base_action),
                    'base_action': base_name,
                    'horizon': int(horizon),
                    'best_action_id': int(best_action),
                    'best_action': action_names[best_action],
                    'best_advantage': float(best_adv),
                    'best_over_base': int(best_adv > 0.0 and best_action != base_action),
                })
    return rows


def cmd_build_cache(args):
    sim_payload = ensure_simulator(args)
    horizons = parse_horizons(args.horizons)
    ensure_dir(os.path.dirname(args.output_path))
    file_caches = {}
    for file_id, file_payload in sim_payload['files'].items():
        file_caches[file_id] = compute_file_cache(
            file_payload=file_payload,
            meta=sim_payload['meta'],
            switch_cost=float(args.switch_cost),
            horizons=horizons,
            gamma=float(args.gamma),
        )

    cache_payload = {
        'task': 'task660',
        'purpose': 'Full-action external-yaw-aligned H-step advantage cache anchored to task640v2_both',
        'teacher_task_id': str(args.teacher_task_id),
        'subset_tag': sim_payload['subset_tag'],
        'subset_manifest': sim_payload.get('subset_manifest', args.subset_manifest),
        'base_checkpoint': sim_payload.get('base_checkpoint', args.base_checkpoint),
        'switch_cost': float(args.switch_cost),
        'gamma': float(args.gamma),
        'horizons': horizons,
        'action_space': list(sim_payload['meta']['task640_action_names']),
        'meta': sim_payload['meta'],
        'train_file_ids': list(sim_payload.get('train_file_ids', [])),
        'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        'files': {},
    }
    for file_id, cache in file_caches.items():
        cache_payload['files'][file_id] = {
            'reward_table': cache.reward_table,
            'next_prev_idx': cache.next_prev_idx,
            'next_prev_action': cache.next_prev_action,
            'base_action_table': cache.base_action_table,
            'base_value_tables': cache.base_value_tables,
            'exact_value_tables': cache.exact_value_tables,
            'advantage_tables': cache.advantage_tables,
            'greedy_action_tables': cache.greedy_action_tables,
            'exact_action_tables': cache.exact_action_tables,
            'initial_prev_idx': cache.initial_prev_idx,
            'aggregated_state_rows': cache.aggregated_state_rows,
        }
    torch.save(cache_payload, args.output_path)

    stats_rows, best_rows = aggregate_advantage_stats(file_caches, sim_payload, horizons, split_name='all')
    state_rows = build_cache_summary_rows(file_caches, sim_payload, horizons)
    summary = {
        'task': 'task660',
        'subset_tag': sim_payload['subset_tag'],
        'base_checkpoint': sim_payload.get('base_checkpoint', args.base_checkpoint),
        'simulator_source': args.simulator_path or args.generated_simulator_path or 'built_from_dataset',
        'switch_cost': float(args.switch_cost),
        'gamma': float(args.gamma),
        'horizons': horizons,
        'action_space': list(sim_payload['meta']['task640_action_names']),
        'simulator_semantics': {
            'state': ['file_id', 'segment_idx', 'prev_yaw', 'prev_action', 'task640v2_both state', 'base_action', 'base_score_vector'],
            'action_space': list(sim_payload['meta']['task640_action_names']),
            'transition': 'deterministic; chosen absolute yaw action updates previous yaw to chosen yaw, hold keeps previous yaw',
        },
        'return_definition': 'J_H(s_t,a->pi0) = discounted sum of negative angular error (deg) between chosen yaw and teacher/external yaw over H steps, with base policy pi0 after the first action',
        'num_files': int(len(sim_payload['files'])),
        'num_trajectory_states': int(sum(len(cache.aggregated_state_rows) for cache in file_caches.values())),
        'per_action_advantage_stats': stats_rows,
        'per_action_best_over_base': best_rows,
        'summary_rows_preview': state_rows[:20],
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task660 Return Cache\n\n')
        fid.write(f'- subset_tag: `{sim_payload["subset_tag"]}`\n')
        fid.write(f'- base_checkpoint: `{sim_payload.get("base_checkpoint", args.base_checkpoint)}`\n')
        fid.write(f'- switch_cost: `{float(args.switch_cost):.6f}`\n')
        fid.write(f'- gamma: `{float(args.gamma):.3f}`\n')
        fid.write(f'- horizons: `{", ".join(str(h) for h in horizons)}`\n')
        fid.write('- return: `discounted negative angular error vs teacher/external yaw after one candidate action then base policy`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=['split', 'horizon', 'action_id', 'action', 'mean_advantage', 'median_advantage', 'positive_ratio', 'num_states'])
        writer.writeheader()
        writer.writerows(stats_rows)
    if args.state_rows_csv:
        with open(args.state_rows_csv, 'w', encoding='utf-8', newline='') as fid:
            fieldnames = list(state_rows[0].keys()) if state_rows else ['file_id', 'segment_idx']
            writer = csv.DictWriter(fid, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(state_rows)
    print(json.dumps({
        'cache_path': args.output_path,
        'subset_tag': sim_payload['subset_tag'],
        'num_files': len(sim_payload['files']),
        'num_trajectory_states': int(sum(len(cache.aggregated_state_rows) for cache in file_caches.values())),
        'horizons': horizons,
    }, indent=2))


@dataclass
class PlannerRolloutBundle:
    result: RolloutResult
    proxy_return: float
    override_rate: float
    action_histogram: np.ndarray
    confusion_rows: list


class PolicyHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x):
        return self.net(x)


def improvement_feature_vector(context, score, base_action, prev_action_id):
    prev_onehot = np.zeros((int(score.shape[0]),), dtype=np.float32)
    prev_onehot[int(prev_action_id)] = 1.0
    return np.concatenate([
        base_feature_vector(context, score, base_action),
        prev_onehot,
    ], axis=0).astype(np.float32)


def rollout_with_policy(file_id, file_payload, cache_file, meta, variant_name, horizon, mode='base', policy_model=None, mean=None, std=None):
    action_meta = action_meta_from_dataset(meta)
    nb_segments = int(np.asarray(file_payload['score_table']).shape[0])
    nb_actions = int(np.asarray(file_payload['score_table']).shape[-1])
    prev_idx = int(cache_file['initial_prev_idx'])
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
    proxy_return = 0.0
    override_count = 0
    confusion_rows = []
    action_hist = np.zeros((nb_actions,), dtype=np.int64)

    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    reward_table = np.asarray(cache_file['reward_table'], dtype=np.float32)
    base_action_table = np.asarray(cache_file['base_action_table'], dtype=np.int64)
    greedy_action_tables = {int(k): np.asarray(v, dtype=np.int64) for k, v in cache_file['greedy_action_tables'].items()}
    exact_action_tables = {int(k): np.asarray(v, dtype=np.int64) for k, v in cache_file['exact_action_tables'].items()}

    for seg_idx in range(nb_segments):
        remaining = nb_segments - seg_idx
        usable_horizon = min(int(horizon), int(remaining))
        score = score_table[seg_idx, prev_idx]
        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
        if mode == 'base':
            chosen_action = base_action
        elif mode == 'greedy':
            chosen_action = int(greedy_action_tables[usable_horizon][seg_idx, prev_idx, prev_action_id])
        elif mode == 'exact':
            chosen_action = int(exact_action_tables[usable_horizon][seg_idx, prev_idx, prev_action_id])
        elif mode == 'imitation':
            feat = improvement_feature_vector(
                np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32),
                score,
                base_action,
                prev_action_id,
            )
            feat = ((feat - mean) / std).astype(np.float32)
            with torch.no_grad():
                logits = policy_model(torch.from_numpy(feat).unsqueeze(0).to(next(policy_model.parameters()).device))[0]
                chosen_action = int(torch.argmax(logits).item())
        else:
            raise ValueError(f'unsupported rollout mode: {mode}')

        yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(chosen_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
        target_action = int(file_payload['task640_teacher_top1_action'][seg_idx, prev_idx])
        target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
            target_action,
            float(file_payload['task640_prev_yaw_rad'][prev_idx]),
            action_meta,
            meta['bin_step_deg'],
            meta['nb_bins'],
        )
        proxy_reward = float(reward_table[seg_idx, prev_idx, chosen_action])
        proxy_return += proxy_reward
        action_hist[chosen_action] += 1
        override_count += int(chosen_action != base_action)

        prob = np.exp(score - float(np.max(score)))
        prob = prob / (float(np.sum(prob)) + EPS)
        entropy = float(-(prob * np.log2(prob + EPS)).sum())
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
            'chosen_action_id': int(chosen_action),
            'chosen_action': action_meta['names'][chosen_action],
            'target_action_id': int(target_action),
            'target_action': action_meta['names'][target_action],
            'yaw_rad': float(yaw_rad),
            'yaw_deg': float(yaw_deg),
            'yaw_bin': int(yaw_bin),
            'target_yaw_rad': float(target_yaw_ref),
            'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
            'target_yaw_bin': int(target_yaw_bin_ref),
            'proxy_reward': float(proxy_reward),
            'planner_variant': variant_name,
            'horizon': int(horizon),
            'top1_top2_margin': float(file_payload['task640_teacher_top1_margin'][seg_idx, prev_idx]),
            'top1_hold_margin': float(file_payload['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
            'hold_near_best': int(file_payload['task640_hold_near_best'][seg_idx, prev_idx]),
            'conditional_hold_activation': 0,
            'pred_entropy': float(entropy),
        }
        for action_name, action_score in zip(action_meta['names'], score.tolist()):
            row[f'score_{action_name}'] = float(action_score)
        rows.append(row)
        confusion_rows.append({
            'planner_variant': variant_name,
            'file_id': file_id,
            'segment_idx': int(file_payload['segment_idx'][seg_idx]),
            'base_action': action_meta['names'][base_action],
            'chosen_action': action_meta['names'][chosen_action],
            'override': int(chosen_action != base_action),
            'horizon': int(horizon),
        })

        pred_action_ids.append(int(chosen_action))
        target_action_ids.append(int(target_action))
        pred_yaw_rad.append(float(yaw_rad))
        target_yaw_rad.append(float(file_payload['teacher_yaw_rad'][seg_idx]))
        pred_yaw_bins.append(int(yaw_bin))
        target_yaw_bins.append(int(file_payload['teacher_yaw_bin'][seg_idx]))
        pred_entropy.append(float(entropy))
        pred_scores.append(np.asarray(score, dtype=np.float32))
        teacher_utility_raw.append(np.asarray(file_payload['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32))
        teacher_margin.append(float(file_payload['task640_teacher_top1_margin'][seg_idx, prev_idx]))
        teacher_hold_margin.append(float(file_payload['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]))
        teacher_hold_near_best.append(int(file_payload['task640_hold_near_best'][seg_idx, prev_idx]))
        teacher_hold_activation.append(0)
        teacher_top2_action_ids.append(int(file_payload['task640_teacher_top2_action'][seg_idx, prev_idx]))
        teacher_best_gain.append(float(file_payload['task640_best_gain'][seg_idx, prev_idx]))
        teacher_ambiguity.append(float(file_payload['ambiguity'][seg_idx]))
        teacher_prev_yaw_distance_bins.append(float(min(
            abs(int(file_payload['task640_prev_yaw_bin'][prev_idx]) - int(file_payload['teacher_yaw_bin'][seg_idx])),
            int(meta['nb_bins']) - abs(int(file_payload['task640_prev_yaw_bin'][prev_idx]) - int(file_payload['teacher_yaw_bin'][seg_idx])),
        )))

        prev_idx, prev_action_id = next_state_from_action(chosen_action, prev_idx, action_meta, np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32))
        prev_yaw_rad = float(yaw_rad)

    return PlannerRolloutBundle(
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
        proxy_return=float(proxy_return),
        override_rate=float(override_count) / float(max(nb_segments, 1)),
        action_histogram=action_hist.astype(np.float32) / float(max(np.sum(action_hist), 1)),
        confusion_rows=confusion_rows,
    )


def evaluate_variant(cache_payload, file_ids, variant_name, horizon, mode, output_root, teacher_task_id, evaluator_job_id, refs, policy_model=None, mean=None, std=None):
    meta = cache_payload['meta']
    results = []
    proxy_return = 0.0
    override_rates = []
    action_hist = []
    confusion_rows = []
    for file_id in file_ids:
        file_payload = cache_payload['files_raw'][file_id]
        cache_file = cache_payload['files'][file_id]
        bundle = rollout_with_policy(
            file_id=file_id,
            file_payload=file_payload,
            cache_file=cache_file,
            meta=meta,
            variant_name=variant_name,
            horizon=horizon,
            mode=mode,
            policy_model=policy_model,
            mean=mean,
            std=std,
        )
        results.append(bundle.result)
        proxy_return += bundle.proxy_return
        override_rates.append(bundle.override_rate)
        action_hist.append(bundle.action_histogram)
        confusion_rows.extend(bundle.confusion_rows)

    rollout_dir = os.path.join(output_root, 'rollouts')
    induced_output_dir = os.path.join(output_root, 'induced')
    induced = evaluate_rollout_bundle(
        results,
        rollout_dir,
        induced_output_dir,
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=cache_payload['subset_tag'],
        oracle_suffix_tag=f'task660_{variant_name}_{cache_payload["subset_tag"]}',
        force_rebuild=True,
    )
    imitation_metrics = summarize_rollouts(results, meta)
    file_level_rows = []
    for result in results:
        pred = np.asarray(result.pred_action_ids, dtype=np.int64)
        action_names = list(meta['task640_action_names'])
        counts = np.bincount(pred, minlength=len(action_names))
        dominant_action = action_names[int(np.argmax(counts))]
        file_level_rows.append({
            'file_id': result.file_id,
            'planner_variant': variant_name,
            'proxy_return': float(sum(row['proxy_reward'] for row in result.rows)),
            'hold_ratio': float(np.mean(pred == 0)) if pred.size else 0.0,
            'switch_rate': float(np.mean(pred[1:] != pred[:-1])) if pred.size > 1 else 0.0,
            'dominant_action': dominant_action,
            'num_segments': int(pred.size),
        })
    summary = {
        'variant': variant_name,
        'mode': mode,
        'horizon': int(horizon),
        'proxy_return': float(proxy_return),
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'full_action_histogram': np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * len(meta['task640_action_names']),
        'imitation_metrics': imitation_metrics,
        'induced_seld': induced,
        'comparison_gaps': build_gaps(induced, refs),
        'file_level_rows': file_level_rows,
        'confusion_rows': confusion_rows,
    }
    return summary, results


def write_variant_summary(output_dir, summary):
    ensure_dir(output_dir)
    with open(os.path.join(output_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(os.path.join(output_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write(f"# {summary['variant']}\n\n")
        fid.write(f"- induced_seld: `{summary['induced_seld']['SELD']:.6f}`\n")
        fid.write(f"- hold_ratio: `{summary['imitation_metrics']['hold_ratio']:.6f}`\n")
        fid.write(f"- switch_rate: `{summary['imitation_metrics']['switch_rate']:.6f}`\n")
        fid.write(f"- final_absolute_yaw_mae: `{summary['imitation_metrics']['final_absolute_yaw_sequence_mae']:.6f}`\n")
        fid.write(f"- proxy_return: `{summary['proxy_return']:.6f}`\n")
        fid.write(f"- gap_to_task640v2: `{summary['comparison_gaps'].get('gap_to_task640v2_SELD', float('nan')):+.6f}`\n")
        fid.write(f"- gap_to_lag_prev_teacher: `{summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', float('nan')):+.6f}`\n")


class PlannerDataset(torch.utils.data.Dataset):
    def __init__(self, cache_payload, split_name, planner_variant):
        self.features = []
        self.labels = []
        file_ids = list(cache_payload.get(f'{split_name}_file_ids', []))
        if not file_ids:
            file_ids = list(cache_payload['files'].keys())
        for file_id in file_ids:
            file_payload = cache_payload['files_raw'][file_id]
            cache_file = cache_payload['files'][file_id]
            table = np.asarray(cache_file['exact_action_tables'][planner_variant], dtype=np.int64) if isinstance(planner_variant, int) else np.asarray(cache_file['greedy_action_tables'][planner_variant], dtype=np.int64)
            nb_segments, nb_prev, nb_prev_action = table.shape
            for seg_idx in range(nb_segments):
                for prev_idx in range(nb_prev):
                    for prev_action_id in range(nb_prev_action):
                        score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
                        base_action = int(cache_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
                        feat = improvement_feature_vector(
                            np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32),
                            score,
                            base_action,
                            prev_action_id,
                        )
                        self.features.append(feat)
                        self.labels.append(int(table[seg_idx, prev_idx, prev_action_id]))
        self.features = np.asarray(self.features, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.int64)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        return {
            'feature': torch.from_numpy(self.features[index]),
            'label': torch.tensor(self.labels[index], dtype=torch.long),
        }


def train_policy_head(cache_payload, planner_variant, device, hidden_dim=64, batch_size=256, max_epochs=10, lr=1e-3, weight_decay=1e-4):
    train_ds = PlannerDataset(cache_payload, 'train', planner_variant)
    val_ds = PlannerDataset(cache_payload, 'val', planner_variant)
    train_x, val_x, mean, std = standardize(train_ds.features, val_ds.features)
    train_ds.features = train_x
    val_ds.features = val_x
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('planner imitation dataset is empty')
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
    model = PolicyHead(int(train_ds.features.shape[1]), int(hidden_dim), int(cache_payload['meta']['nb_actions'])).to(device)
    criterion = nn.CrossEntropyLoss()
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
        losses = []
        probs = []
        labels = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch['feature'].to(device)
                y = batch['label'].to(device)
                logits = model(x)
                losses.append(float(criterion(logits, y).item()))
                probs.append(torch.argmax(logits, dim=-1).cpu().numpy())
                labels.append(y.cpu().numpy())
        pred = np.concatenate(probs) if probs else np.zeros((0,), dtype=np.int64)
        label = np.concatenate(labels) if labels else np.zeros((0,), dtype=np.int64)
        summary = {
            'epoch': int(epoch),
            'val_loss': float(np.mean(losses)) if losses else 0.0,
            'val_accuracy': float(np.mean(pred == label)) if label.size else 0.0,
        }
        if best is None or summary['val_loss'] < best['val_loss']:
            best = summary
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, mean, std, best


def cmd_plan(args):
    cache_payload = torch.load(args.cache_path, map_location='cpu', weights_only=False)
    sim_source_path = args.simulator_path or cache_payload.get('simulator_path')
    if not sim_source_path:
        defaults = default_paths(args.run_mode, args.teacher_task_id)
        sim_source_path = defaults['simulator_path']
    sim_payload = ensure_simulator(argparse.Namespace(
        simulator_path=sim_source_path,
        subset_manifest=args.subset_manifest,
        dataset_path=args.dataset_path,
        base_checkpoint=args.base_checkpoint,
        generated_simulator_path='',
        device=args.device,
        teacher_task_id=args.teacher_task_id,
    ))
    cache_payload['files_raw'] = sim_payload['files']
    cache_payload['train_file_ids'] = sim_payload.get('train_file_ids', [])
    cache_payload['val_file_ids'] = sim_payload.get('val_file_ids', [])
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
    file_ids = list(sim_payload['files'].keys())
    ensure_dir(args.output_root)
    horizons = list(cache_payload['horizons'])
    variants = [
        ('base_policy', 'base', 1),
        ('greedy_h1', 'greedy', 1),
    ]
    if 3 in horizons:
        variants.extend([('greedy_h3', 'greedy', 3), ('exact_h3', 'exact', 3)])
    if 5 in horizons:
        variants.extend([('greedy_h5', 'greedy', 5), ('exact_h5', 'exact', 5)])

    results = []
    all_confusion = []
    all_file_rows = []
    action_names = list(cache_payload['meta']['task640_action_names'])
    base_file_rows = {}
    for variant_name, mode, horizon in variants:
        output_dir = os.path.join(args.output_root, variant_name)
        summary, _ = evaluate_variant(
            cache_payload=cache_payload,
            file_ids=file_ids,
            variant_name=variant_name,
            horizon=horizon,
            mode=mode,
            output_root=output_dir,
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            refs=refs,
        )
        results.append(summary)
        all_confusion.extend(summary['confusion_rows'])
        if variant_name == 'base_policy':
            base_file_rows = {row['file_id']: row for row in summary['file_level_rows']}
        write_variant_summary(os.path.join(args.policy_eval_root, variant_name), summary)
        for row in summary['file_level_rows']:
            base_row = base_file_rows.get(row['file_id'], {})
            all_file_rows.append({
                **row,
                'base_proxy_return': base_row.get('proxy_return'),
                'proxy_delta_vs_base': None if not base_row else float(row['proxy_return']) - float(base_row['proxy_return']),
                'base_hold_ratio': base_row.get('hold_ratio'),
                'hold_ratio_delta_vs_base': None if not base_row else float(row['hold_ratio']) - float(base_row['hold_ratio']),
                'base_switch_rate': base_row.get('switch_rate'),
                'switch_rate_delta_vs_base': None if not base_row else float(row['switch_rate']) - float(base_row['switch_rate']),
            })

    base_summary = next(item for item in results if item['variant'] == 'base_policy')
    current_benchmark = refs.get('task640v2')
    lag_prev_teacher = refs.get('lag_prev_teacher')
    comparison_rows = []
    for summary in results:
        comparison_rows.append({
            'subset_tag': subset_tag,
            'variant': summary['variant'],
            'mode': summary['mode'],
            'horizon': int(summary['horizon']),
            'induced_seld': float(summary['induced_seld']['SELD']),
            'proxy_return': float(summary['proxy_return']),
            'hold_ratio': float(summary['imitation_metrics']['hold_ratio']),
            'switch_rate': float(summary['imitation_metrics']['switch_rate']),
            'final_absolute_yaw_mae': float(summary['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'override_rate': float(summary['override_rate']),
            'gap_to_task640v2': summary['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
            'delta_vs_base_seld': float(summary['induced_seld']['SELD']) - float(base_summary['induced_seld']['SELD']),
        })
    planner_candidates = [row for row in comparison_rows if row['variant'] != 'base_policy']
    best_planner = min(planner_candidates, key=lambda row: row['induced_seld']) if planner_candidates else None
    headroom_exists = bool(best_planner and current_benchmark is not None and float(best_planner['induced_seld']) < float(current_benchmark))
    summary = {
        'task': 'task660',
        'subset_tag': subset_tag,
        'base_checkpoint': cache_payload.get('base_checkpoint'),
        'action_space': action_names,
        'simulator_semantics': {
            'transition': 'deterministic absolute-yaw transition; hold keeps previous yaw, non-hold actions set previous yaw to chosen yaw',
            'base_policy': 'task640v2_both with switch-cost-aware action selection',
        },
        'return_definition': cache_payload.get('return_definition') or 'discounted negative angular error vs teacher/external yaw over H steps',
        'horizons': horizons,
        'gamma': float(cache_payload['gamma']),
        'switch_cost': float(cache_payload['switch_cost']),
        'variants': results,
        'best_planner': best_planner,
        'headroom_exists': headroom_exists,
        'current_benchmark_task640v2': current_benchmark,
        'lag_prev_teacher': lag_prev_teacher,
        'comparison_rows': comparison_rows,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task660 Planner Summary\n\n')
        fid.write(f'- subset_tag: `{subset_tag}`\n')
        fid.write(f'- best_planner: `{best_planner["variant"] if best_planner else ""}`\n')
        fid.write(f'- best_planner_seld: `{best_planner["induced_seld"]:.6f}`\n' if best_planner else '- best_planner_seld: `nan`\n')
        fid.write(f'- current_task640v2_benchmark: `{float(current_benchmark) if current_benchmark is not None else float("nan"):.6f}`\n')
        fid.write(f'- headroom_exists: `{headroom_exists}`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(comparison_rows[0].keys()) if comparison_rows else ['subset_tag', 'variant'])
        writer.writeheader()
        writer.writerows(comparison_rows)
    with open(args.per_action_advantage_stats_csv, 'w', encoding='utf-8', newline='') as fid:
        rows = cache_payload.get('per_action_advantage_stats')
        if rows is None:
            stats_rows, _ = aggregate_advantage_stats({file_id: cache_payload['files'][file_id] for file_id in file_ids}, sim_payload, horizons, split_name='all')
            rows = stats_rows
        writer = csv.DictWriter(fid, fieldnames=list(rows[0].keys()) if rows else ['split', 'horizon', 'action'])
        writer.writeheader()
        writer.writerows(rows)
    with open(args.per_action_best_csv, 'w', encoding='utf-8', newline='') as fid:
        _, best_rows = aggregate_advantage_stats({file_id: cache_payload['files'][file_id] for file_id in file_ids}, sim_payload, horizons, split_name='all')
        writer = csv.DictWriter(fid, fieldnames=list(best_rows[0].keys()) if best_rows else ['split', 'horizon', 'action'])
        writer.writeheader()
        writer.writerows(best_rows)
    with open(args.planner_vs_base_confusion_csv, 'w', encoding='utf-8', newline='') as fid:
        if all_confusion:
            writer = csv.DictWriter(fid, fieldnames=list(all_confusion[0].keys()))
            writer.writeheader()
            writer.writerows(all_confusion)
        else:
            writer = csv.writer(fid)
            writer.writerow(['planner_variant', 'file_id', 'segment_idx', 'base_action', 'chosen_action', 'override', 'horizon'])
    with open(args.file_level_leaderboard_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(all_file_rows[0].keys()) if all_file_rows else ['file_id', 'planner_variant'])
        writer.writeheader()
        writer.writerows(all_file_rows)
    torch.save({
        'cache_path': args.cache_path,
        'cache_payload': cache_payload,
        'summary': summary,
    }, args.plan_payload_path)
    print(json.dumps({
        'summary_json': args.summary_json,
        'best_planner': best_planner,
        'headroom_exists': headroom_exists,
    }, indent=2))


def cmd_train(args):
    payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    summary = payload['summary']
    if not summary.get('headroom_exists'):
        result = {
            'status': 'skipped',
            'reason': 'no headroom',
            'best_planner': summary.get('best_planner'),
        }
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, 'w', encoding='utf-8') as fid:
            json.dump(result, fid, indent=2)
        with open(args.summary_md, 'w', encoding='utf-8') as fid:
            fid.write('# Task660 Train Skipped\n\n- reason: `no headroom`\n')
        print(json.dumps(result, indent=2))
        return

    cache_payload = payload['cache_payload']
    planner_variant = int(args.horizon)
    device = pick_device(args.device)
    model, mean, std, train_summary = train_policy_head(
        cache_payload=cache_payload,
        planner_variant=planner_variant,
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
        'horizon': int(args.horizon),
        'plan_payload_path': args.plan_payload_path,
        'train_summary': train_summary,
    }, args.checkpoint_path)
    result = {
        'status': 'trained',
        'checkpoint_path': args.checkpoint_path,
        'train_summary': train_summary,
        'horizon': int(args.horizon),
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(result, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task660 Train\n\n')
        fid.write(f'- checkpoint_path: `{args.checkpoint_path}`\n')
        fid.write(f'- val_loss: `{train_summary["val_loss"]:.6f}`\n')
        fid.write(f'- val_accuracy: `{train_summary["val_accuracy"]:.6f}`\n')
    print(json.dumps(result, indent=2))


def cmd_eval_imitation(args):
    plan_payload = torch.load(args.plan_payload_path, map_location='cpu', weights_only=False)
    cache_payload = plan_payload['cache_payload']
    summary = plan_payload['summary']
    refs = compare_refs(
        ref_subset_tag(cache_payload['subset_tag']),
        task634_ref=args.task634_ref_summary,
        task635_ref=args.task635_ref_summary,
        task636_ref=args.task636_ref_summary,
        task639v3_ref=args.task639v3_ref_summary,
        task640v3_ref=args.task640v3_ref_summary,
        task640v2_ref=args.task640v2_ref_summary,
    )
    ckpt = torch.load(args.checkpoint_path, map_location='cpu')
    device = pick_device(args.device)
    model = PolicyHead(int(ckpt['input_dim']), int(ckpt['hidden_dim']), int(cache_payload['meta']['nb_actions'])).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    mean = np.asarray(ckpt['mean'], dtype=np.float32)
    std = np.asarray(ckpt['std'], dtype=np.float32)
    cache_payload['files_raw'] = payload_files = cache_payload.get('files_raw') or ensure_simulator(argparse.Namespace(
        simulator_path=args.simulator_path,
        subset_manifest=args.subset_manifest,
        dataset_path=args.dataset_path,
        base_checkpoint=args.base_checkpoint,
        generated_simulator_path='',
        device=args.device,
        teacher_task_id=args.teacher_task_id,
    ))['files']
    if isinstance(payload_files, dict):
        cache_payload['files_raw'] = payload_files
    file_ids = list(cache_payload.get('val_file_ids') or cache_payload['files'].keys())
    summary_eval, _ = evaluate_variant(
        cache_payload=cache_payload,
        file_ids=file_ids,
        variant_name=f'imitation_h{ckpt["horizon"]}',
        horizon=int(ckpt['horizon']),
        mode='imitation',
        output_root=args.output_root,
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        refs=refs,
        policy_model=model,
        mean=mean,
        std=std,
    )
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary_eval, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task660 Imitation Eval\n\n')
        fid.write(f'- induced_seld: `{summary_eval["induced_seld"]["SELD"]:.6f}`\n')
        fid.write(f'- hold_ratio: `{summary_eval["imitation_metrics"]["hold_ratio"]:.6f}`\n')
    print(json.dumps(summary_eval, indent=2))


def cmd_package(args):
    smoke_json = args.smoke_summary_json
    smallval_json = args.smallval_summary_json
    smoke = json.load(open(smoke_json, 'r', encoding='utf-8')) if smoke_json and os.path.isfile(smoke_json) else None
    smallval = json.load(open(smallval_json, 'r', encoding='utf-8')) if smallval_json and os.path.isfile(smallval_json) else None
    defaults_smoke = default_paths('smoke', args.teacher_task_id)
    defaults_smallval = default_paths('smallval', args.teacher_task_id)
    refs_smoke = compare_refs(
        'smoke',
        task634_ref=defaults_smoke['task634_ref'],
        task635_ref=defaults_smoke['task635_ref'],
        task636_ref=defaults_smoke['task636_ref'],
        task639v3_ref=defaults_smoke['task639v3_ref'],
        task640v3_ref=defaults_smoke['task640v3_ref'],
        task640v2_ref=defaults_smoke['task640v2_ref'],
    )
    refs_smallval = compare_refs(
        'smallval8',
        task634_ref=defaults_smallval['task634_ref'],
        task635_ref=defaults_smallval['task635_ref'],
        task636_ref=defaults_smallval['task636_ref'],
        task639v3_ref=defaults_smallval['task639v3_ref'],
        task640v3_ref=defaults_smallval['task640v3_ref'],
        task640v2_ref=defaults_smallval['task640v2_ref'],
    )
    comparison_rows = []
    headroom_rows = []
    for subset_name, payload, refs in [('smoke', smoke, refs_smoke), ('smallval', smallval, refs_smallval)]:
        if payload is None:
            continue
        for row in payload.get('comparison_rows', []):
            comparison_rows.append({'subset': subset_name, **row})
        best = payload.get('best_planner')
        headroom_rows.append({
            'subset': subset_name,
            'best_planner_variant': best.get('variant') if best else '',
            'best_planner_seld': best.get('induced_seld') if best else None,
            'task640v2_benchmark': refs.get('task640v2'),
            'lag_prev_teacher': refs.get('lag_prev_teacher'),
            'headroom_exists': bool(payload.get('headroom_exists')),
        })
    package = {
        'task': 'task660',
        'purpose': 'Planner-first full-action base-anchored headroom check beyond hold-only correction',
        'smoke_summary': smoke,
        'smallval_summary': smallval,
        'comparison_rows': comparison_rows,
        'headroom_rows': headroom_rows,
        'overall_headroom': bool(smallval and smallval.get('headroom_exists')) if smallval is not None else bool(smoke and smoke.get('headroom_exists')),
        'recommended_next_step': (
            'offline policy improvement may be worth trying' if smallval and smallval.get('headroom_exists') else 'stop at planner stage; no reliable full-action headroom was shown'
        ),
    }
    ensure_dir(args.output_root)
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(package, fid, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('# Task660 Package\n\n')
        fid.write(f'- smoke_headroom: `{bool(smoke and smoke.get("headroom_exists"))}`\n')
        fid.write(f'- smallval_headroom: `{bool(smallval and smallval.get("headroom_exists"))}`\n')
        fid.write(f'- recommendation: `{package["recommended_next_step"]}`\n')
    with open(os.path.join(args.output_root, 'comparison.csv'), 'w', encoding='utf-8', newline='') as fid:
        if comparison_rows:
            writer = csv.DictWriter(fid, fieldnames=list(comparison_rows[0].keys()))
            writer.writeheader()
            writer.writerows(comparison_rows)
        else:
            writer = csv.writer(fid)
            writer.writerow(['subset', 'variant'])
    with open(os.path.join(args.output_root, 'smoke_smallval_headroom.csv'), 'w', encoding='utf-8', newline='') as fid:
        if headroom_rows:
            writer = csv.DictWriter(fid, fieldnames=list(headroom_rows[0].keys()))
            writer.writeheader()
            writer.writerows(headroom_rows)
        else:
            writer = csv.writer(fid)
            writer.writerow(['subset', 'best_planner_variant', 'headroom_exists'])
    print(json.dumps(package, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task660 full-action planner-first pipeline')
    sub = parser.add_subparsers(dest='command', required=True)

    build_cache = sub.add_parser('build-cache')
    build_cache.add_argument('--teacher-task-id', default='612')
    build_cache.add_argument('--simulator-path', default='')
    build_cache.add_argument('--generated-simulator-path', default='')
    build_cache.add_argument('--dataset-path', default='')
    build_cache.add_argument('--base-checkpoint', default='')
    build_cache.add_argument('--subset-manifest', required=True)
    build_cache.add_argument('--switch-cost', type=float, default=0.005)
    build_cache.add_argument('--gamma', type=float, default=0.9)
    build_cache.add_argument('--horizons', default='1,3,5')
    build_cache.add_argument('--device', default='auto')
    build_cache.add_argument('--output-path', required=True)
    build_cache.add_argument('--summary-json', required=True)
    build_cache.add_argument('--summary-md', required=True)
    build_cache.add_argument('--summary-csv', required=True)
    build_cache.add_argument('--state-rows-csv', default='')
    build_cache.set_defaults(func=cmd_build_cache)

    plan = sub.add_parser('plan')
    plan.add_argument('--teacher-task-id', default='612')
    plan.add_argument('--run-mode', default='smoke')
    plan.add_argument('--cache-path', required=True)
    plan.add_argument('--simulator-path', default='')
    plan.add_argument('--dataset-path', default='')
    plan.add_argument('--base-checkpoint', default='')
    plan.add_argument('--subset-manifest', required=True)
    plan.add_argument('--device', default='auto')
    plan.add_argument('--evaluator-job-id', default='oracle612')
    plan.add_argument('--output-root', required=True)
    plan.add_argument('--policy-eval-root', required=True)
    plan.add_argument('--summary-json', required=True)
    plan.add_argument('--summary-md', required=True)
    plan.add_argument('--summary-csv', required=True)
    plan.add_argument('--plan-payload-path', required=True)
    plan.add_argument('--per-action-advantage-stats-csv', required=True)
    plan.add_argument('--per-action-best-csv', required=True)
    plan.add_argument('--file-level-leaderboard-csv', required=True)
    plan.add_argument('--planner-vs-base-confusion-csv', required=True)
    plan.add_argument('--task634-ref-summary', default='')
    plan.add_argument('--task635-ref-summary', default='')
    plan.add_argument('--task636-ref-summary', default='')
    plan.add_argument('--task639v3-ref-summary', default='')
    plan.add_argument('--task640v3-ref-summary', default='')
    plan.add_argument('--task640v2-ref-summary', default='')
    plan.set_defaults(func=cmd_plan)

    train = sub.add_parser('train')
    train.add_argument('--plan-payload-path', required=True)
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--device', default='auto')
    train.add_argument('--hidden-dim', type=int, default=64)
    train.add_argument('--batch-size', type=int, default=256)
    train.add_argument('--max-epochs', type=int, default=10)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--horizon', type=int, default=3)
    train.add_argument('--checkpoint-path', required=True)
    train.add_argument('--summary-json', required=True)
    train.add_argument('--summary-md', required=True)
    train.set_defaults(func=cmd_train)

    eval_imitation = sub.add_parser('eval-imitation')
    eval_imitation.add_argument('--teacher-task-id', default='612')
    eval_imitation.add_argument('--checkpoint-path', required=True)
    eval_imitation.add_argument('--plan-payload-path', required=True)
    eval_imitation.add_argument('--simulator-path', default='')
    eval_imitation.add_argument('--dataset-path', default='')
    eval_imitation.add_argument('--base-checkpoint', default='')
    eval_imitation.add_argument('--subset-manifest', required=True)
    eval_imitation.add_argument('--device', default='auto')
    eval_imitation.add_argument('--evaluator-job-id', default='oracle612')
    eval_imitation.add_argument('--output-root', required=True)
    eval_imitation.add_argument('--summary-json', required=True)
    eval_imitation.add_argument('--summary-md', required=True)
    eval_imitation.add_argument('--task634-ref-summary', default='')
    eval_imitation.add_argument('--task635-ref-summary', default='')
    eval_imitation.add_argument('--task636-ref-summary', default='')
    eval_imitation.add_argument('--task639v3-ref-summary', default='')
    eval_imitation.add_argument('--task640v3-ref-summary', default='')
    eval_imitation.add_argument('--task640v2-ref-summary', default='')
    eval_imitation.set_defaults(func=cmd_eval_imitation)

    package = sub.add_parser('package')
    package.add_argument('--teacher-task-id', default='612')
    package.add_argument('--output-root', required=True)
    package.add_argument('--smoke-summary-json', default='')
    package.add_argument('--smallval-summary-json', default='')
    package.set_defaults(func=cmd_package)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
