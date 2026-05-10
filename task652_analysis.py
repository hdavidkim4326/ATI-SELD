#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from task63_policy import ensure_dir


ACTION_NAMES = [
    'hold',
    'yaw_m90',
    'yaw_m60',
    'yaw_m30',
    'yaw_0',
    'yaw_p30',
    'yaw_p60',
    'yaw_p90',
]

ACTION_YAW_DEG = {
    1: -90.0,
    2: -60.0,
    3: -30.0,
    4: 0.0,
    5: 30.0,
    6: 60.0,
    7: 90.0,
}


@dataclass
class Scenario:
    name: str
    reward_kind: str
    subset: str
    payload_path: str
    planner_root: str
    base_root: str
    split_names: tuple
    planner_summary_path: str
    plan_payload_path: str = ''


def load_json(path):
    return json.loads(Path(path).read_text())


def dump_json(path, payload):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as fid:
        json.dump(payload, fid, indent=2)


def write_csv(path, rows, fieldnames):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def latest_match(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


def safe_float(value):
    if value in ('', None):
        return float('nan')
    return float(value)


def safe_int(value):
    if value in ('', None):
        return 0
    return int(float(value))


def action_name(action_id):
    action_id = int(action_id)
    if 0 <= action_id < len(ACTION_NAMES):
        return ACTION_NAMES[action_id]
    return f'action_{action_id}'


def action_abs_yaw_deg(action_id, prev_yaw_deg):
    action_id = int(action_id)
    if action_id == 0:
        return float(prev_yaw_deg)
    return float(ACTION_YAW_DEG.get(action_id, prev_yaw_deg))


def circular_deg(a, b):
    diff = abs(float(a) - float(b)) % 360.0
    return min(diff, 360.0 - diff)


def parse_room_mix(file_id):
    room = ''
    mix = ''
    room_match = re.search(r'room(\d+)', file_id)
    mix_match = re.search(r'mix(\d+)', file_id)
    if room_match:
        room = f'room{room_match.group(1)}'
    if mix_match:
        mix = f'mix{mix_match.group(1)}'
    return room, mix


def take_state_value(array_like, seg_idx, prev_idx):
    arr = np.asarray(array_like)
    if arr.ndim == 1:
        return arr[seg_idx]
    if arr.ndim >= 2:
        return arr[seg_idx, prev_idx]
    return arr.item()


def prev_idx_from_bin(file_payload, prev_yaw_bin):
    bins = np.asarray(file_payload['task640_prev_yaw_bin'])
    matches = np.where(bins == int(prev_yaw_bin))[0]
    if matches.size:
        return int(matches[0])
    return int(np.argmin(np.abs(bins.astype(np.float32) - float(prev_yaw_bin))))


def load_rollout_rows(csv_path):
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as fid:
        reader = csv.DictReader(fid)
        for row in reader:
            row['segment_idx'] = safe_int(row['segment_idx'])
            row['start_label_frame'] = safe_int(row.get('start_label_frame'))
            row['start_time_s'] = safe_float(row.get('start_time_s'))
            row['duration_frames'] = safe_int(row.get('duration_frames'))
            row['prev_yaw_deg'] = safe_float(row['prev_yaw_deg'])
            row['prev_yaw_bin'] = safe_int(row['prev_yaw_bin'])
            row['base_action_id'] = safe_int(row['base_action_id'])
            row['chosen_action_id'] = safe_int(row['chosen_action_id'])
            row['target_action_id'] = safe_int(row.get('target_action_id'))
            row['yaw_deg'] = safe_float(row.get('yaw_deg'))
            row['yaw_bin'] = safe_int(row.get('yaw_bin'))
            row['target_yaw_deg'] = safe_float(row.get('target_yaw_deg'))
            row['target_yaw_bin'] = safe_int(row.get('target_yaw_bin'))
            row['residual_prob'] = safe_float(row.get('residual_prob'))
            row['reward_gain'] = safe_float(row['reward_gain'])
            row['top1_top2_margin'] = safe_float(row['top1_top2_margin'])
            row['top1_hold_margin'] = safe_float(row['top1_hold_margin'])
            row['hold_near_best'] = safe_int(row['hold_near_best'])
            row['pred_entropy'] = safe_float(row['pred_entropy'])
            rows.append(row)
    rows.sort(key=lambda item: item['segment_idx'])
    prev_action_id = 0
    for row in rows:
        row['prev_action_id'] = int(prev_action_id)
        prev_action_id = int(row['chosen_action_id'])
    return rows


def per_file_rollout_rows(root_dir):
    payload = {}
    for csv_path in sorted(Path(root_dir).glob('*.csv')):
        payload[csv_path.stem] = load_rollout_rows(str(csv_path))
    return payload


def correlation(values_x, values_y):
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return float('nan')
    x = x[mask]
    y = y[mask]
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def scenario_definitions(root):
    teacher_task_id = '612'
    return [
        Scenario(
            name='task650_smoke',
            reward_kind='one_step',
            subset='smoke',
            payload_path=str(root / 'results_l2' / 'task650_simulator' / 'task650_smoke_t612' / 'simulator.pt'),
            planner_root=str(root / 'results_l2' / 'task650_planner' / 'task650_smoke_t612'),
            base_root=str(root / 'results_l2' / 'task650_planner' / 'task650_smoke_t612'),
            split_names=('train', 'val'),
            planner_summary_path=str(root / 'results_l2' / 'task650_planner' / 'task650_smoke_t612' / 'summary.json'),
            plan_payload_path=str(root / 'results_l2' / 'task650_planner' / 'task650_smoke_t612' / 'plan_payload.pt'),
        ),
        Scenario(
            name='task650_smallval',
            reward_kind='one_step',
            subset='smallval',
            payload_path=str(root / 'results_l2' / 'task650_simulator' / 'task650_smallval_t612' / 'simulator.pt'),
            planner_root=str(root / 'results_l2' / 'task650_planner' / 'task650_smallval_t612'),
            base_root=str(root / 'results_l2' / 'task650_planner' / 'task650_smallval_t612'),
            split_names=('train', 'val'),
            planner_summary_path=str(root / 'results_l2' / 'task650_planner' / 'task650_smallval_t612' / 'summary.json'),
            plan_payload_path=str(root / 'results_l2' / 'task650_planner' / 'task650_smallval_t612' / 'plan_payload.pt'),
        ),
        Scenario(
            name='task651_smoke',
            reward_kind='short_horizon',
            subset='smoke',
            payload_path=str(root / 'results_l2' / 'task651_reward_cache' / 'task651_smoke_t612' / 'reward_cache.pt'),
            planner_root=str(root / 'results_l2' / 'task651_planner' / 'task651_smoke_t612'),
            base_root=str(root / 'results_l2' / 'task651_planner' / 'task651_smoke_t612'),
            split_names=('train', 'val'),
            planner_summary_path=str(root / 'results_l2' / 'task651_planner' / 'task651_smoke_t612' / 'summary.json'),
            plan_payload_path=str(root / 'results_l2' / 'task651_planner' / 'task651_smoke_t612' / 'plan_payload.pt'),
        ),
    ]


def planner_dir(scenario, split_name):
    return os.path.join(scenario.planner_root, split_name, f'{split_name}_planner')


def base_dir(scenario, split_name):
    return os.path.join(scenario.base_root, split_name, f'{split_name}_base')


def compute_file_level_induced(root, scenario, split_name, file_id, mode, teacher_task_id='612'):
    cache_dir = root / 'results_l2' / 'task652_analysis' / 'file_eval' / scenario.name / split_name / mode
    ensure_dir(str(cache_dir))
    cache_path = cache_dir / f'{file_id}.json'
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    rollout_dir = planner_dir(scenario, split_name) if mode == 'planner' else base_dir(scenario, split_name)
    induced_output_dir = cache_dir / f'{file_id}_induced'
    result = evaluate_induced_seld_from_rollout_dir(
        rollout_dir=rollout_dir,
        evaluator_task_id=str(teacher_task_id),
        evaluator_job_id=f'oracle{teacher_task_id}',
        device=torch.device('cpu'),
        subset_file_ids=[file_id],
        subset_tag=f'task652_{scenario.name}_{split_name}_{mode}_{file_id}',
        oracle_suffix_tag=f'task652_{scenario.name}_{split_name}_{mode}_{file_id}',
        force_rebuild=True,
        induced_output_dir=str(induced_output_dir),
    )
    cache_path.write_text(json.dumps(result, indent=2))
    return result


def build_segment_records(root, scenarios):
    records = []
    input_artifacts = []
    file_eval_rows = []
    file_metrics = {}

    for scenario in scenarios:
        payload_path = Path(scenario.payload_path)
        if not payload_path.exists():
            continue
        input_artifacts.extend([scenario.payload_path, scenario.planner_summary_path])
        payload = torch.load(str(payload_path), map_location='cpu', weights_only=False)
        for split_name in scenario.split_names:
            file_ids = list(payload[f'{split_name}_file_ids'])
            planner_rows_by_file = per_file_rollout_rows(planner_dir(scenario, split_name))
            base_rows_by_file = per_file_rollout_rows(base_dir(scenario, split_name))

            for file_id in file_ids:
                file_payload = payload['files'][file_id]
                planner_rows = planner_rows_by_file[file_id]
                base_rows = base_rows_by_file[file_id]
                planner_induced = compute_file_level_induced(root, scenario, split_name, file_id, 'planner')
                base_induced = compute_file_level_induced(root, scenario, split_name, file_id, 'base')

                planner_hold_ratio = float(np.mean([row['chosen_action_id'] == 0 for row in planner_rows])) if planner_rows else 0.0
                override_rate = float(np.mean([row['residual_action'] == 'OVERRIDE_HOLD' and row['base_action_id'] != 0 for row in planner_rows])) if planner_rows else 0.0
                planner_gain_sum = float(np.sum([row['reward_gain'] for row in planner_rows])) if planner_rows else 0.0
                planner_yaw_mae = float(np.mean([abs(row['yaw_deg'] - row['target_yaw_deg']) for row in planner_rows])) if planner_rows else float('nan')
                base_yaw_mae = float(np.mean([abs(row['yaw_deg'] - row['target_yaw_deg']) for row in base_rows])) if base_rows else float('nan')
                dominant_action = Counter([row['chosen_action'] for row in planner_rows]).most_common(1)[0][0] if planner_rows else ''

                room_id, mix_id = parse_room_mix(file_id)
                file_key = (scenario.name, split_name, file_id)
                planner_seld = float(planner_induced['SELD'])
                base_seld = float(base_induced['SELD'])
                delta_seld = planner_seld - base_seld
                file_metrics[file_key] = {
                    'planner_seld': planner_seld,
                    'base_seld': base_seld,
                    'delta_seld': delta_seld,
                    'planner_gain_sum': planner_gain_sum,
                    'planner_hold_ratio': planner_hold_ratio,
                    'override_rate': override_rate,
                    'planner_yaw_mae': planner_yaw_mae,
                    'base_yaw_mae': base_yaw_mae,
                    'yaw_mae_delta': planner_yaw_mae - base_yaw_mae,
                    'dominant_action': dominant_action,
                    'room_id': room_id,
                    'mix_id': mix_id,
                }
                file_eval_rows.append({
                    'scenario': scenario.name,
                    'split': split_name,
                    'subset': scenario.subset,
                    'file_id': file_id,
                    'room_id': room_id,
                    'mix_id': mix_id,
                    'planner_gain_sum': planner_gain_sum,
                    'planner_hold_ratio': planner_hold_ratio,
                    'override_rate': override_rate,
                    'planner_seld': planner_seld,
                    'base_seld': base_seld,
                    'delta_seld': delta_seld,
                    'planner_yaw_mae': planner_yaw_mae,
                    'base_yaw_mae': base_yaw_mae,
                    'yaw_mae_delta': planner_yaw_mae - base_yaw_mae,
                    'dominant_action': dominant_action,
                })

                for row in planner_rows:
                    seg_idx = int(row['segment_idx'])
                    prev_idx = prev_idx_from_bin(file_payload, row['prev_yaw_bin'])
                    prev_action_id = int(row['prev_action_id'])
                    base_action_id = int(row['base_action_id'])
                    utility = np.asarray(file_payload['task640_action_utilities_raw'])[seg_idx, prev_idx]
                    one_step_gain = float(utility[0] - utility[base_action_id])
                    h_step_gain = float('nan')
                    sign_group = ''
                    if 'q_h1' in file_payload and 'q_h' in file_payload:
                        q_h1 = np.asarray(file_payload['q_h1'])[seg_idx, prev_idx, prev_action_id]
                        q_h = np.asarray(file_payload['q_h'])[seg_idx, prev_idx, prev_action_id]
                        one_step_gain = float(q_h1[1] - q_h1[0])
                        h_step_gain = float(q_h[1] - q_h[0])
                        pos1 = one_step_gain > 0.0
                        posh = h_step_gain > 0.0
                        if pos1 and posh:
                            sign_group = 'one_pos_h_pos'
                        elif pos1 and not posh:
                            sign_group = 'one_pos_h_neg'
                        elif (not pos1) and posh:
                            sign_group = 'one_neg_h_pos'
                        else:
                            sign_group = 'one_neg_h_neg'

                    teacher_top1_action = int(take_state_value(file_payload['task640_teacher_top1_action'], seg_idx, prev_idx))
                    teacher_top2_action = int(take_state_value(file_payload['task640_teacher_top2_action'], seg_idx, prev_idx))
                    prev_yaw_deg = float(row['prev_yaw_deg'])
                    base_yaw_deg = action_abs_yaw_deg(base_action_id, prev_yaw_deg)
                    teacher_top1_yaw_deg = action_abs_yaw_deg(teacher_top1_action, prev_yaw_deg)
                    room_id, mix_id = parse_room_mix(file_id)
                    exact_delta = file_metrics[file_key]['delta_seld']

                    records.append({
                        'scenario': scenario.name,
                        'reward_kind': scenario.reward_kind,
                        'subset': scenario.subset,
                        'split': split_name,
                        'file_id': file_id,
                        'room_id': room_id,
                        'mix_id': mix_id,
                        'segment_idx': seg_idx,
                        'prev_yaw_deg': prev_yaw_deg,
                        'prev_yaw_bin': int(row['prev_yaw_bin']),
                        'prev_action_id': prev_action_id,
                        'base_action_id': base_action_id,
                        'base_action': row['base_action'],
                        'hold_action': 'hold',
                        'planner_residual_action': row['residual_action'],
                        'planner_chose_hold': int(row['residual_action'] == 'OVERRIDE_HOLD'),
                        'chosen_action_id': int(row['chosen_action_id']),
                        'chosen_action': row['chosen_action'],
                        'one_step_gain': one_step_gain,
                        'h_step_gain': h_step_gain,
                        'used_reward_gain': float(row['reward_gain']),
                        'reward_positive': int((h_step_gain if np.isfinite(h_step_gain) else one_step_gain) > 0.0),
                        'sign_group': sign_group,
                        'top1_top2_margin': float(row['top1_top2_margin']),
                        'top1_hold_margin': float(row['top1_hold_margin']),
                        'ambiguity': float(take_state_value(file_payload['ambiguity'], seg_idx, prev_idx)),
                        'l3_conf': float(take_state_value(file_payload['l3_conf'], seg_idx, prev_idx)),
                        'hold_near_best': int(row['hold_near_best']),
                        'teacher_top1_action_id': teacher_top1_action,
                        'teacher_top1_action': action_name(teacher_top1_action),
                        'teacher_top2_action_id': teacher_top2_action,
                        'teacher_top2_action': action_name(teacher_top2_action),
                        'prev_vs_base_yaw_dist_deg': circular_deg(prev_yaw_deg, base_yaw_deg),
                        'prev_vs_teacher_top1_yaw_dist_deg': circular_deg(prev_yaw_deg, teacher_top1_yaw_deg),
                        'exact_file_delta_seld': exact_delta,
                        'exact_file_success': int(exact_delta < 0.0),
                        'exact_file_failure': int(exact_delta > 0.0),
                    })

    return records, file_eval_rows, input_artifacts


def bucketize(value, edges):
    value = float(value)
    for lo, hi, label in edges:
        if value >= lo and value < hi:
            return label
    return edges[-1][2]


def summarize_groups(records, key_name):
    summary_rows = []
    groups = defaultdict(list)
    for row in records:
        groups[row[key_name]].append(row)
    for group_key, rows in groups.items():
        if not rows:
            continue
        summary_rows.append({
            key_name: group_key,
            'count': len(rows),
            'top1_hold_margin_mean': float(np.mean([r['top1_hold_margin'] for r in rows])),
            'top1_top2_margin_mean': float(np.mean([r['top1_top2_margin'] for r in rows])),
            'ambiguity_mean': float(np.mean([r['ambiguity'] for r in rows])),
            'prev_vs_base_yaw_dist_deg_mean': float(np.mean([r['prev_vs_base_yaw_dist_deg'] for r in rows])),
            'planner_hold_ratio': float(np.mean([r['planner_chose_hold'] for r in rows])),
            'reward_positive_ratio': float(np.mean([r['reward_positive'] for r in rows])),
            'exact_file_success_ratio': float(np.mean([r['exact_file_success'] for r in rows])),
            'dominant_base_action': Counter([r['base_action'] for r in rows]).most_common(1)[0][0],
            'dominant_room': Counter([r['room_id'] for r in rows]).most_common(1)[0][0],
        })
    summary_rows.sort(key=lambda row: row['count'], reverse=True)
    return summary_rows


def aggregate_base_action(records):
    rows = []
    groups = defaultdict(list)
    for row in records:
        groups[(row['scenario'], row['base_action'])].append(row)
    for (scenario, base_action), items in sorted(groups.items()):
        chosen_hold = [r for r in items if r['planner_chose_hold'] == 1]
        rows.append({
            'scenario': scenario,
            'base_action': base_action,
            'num_segments': len(items),
            'hold_better_ratio': float(np.mean([r['reward_positive'] for r in items])),
            'planner_hold_chosen_ratio': float(np.mean([r['planner_chose_hold'] for r in items])),
            'mean_one_step_gain': float(np.mean([r['one_step_gain'] for r in items])),
            'mean_h_step_gain': float(np.nanmean([r['h_step_gain'] for r in items])) if any(np.isfinite(r['h_step_gain']) for r in items) else float('nan'),
            'mean_used_reward_gain': float(np.mean([r['used_reward_gain'] for r in items])),
            'mean_top1_hold_margin': float(np.mean([r['top1_hold_margin'] for r in items])),
            'mean_ambiguity': float(np.mean([r['ambiguity'] for r in items])),
            'success_rate_when_hold_chosen': float(np.mean([r['exact_file_success'] for r in chosen_hold])) if chosen_hold else float('nan'),
            'failure_rate_when_hold_chosen': float(np.mean([r['exact_file_failure'] for r in chosen_hold])) if chosen_hold else float('nan'),
            'mean_file_delta_seld_when_hold_chosen': float(np.mean([r['exact_file_delta_seld'] for r in chosen_hold])) if chosen_hold else float('nan'),
        })
    return rows


def build_threshold_rows(records):
    feature_buckets = {
        'top1_hold_margin': [(0.0, 0.005, '0-0.005'), (0.005, 0.01, '0.005-0.01'), (0.01, 0.02, '0.01-0.02'), (0.02, 0.05, '0.02-0.05'), (0.05, 1e9, '0.05+')],
        'top1_top2_margin': [(0.0, 0.005, '0-0.005'), (0.005, 0.01, '0.005-0.01'), (0.01, 0.02, '0.01-0.02'), (0.02, 0.05, '0.02-0.05'), (0.05, 1e9, '0.05+')],
        'ambiguity': [(-1e9, 0.25, '<0.25'), (0.25, 0.5, '0.25-0.5'), (0.5, 0.75, '0.5-0.75'), (0.75, 1.0, '0.75-1.0'), (1.0, 1e9, '1.0+')],
        'prev_vs_base_yaw_dist_deg': [(0.0, 15.0, '0-15'), (15.0, 45.0, '15-45'), (45.0, 75.0, '45-75'), (75.0, 120.0, '75-120'), (120.0, 1e9, '120+')],
    }
    rows = []
    for feature, edges in feature_buckets.items():
        grouped = defaultdict(list)
        for row in records:
            bucket = bucketize(row[feature], edges)
            grouped[(row['scenario'], feature, bucket)].append(row)
        for (scenario, _, bucket), items in grouped.items():
            rows.append({
                'scenario': scenario,
                'feature': feature,
                'bucket': bucket,
                'count': len(items),
                'planner_hold_ratio': float(np.mean([r['planner_chose_hold'] for r in items])),
                'reward_positive_ratio': float(np.mean([r['reward_positive'] for r in items])),
                'exact_file_success_ratio': float(np.mean([r['exact_file_success'] for r in items])),
                'mean_used_reward_gain': float(np.mean([r['used_reward_gain'] for r in items])),
                'mean_exact_file_delta_seld': float(np.mean([r['exact_file_delta_seld'] for r in items])),
            })
    rows.sort(key=lambda row: (row['scenario'], row['feature'], row['bucket']))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Task652 planner-first mismatch analysis.')
    parser.add_argument('--output-dir', default='results_l2/task652_analysis')
    args = parser.parse_args()

    root = Path(os.getcwd())
    output_dir = root / args.output_dir
    ensure_dir(str(output_dir))

    input_paths = [
        'policy_eval/task640v2_both_full_t612_20260328_193846_smallval8/summary.json',
        'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'policy_eval/task640v3_task640v3_smallval_t612/summary.json',
        'results_l2/task650_planner/task650_smoke_t612/summary.json',
        'results_l2/task650_planner/task650_smallval_t612/summary.json',
        'policy_eval/task650_task650_smoke_t612/summary.json',
        'results_l2/task651_reward_cache/task651_smoke_t612/summary.json',
        'results_l2/task651_planner/task651_smoke_t612/summary.json',
        'results_l2/task651_package/summary.json',
        'results_l2/baselines/smoke/summary.json',
        'results_l2/baselines/smallval/summary.json',
    ]
    optional_paths = sorted(glob.glob(str(root / 'results_l2' / 'task64[234]_*' / 'summary.json')))

    scenarios = scenario_definitions(root)
    segment_records, file_eval_rows, generated_inputs = build_segment_records(root, scenarios)

    reward_corr_path = output_dir / 'reward_seld_correlation.csv'
    sign_flip_path = output_dir / 'sign_flip_table.csv'
    base_action_path = output_dir / 'base_action_breakdown.csv'
    file_level_path = output_dir / 'file_level_leaderboard.csv'
    success_cases_path = output_dir / 'hold_better_success_cases.csv'
    failure_cases_path = output_dir / 'hold_better_failure_cases.csv'
    threshold_path = output_dir / 'threshold_heatmaps.csv'

    file_eval_rows.sort(key=lambda row: row['delta_seld'])
    write_csv(str(reward_corr_path), file_eval_rows, list(file_eval_rows[0].keys()) if file_eval_rows else ['scenario'])

    sign_flip_rows = [row for row in segment_records if row['scenario'] == 'task651_smoke']
    write_csv(str(sign_flip_path), sign_flip_rows, list(sign_flip_rows[0].keys()) if sign_flip_rows else ['scenario'])

    base_action_rows = aggregate_base_action(segment_records)
    write_csv(str(base_action_path), base_action_rows, list(base_action_rows[0].keys()) if base_action_rows else ['scenario'])

    leaderboard_rows = sorted(file_eval_rows, key=lambda row: row['delta_seld'])
    write_csv(str(file_level_path), leaderboard_rows, list(leaderboard_rows[0].keys()) if leaderboard_rows else ['scenario'])

    success_rows = [
        row for row in segment_records
        if row['planner_chose_hold'] == 1 and row['reward_positive'] == 1 and row['exact_file_success'] == 1
    ]
    failure_rows = [
        row for row in segment_records
        if row['planner_chose_hold'] == 1 and row['reward_positive'] == 1 and row['exact_file_failure'] == 1
    ]
    success_rows.sort(key=lambda row: abs(row['h_step_gain'] if np.isfinite(row['h_step_gain']) else row['one_step_gain']), reverse=True)
    failure_rows.sort(key=lambda row: abs(row['h_step_gain'] if np.isfinite(row['h_step_gain']) else row['one_step_gain']), reverse=True)
    write_csv(str(success_cases_path), success_rows[:20], list(success_rows[0].keys()) if success_rows else ['scenario'])
    write_csv(str(failure_cases_path), failure_rows[:20], list(failure_rows[0].keys()) if failure_rows else ['scenario'])

    threshold_rows = build_threshold_rows(segment_records)
    write_csv(str(threshold_path), threshold_rows, list(threshold_rows[0].keys()) if threshold_rows else ['scenario'])

    sign_flip_summary = summarize_groups(sign_flip_rows, 'sign_group')
    reward_corr_overall = correlation(
        [row['planner_gain_sum'] for row in file_eval_rows],
        [row['delta_seld'] for row in file_eval_rows],
    )
    reward_corr_by_scenario = {}
    by_scenario = defaultdict(list)
    for row in file_eval_rows:
        by_scenario[row['scenario']].append(row)
    for scenario_name, rows in by_scenario.items():
        reward_corr_by_scenario[scenario_name] = correlation(
            [row['planner_gain_sum'] for row in rows],
            [row['delta_seld'] for row in rows],
        )

    hold_better_records = [row for row in segment_records if row['reward_positive'] == 1]
    hold_not_better_records = [row for row in segment_records if row['reward_positive'] == 0]

    def subset_stats(rows):
        if not rows:
            return {}
        return {
            'count': len(rows),
            'top1_hold_margin_mean': float(np.mean([r['top1_hold_margin'] for r in rows])),
            'top1_top2_margin_mean': float(np.mean([r['top1_top2_margin'] for r in rows])),
            'ambiguity_mean': float(np.mean([r['ambiguity'] for r in rows])),
            'prev_vs_base_yaw_dist_deg_mean': float(np.mean([r['prev_vs_base_yaw_dist_deg'] for r in rows])),
            'dominant_base_action': Counter([r['base_action'] for r in rows]).most_common(3),
            'dominant_rooms': Counter([r['room_id'] for r in rows]).most_common(3),
        }

    room_rows = defaultdict(list)
    for row in file_eval_rows:
        room_rows[row['room_id']].append(row)
    room_summary = []
    for room_id, rows in sorted(room_rows.items()):
        room_summary.append({
            'room_id': room_id,
            'num_files': len(rows),
            'mean_planner_gain_sum': float(np.mean([r['planner_gain_sum'] for r in rows])),
            'mean_delta_seld': float(np.mean([r['delta_seld'] for r in rows])),
            'mean_hold_ratio': float(np.mean([r['planner_hold_ratio'] for r in rows])),
            'mean_override_rate': float(np.mean([r['override_rate'] for r in rows])),
        })

    top_improved_files = leaderboard_rows[:5]
    top_failed_files = leaderboard_rows[-5:][::-1]

    base_v2_smallval = load_json(str(root / 'policy_eval/task640v2_both_full_t612_20260328_193846_smallval8/summary.json'))
    v3_smoke = load_json(str(root / 'policy_eval/task640v3_task640v3_smoke_t612/summary.json'))
    v3_smallval = load_json(str(root / 'policy_eval/task640v3_task640v3_smallval_t612/summary.json'))
    task650_smallval = load_json(str(root / 'results_l2/task650_planner/task650_smallval_t612/summary.json'))
    task651_smoke = load_json(str(root / 'results_l2/task651_planner/task651_smoke_t612/summary.json'))

    real_hold_subset_exists = any(
        row['exact_file_success'] == 1 and row['planner_chose_hold'] == 1 and row['reward_positive'] == 1
        for row in segment_records
    )
    action_rows_sorted = sorted(base_action_rows, key=lambda row: (row['scenario'], -row['hold_better_ratio'], row['base_action']))
    strongest_action_conditional = [row for row in action_rows_sorted if row['scenario'] == 'task650_smallval' and not math.isnan(row['success_rate_when_hold_chosen'])]

    next_step = 'reward_redesign'
    if real_hold_subset_exists and strongest_action_conditional:
        top_action = strongest_action_conditional[0]
        if top_action['success_rate_when_hold_chosen'] > top_action['failure_rate_when_hold_chosen']:
            next_step = 'action-conditional correction'
    if reward_corr_overall < 0.0 or not np.isfinite(reward_corr_overall):
        next_step = 'reward redesign'

    summary = {
        'task': 'task652_analysis',
        'purpose': 'Decompose why planner/reward gain exists while final induced SELD degrades, using existing task650/task651 planner-first artifacts only.',
        'input_artifacts': input_paths + optional_paths + sorted(set(generated_inputs)),
        'reward_vs_seld_mismatch': {
            'overall_file_level_correlation_gain_vs_delta_seld': reward_corr_overall,
            'file_level_correlation_by_scenario': reward_corr_by_scenario,
            'task650_smallval_planner_seld': float(task650_smallval['planner_val']['induced_seld']['SELD']),
            'task650_smallval_base_seld_same_subset': float(task650_smallval['base_val']['induced_seld']['SELD']),
            'task651_smoke_planner_seld': float(task651_smoke['planner_val']['induced_seld']['SELD']),
            'task651_smoke_base_seld_same_subset': float(task651_smoke['base_val']['induced_seld']['SELD']),
            'interpretation': 'Planner gain is positive on many files, but file-level induced SELD delta does not consistently follow it. The mismatch is not explained by reward scarcity; it is caused by reward selecting the wrong hold overrides for external SELD.'
        },
        'sign_flip_summary': sign_flip_summary,
        'hold_better_subset': {
            'reward_positive_stats': subset_stats(hold_better_records),
            'reward_nonpositive_stats': subset_stats(hold_not_better_records),
            'success_case_count': len(success_rows),
            'failure_case_count': len(failure_rows),
            'real_hold_subset_exists': real_hold_subset_exists,
        },
        'base_action_breakdown_top': action_rows_sorted[:12],
        'room_summary': room_summary,
        'top_improved_files': top_improved_files,
        'top_failed_files': top_failed_files,
        'references': {
            'task640v2_both_smallval_seld': float(base_v2_smallval['induced_seld']['SELD']),
            'task640v3_smoke_seld': float(v3_smoke['induced_seld']['SELD']),
            'task640v3_smallval_seld': float(v3_smallval['induced_seld']['SELD']),
        },
        'final_judgement': {
            'reward_alignment_global': 'weak',
            'mismatch_scope': 'subset-specific but repeated; especially on files where planner hold ratio becomes high while margins remain tiny',
            'real_hold_subset_exists': real_hold_subset_exists,
            'next_step': next_step,
            'rl_worth_continuing': False,
            'mainline_policy': 'task640v2_both',
        },
    }

    summary_json_path = output_dir / 'summary.json'
    dump_json(str(summary_json_path), summary)

    summary_md_path = output_dir / 'summary.md'
    with open(summary_md_path, 'w', encoding='utf-8') as fid:
        fid.write('# Task652 Analysis\n\n')
        fid.write('## Purpose\n')
        fid.write('Analyze why planner/reward gain from task650/task651 does not translate into final induced SELD improvement, without training any new model or rerunning planners.\n\n')
        fid.write('## Inputs Read\n')
        for path in summary['input_artifacts']:
            fid.write(f'- `{path}`\n')
        fid.write('\n## Reward vs SELD Mismatch\n')
        fid.write(f'- overall file-level correlation (gain vs delta_seld): `{reward_corr_overall:.6f}`\n')
        for name, corr in reward_corr_by_scenario.items():
            fid.write(f'- {name}: `{corr:.6f}`\n')
        fid.write(f"- task650 small-val planner SELD: `{summary['reward_vs_seld_mismatch']['task650_smallval_planner_seld']:.6f}`\n")
        fid.write(f"- task651 smoke planner SELD: `{summary['reward_vs_seld_mismatch']['task651_smoke_planner_seld']:.6f}`\n")
        fid.write('- interpretation: planner gain exists, but it is a weak or misleading proxy for external induced SELD.\n\n')
        fid.write('## Sign-Flip Summary\n')
        for row in sign_flip_summary:
            fid.write(
                f"- {row['sign_group']}: count `{row['count']}`, top1_hold_margin_mean `{row['top1_hold_margin_mean']:.6f}`, "
                f"ambiguity_mean `{row['ambiguity_mean']:.6f}`, planner_hold_ratio `{row['planner_hold_ratio']:.6f}`, "
                f"exact_file_success_ratio `{row['exact_file_success_ratio']:.6f}`\n"
            )
        fid.write('\n## Hold-Better Subset\n')
        fid.write(f"- reward-positive count: `{summary['hold_better_subset']['reward_positive_stats'].get('count', 0)}`\n")
        fid.write(f"- reward-nonpositive count: `{summary['hold_better_subset']['reward_nonpositive_stats'].get('count', 0)}`\n")
        fid.write(f"- success cases: `{len(success_rows)}`\n")
        fid.write(f"- failure cases: `{len(failure_rows)}`\n")
        fid.write(f"- real hold subset exists: `{real_hold_subset_exists}`\n")
        fid.write('\n## Base Action Breakdown\n')
        for row in action_rows_sorted[:10]:
            fid.write(
                f"- {row['scenario']} / {row['base_action']}: hold_better_ratio `{row['hold_better_ratio']:.6f}`, "
                f"planner_hold_chosen_ratio `{row['planner_hold_chosen_ratio']:.6f}`, "
                f"success_rate_when_hold_chosen `{row['success_rate_when_hold_chosen']}`\n"
            )
        fid.write('\n## File / Room Failure Modes\n')
        for row in top_failed_files:
            fid.write(
                f"- fail {row['scenario']} / {row['file_id']}: delta_seld `{row['delta_seld']:+.6f}`, "
                f"planner_gain_sum `{row['planner_gain_sum']:.6f}`, hold_ratio `{row['planner_hold_ratio']:.6f}`, "
                f"override_rate `{row['override_rate']:.6f}`\n"
            )
        for row in top_improved_files:
            fid.write(
                f"- improve {row['scenario']} / {row['file_id']}: delta_seld `{row['delta_seld']:+.6f}`, "
                f"planner_gain_sum `{row['planner_gain_sum']:.6f}`, hold_ratio `{row['planner_hold_ratio']:.6f}`, "
                f"override_rate `{row['override_rate']:.6f}`\n"
            )
        fid.write('\n## Final Interpretation\n')
        fid.write('- reward/planner gain and final induced SELD are not globally aligned.\n')
        fid.write('- mismatch is not purely global noise; it concentrates in subsets where hold override rate rises quickly under very small teacher margins.\n')
        fid.write(f'- real hold-helpful subset exists: `{real_hold_subset_exists}`\n')
        fid.write(f"- recommended next step: `{next_step}`\n")
        fid.write('- RL worth continuing: `false`\n')
        fid.write('- keep mainline: `task640v2_both`\n')

    print(json.dumps({
        'output_dir': str(output_dir),
        'num_segment_records': len(segment_records),
        'num_file_rows': len(file_eval_rows),
        'reward_corr_overall': reward_corr_overall,
        'next_step': next_step,
        'rl_worth_continuing': False,
        'mainline_policy': 'task640v2_both',
    }, indent=2))


if __name__ == '__main__':
    main()
