import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

from task823_pipeline import (
    DenseSeldReward,
    clip_angle_rad_to_range,
    default_paths,
    ensure_dir,
    load_simulator,
    parse_float_tuple,
)


NEAR_TIE_TAU = 1e-3
HIGH_MARGIN_TAU = 1e-2


def action_label(delta_deg):
    delta_deg = float(delta_deg)
    if abs(delta_deg - round(delta_deg)) < 1e-6:
        return f'{int(round(delta_deg)):+d}'
    return f'{delta_deg:+.3f}'


def summarize_rows(rows):
    margins = np.asarray([row['reward_margin'] for row in rows], dtype=np.float32)
    best_counts = Counter(row['true_best_action_label'] for row in rows)
    return {
        'n_states': int(len(rows)),
        'true_best_distribution': dict(sorted(best_counts.items())),
        'mean_reward_margin': float(np.mean(margins)) if margins.size else 0.0,
        'median_reward_margin': float(np.median(margins)) if margins.size else 0.0,
        'p90_reward_margin': float(np.percentile(margins, 90)) if margins.size else 0.0,
        'near_tie_rate_tau_1e3': float(np.mean(margins <= NEAR_TIE_TAU)) if margins.size else 0.0,
        'high_margin_rate_tau_1e2': float(np.mean(margins >= HIGH_MARGIN_TAU)) if margins.size else 0.0,
    }


def load_existing_3action_rows(csv_path, requested_splits):
    if not csv_path or (not os.path.isfile(csv_path)):
        return [], {}
    rows = []
    row_map = {}
    requested = set(requested_splits)
    with open(csv_path, 'r', encoding='utf-8') as f:
        for raw in csv.DictReader(f):
            if raw['split'] not in requested:
                continue
            row = {
                'split': raw['split'],
                'file': raw['file'],
                'seg_idx': int(raw['seg_idx']),
                'state_id': raw['state_id'],
                'initial_yaw_deg': float(raw['initial_yaw_deg']),
                'action_space': '3action',
                'delta_actions_deg': json.dumps([-15.0, 0.0, 15.0]),
                'reward_table': json.dumps([float(raw['r_m15']), float(raw['r_0']), float(raw['r_p15'])]),
                'loss_after_table': json.dumps([float(raw['loss_after_m15']), float(raw['loss_after_0']), float(raw['loss_after_p15'])]),
                'loss_before': float(raw['loss_before']),
                'true_best_action_idx': int(raw['true_best_action_id']),
                'true_best_action_label': raw['true_best_action_value'],
                'second_best_action_idx': int(raw['second_best_action_id']),
                'second_best_action_label': raw['second_best_action_value'],
                'reward_margin': float(raw['reward_margin']),
                'reward_std': float(raw['reward_std']),
                'reward_range': float(raw['reward_range']),
                'near_tie_tau_1e3': int(float(raw['reward_margin']) <= NEAR_TIE_TAU),
                'high_margin_tau_1e2': int(float(raw['reward_margin']) >= HIGH_MARGIN_TAU),
            }
            rows.append(row)
            row_map[(row['split'], row['file'], row['seg_idx'], row['initial_yaw_deg'])] = row
    return rows, row_map


def compute_rows_for_action_space(split_name, sim_payload, reward_env, delta_actions_deg, initial_yaw_choices_deg, shared_3action_map=None):
    rows = []
    file_ids = list(sim_payload.get('val_file_ids', []))
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        for seg_idx in range(nseg):
            start_label_frame = int(file_payload['start_label_frame'][seg_idx])
            duration_frames = int(file_payload['duration_frames'][seg_idx])
            for initial_yaw_deg in initial_yaw_choices_deg:
                current_yaw_rad = math.radians(float(initial_yaw_deg))
                rewards_by_label = {}
                after_by_label = {}
                loss_before = None
                shared_row = None
                if shared_3action_map is not None:
                    shared_row = shared_3action_map.get((split_name, str(file_id), int(seg_idx), float(initial_yaw_deg)))
                if shared_row is not None:
                    rewards_by_label['-15'] = float(json.loads(shared_row['reward_table'])[0])
                    rewards_by_label['+0'] = float(json.loads(shared_row['reward_table'])[1])
                    rewards_by_label['+15'] = float(json.loads(shared_row['reward_table'])[2])
                    after_table = json.loads(shared_row['loss_after_table'])
                    after_by_label['-15'] = float(after_table[0])
                    after_by_label['+0'] = float(after_table[1])
                    after_by_label['+15'] = float(after_table[2])
                    loss_before = float(shared_row['loss_before'])
                for delta_deg in delta_actions_deg:
                    label = action_label(delta_deg)
                    if label in rewards_by_label:
                        continue
                    next_yaw_rad = clip_angle_rad_to_range(current_yaw_rad + math.radians(float(delta_deg)), -90.0, 90.0)
                    reward, before, after = reward_env.segment_improvement(
                        file_id,
                        seg_idx,
                        start_label_frame,
                        duration_frames,
                        current_yaw_rad,
                        next_yaw_rad,
                    )
                    rewards_by_label[label] = float(reward)
                    after_by_label[label] = float(after)
                    if loss_before is None:
                        loss_before = float(before)
                rewards = np.asarray([rewards_by_label[action_label(v)] for v in delta_actions_deg], dtype=np.float32)
                after_losses = [after_by_label[action_label(v)] for v in delta_actions_deg]
                order = np.argsort(rewards)[::-1]
                best_idx = int(order[0])
                second_idx = int(order[1]) if rewards.shape[0] > 1 else int(order[0])
                rows.append({
                    'split': split_name,
                    'file': str(file_id),
                    'seg_idx': int(seg_idx),
                    'state_id': f'{split_name}:{file_id}:{seg_idx}:{int(round(float(initial_yaw_deg))):+d}',
                    'initial_yaw_deg': float(initial_yaw_deg),
                    'action_space': '3action' if len(delta_actions_deg) == 3 else '5action',
                    'delta_actions_deg': json.dumps([float(v) for v in delta_actions_deg]),
                    'reward_table': json.dumps([float(v) for v in rewards.tolist()]),
                    'loss_after_table': json.dumps([float(v) for v in after_losses]),
                    'loss_before': float(loss_before),
                    'true_best_action_idx': best_idx,
                    'true_best_action_label': action_label(delta_actions_deg[best_idx]),
                    'second_best_action_idx': second_idx,
                    'second_best_action_label': action_label(delta_actions_deg[second_idx]),
                    'reward_margin': float(rewards[best_idx] - rewards[second_idx]),
                    'reward_std': float(np.std(rewards)),
                    'reward_range': float(np.max(rewards) - np.min(rewards)),
                    'near_tie_tau_1e3': int(float(rewards[best_idx] - rewards[second_idx]) <= NEAR_TIE_TAU),
                    'high_margin_tau_1e2': int(float(rewards[best_idx] - rewards[second_idx]) >= HIGH_MARGIN_TAU),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description='Task823 action-space expansion offline separability analysis')
    parser.add_argument('--teacher-task-id', default='612')
    parser.add_argument('--evaluator-job-id', default='oracle612')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--initial-yaw-choices-deg', default='-30,0,30')
    parser.add_argument('--splits', default='smoke,smallval')
    parser.add_argument('--reuse-3action-csv', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task820_firststep_analysis/first_step_reward_table.csv')
    parser.add_argument('--output-root', default='/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task823_actionspace')
    args = parser.parse_args()

    ensure_dir(args.output_root)
    reward_env = DenseSeldReward(
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=args.device,
    )
    initial_yaw_choices_deg = tuple(float(v) for v in parse_float_tuple(args.initial_yaw_choices_deg))
    requested_splits = [token.strip() for token in str(args.splits).split(',') if token.strip()]
    action_spaces = {
        '5action': (-30.0, -15.0, 0.0, 15.0, 30.0),
    }

    all_rows = []
    summary = {'task': 'task823_actionspace_separability', 'splits': {}, 'thresholds': {
        'near_tie_tau': NEAR_TIE_TAU,
        'high_margin_tau': HIGH_MARGIN_TAU,
    }}
    comparison_rows = []

    existing_3action_rows, existing_3action_map = load_existing_3action_rows(args.reuse_3action_csv, requested_splits)
    if existing_3action_rows:
        all_rows.extend(existing_3action_rows)

    for split_name in requested_splits:
        sim_payload = load_simulator(default_paths(split_name, args.teacher_task_id)['simulator_path'])
        split_summary = {}
        split_3action_rows = [row for row in existing_3action_rows if row['split'] == split_name]
        if split_3action_rows:
            stats = summarize_rows(split_3action_rows)
            split_summary['3action'] = stats
            comparison_rows.append({
                'split': split_name,
                'action_space': '3action',
                'n_states': stats['n_states'],
                'true_best_distribution': json.dumps(stats['true_best_distribution'], sort_keys=True),
                'mean_reward_margin': stats['mean_reward_margin'],
                'median_reward_margin': stats['median_reward_margin'],
                'p90_reward_margin': stats['p90_reward_margin'],
                'near_tie_rate_tau_1e3': stats['near_tie_rate_tau_1e3'],
                'high_margin_rate_tau_1e2': stats['high_margin_rate_tau_1e2'],
            })
        for action_space_name, delta_actions_deg in action_spaces.items():
            rows = compute_rows_for_action_space(
                split_name=split_name,
                sim_payload=sim_payload,
                reward_env=reward_env,
                delta_actions_deg=delta_actions_deg,
                initial_yaw_choices_deg=initial_yaw_choices_deg,
                shared_3action_map=existing_3action_map,
            )
            all_rows.extend(rows)
            stats = summarize_rows(rows)
            split_summary[action_space_name] = stats
            comparison_rows.append({
                'split': split_name,
                'action_space': action_space_name,
                'n_states': stats['n_states'],
                'true_best_distribution': json.dumps(stats['true_best_distribution'], sort_keys=True),
                'mean_reward_margin': stats['mean_reward_margin'],
                'median_reward_margin': stats['median_reward_margin'],
                'p90_reward_margin': stats['p90_reward_margin'],
                'near_tie_rate_tau_1e3': stats['near_tie_rate_tau_1e3'],
                'high_margin_rate_tau_1e2': stats['high_margin_rate_tau_1e2'],
            })
        summary['splits'][split_name] = split_summary

    overall_summary = {}
    grouped_rows = defaultdict(list)
    for row in all_rows:
        grouped_rows[row['action_space']].append(row)
    for action_space_name, rows in grouped_rows.items():
        overall_summary[action_space_name] = summarize_rows(rows)
    summary['overall'] = overall_summary

    reward_table_csv = os.path.join(args.output_root, 'first_step_reward_table.csv')
    with open(reward_table_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()) if all_rows else ['split'])
        writer.writeheader()
        writer.writerows(all_rows)

    comparison_csv = os.path.join(args.output_root, 'actionspace_separability_comparison.csv')
    with open(comparison_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()) if comparison_rows else ['split'])
        writer.writeheader()
        writer.writerows(comparison_rows)

    summary_json = os.path.join(args.output_root, 'actionspace_separability_summary.json')
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        'reward_table_csv': reward_table_csv,
        'comparison_csv': comparison_csv,
        'summary_json': summary_json,
        'rows': len(all_rows),
    }, indent=2))


if __name__ == '__main__':
    main()
