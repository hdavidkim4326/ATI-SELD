#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from collections import Counter

import numpy as np
import torch

from build_task63_dataset import pick_device
from task800_pipeline import (
    EPS,
    angular_distance_rad,
    default_paths as task800_default_paths,
    ensure_dir,
    evaluate_induced_seld_local,
    load_simulator,
    mean_or_zero,
    nearest_prev_idx,
    read_ref_summary,
    resolve_initial_yaw_for_eval,
)


def stable_softmax_np(x, temperature=0.35):
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.astype(np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    z = (arr - mean) / max(std, EPS)
    scaled = z / max(float(temperature), EPS)
    scaled = scaled - float(np.max(scaled))
    prob = np.exp(scaled)
    prob = prob / (float(np.sum(prob)) + EPS)
    return prob.astype(np.float32, copy=False)


def wrap_angle_rad(x):
    return float(((float(x) + math.pi) % (2.0 * math.pi)) - math.pi)


def infer_run_mode(subset_tag):
    subset_tag = str(subset_tag or '').strip().lower()
    return 'smallval' if 'smallval' in subset_tag else 'smoke'


def selector_action_meta(meta):
    action_names = list(meta['task640_action_names'])
    action_yaw_deg = np.asarray(meta['task640_action_yaw_deg'], dtype=np.float32)
    action_yaw_rad = np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32)
    action_is_hold = np.asarray(meta['task640_action_is_hold'], dtype=np.int64)
    nonhold_ids = [idx for idx, is_hold in enumerate(action_is_hold.tolist()) if int(is_hold) == 0]
    return {
        'full_names': action_names,
        'full_yaw_deg': action_yaw_deg,
        'full_yaw_rad': action_yaw_rad,
        'full_is_hold': action_is_hold,
        'nonhold_ids': np.asarray(nonhold_ids, dtype=np.int64),
        'nonhold_names': [action_names[idx] for idx in nonhold_ids],
        'nonhold_yaw_deg': action_yaw_deg[nonhold_ids].astype(np.float32, copy=False),
        'nonhold_yaw_rad': action_yaw_rad[nonhold_ids].astype(np.float32, copy=False),
    }


def entropy_from_prob(prob):
    prob = np.asarray(prob, dtype=np.float32)
    if prob.size == 0:
        return 0.0
    return float(-(prob * np.log(np.clip(prob, EPS, None))).sum() / max(math.log(max(int(prob.shape[0]), 2)), EPS))


def action_to_prev_idx_map(meta, prev_yaw_rad):
    action_yaw_rad = np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32)
    action_is_hold = np.asarray(meta['task640_action_is_hold'], dtype=np.int64)
    prev_yaw_rad = np.asarray(prev_yaw_rad, dtype=np.float32)
    mapping = []
    for action_id, yaw_rad in enumerate(action_yaw_rad.tolist()):
        if int(action_is_hold[action_id]) == 1:
            mapping.append(-1)
        else:
            mapping.append(int(np.argmin(np.abs(prev_yaw_rad - float(yaw_rad)))))
    return np.asarray(mapping, dtype=np.int64)


def build_dynamic_q_tables(
    utility_full,
    prev_yaw_rad,
    meta,
    discount=0.85,
    switch_cost=0.0,
    yaw_change_penalty=0.0,
):
    utility_full = np.asarray(utility_full, dtype=np.float32)
    prev_yaw_rad = np.asarray(prev_yaw_rad, dtype=np.float32)
    nb_segments, nb_prev, nb_actions = utility_full.shape
    action_yaw_rad = np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32)
    action_is_hold = np.asarray(meta['task640_action_is_hold'], dtype=np.int64)
    action_next_prev_idx = action_to_prev_idx_map(meta, prev_yaw_rad)

    value_table = np.zeros((nb_segments + 1, nb_prev), dtype=np.float32)
    q_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    greedy_action = np.zeros((nb_segments, nb_prev), dtype=np.int64)
    for seg_idx in range(nb_segments - 1, -1, -1):
        for prev_idx in range(nb_prev):
            prev_yaw = float(prev_yaw_rad[prev_idx])
            for action_id in range(nb_actions):
                immediate = float(utility_full[seg_idx, prev_idx, action_id])
                if int(action_is_hold[action_id]) == 1:
                    next_prev_idx = int(prev_idx)
                    penalty = 0.0
                else:
                    next_prev_idx = int(action_next_prev_idx[action_id])
                    yaw_gap = abs(math.degrees(angular_distance_rad(prev_yaw, float(action_yaw_rad[action_id]))))
                    penalty = float(switch_cost)
                    if float(yaw_change_penalty) > 0.0:
                        penalty += float(yaw_change_penalty) * float(yaw_gap / 90.0)
                q_table[seg_idx, prev_idx, action_id] = float(immediate - penalty + float(discount) * float(value_table[seg_idx + 1, next_prev_idx]))
            greedy_action[seg_idx, prev_idx] = int(np.argmax(q_table[seg_idx, prev_idx]))
            value_table[seg_idx, prev_idx] = float(np.max(q_table[seg_idx, prev_idx]))
    return {
        'q_table': q_table.astype(np.float32, copy=False),
        'value_table': value_table.astype(np.float32, copy=False),
        'greedy_action': greedy_action.astype(np.int64, copy=False),
        'action_next_prev_idx': action_next_prev_idx.astype(np.int64, copy=False),
    }


def build_persistent_q_tables(
    utility_full,
    prev_yaw_rad,
    meta,
    horizon=3,
    discount=0.7,
    switch_cost=0.0,
    yaw_change_penalty=0.0,
):
    utility_full = np.asarray(utility_full, dtype=np.float32)
    prev_yaw_rad = np.asarray(prev_yaw_rad, dtype=np.float32)
    nb_segments, nb_prev, nb_actions = utility_full.shape
    action_yaw_rad = np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32)
    action_is_hold = np.asarray(meta['task640_action_is_hold'], dtype=np.int64)
    action_next_prev_idx = action_to_prev_idx_map(meta, prev_yaw_rad)

    horizon = max(int(horizon), 1)
    persistent_q = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    for seg_idx in range(nb_segments):
        local_h = min(horizon, nb_segments - seg_idx)
        for prev_idx in range(nb_prev):
            prev_yaw = float(prev_yaw_rad[prev_idx])
            for action_id in range(nb_actions):
                if int(action_is_hold[action_id]) == 1:
                    locked_prev_idx = int(prev_idx)
                    penalty = 0.0
                else:
                    locked_prev_idx = int(action_next_prev_idx[action_id])
                    yaw_gap = abs(math.degrees(angular_distance_rad(prev_yaw, float(action_yaw_rad[action_id]))))
                    penalty = float(switch_cost)
                    if float(yaw_change_penalty) > 0.0:
                        penalty += float(yaw_change_penalty) * float(yaw_gap / 90.0)
                total = float(utility_full[seg_idx, prev_idx, action_id]) - penalty
                for offset in range(1, local_h):
                    total += float(discount) ** int(offset) * float(utility_full[seg_idx + offset, locked_prev_idx, 0])
                persistent_q[seg_idx, prev_idx, action_id] = float(total)
    return {
        'q_table': persistent_q.astype(np.float32, copy=False),
        'action_next_prev_idx': action_next_prev_idx.astype(np.int64, copy=False),
    }


def build_dual_teacher_for_file(
    file_payload,
    meta,
    selector_temperature=0.35,
    gate_adv_threshold=0.002,
    gate_margin_threshold=0.0,
    teacher_version='v2',
    discount=0.85,
    switch_cost=0.0,
    yaw_change_penalty=0.0,
    persistence_horizon=3,
    persistence_discount=0.7,
):
    action_meta = selector_action_meta(meta)
    utility_full = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    prev_yaw_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    if str(teacher_version).lower() == 'v3':
        dp = build_persistent_q_tables(
            utility_full,
            prev_yaw_rad,
            meta,
            horizon=persistence_horizon,
            discount=persistence_discount,
            switch_cost=switch_cost,
            yaw_change_penalty=yaw_change_penalty,
        )
    else:
        dp = build_dynamic_q_tables(
            utility_full,
            prev_yaw_rad,
            meta,
            discount=discount,
            switch_cost=switch_cost,
            yaw_change_penalty=yaw_change_penalty,
        )
    q_full = np.asarray(dp['q_table'], dtype=np.float32)
    utility_nonhold = utility_full[:, :, 1:].astype(np.float32, copy=False)
    q_nonhold = q_full[:, :, 1:].astype(np.float32, copy=False)
    nb_segments, nb_prev, nb_nonhold = utility_nonhold.shape

    selector_soft_target = np.zeros((nb_segments, nb_prev, nb_nonhold), dtype=np.float32)
    selector_top1_nonhold_idx = np.zeros((nb_segments, nb_prev), dtype=np.int64)
    selector_top1_action_id = np.zeros((nb_segments, nb_prev), dtype=np.int64)
    selector_top1_margin = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    selector_entropy = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    gate_best_switch_gain = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    gate_label = np.zeros((nb_segments, nb_prev), dtype=np.int64)

    gate_hold_value = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    gate_best_switch_value = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    gate_switch_advantage = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    selector_expected_switch_value = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    selector_expected_switch_advantage = np.zeros((nb_segments, nb_prev), dtype=np.float32)
    selector_adv_nonhold = np.zeros((nb_segments, nb_prev, nb_nonhold), dtype=np.float32)

    hold_near_best = np.asarray(file_payload['task640_hold_near_best'], dtype=np.int64)
    teacher_top1_hold_margin = np.asarray(file_payload['task640_teacher_top1_hold_margin'], dtype=np.float32)
    teacher_is_silence_hold = np.asarray(file_payload.get('teacher_is_silence_hold', np.zeros((nb_segments,), dtype=np.int64)), dtype=np.int64)
    action_next_prev_idx = np.asarray(dp['action_next_prev_idx'], dtype=np.int64)

    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            util = np.asarray(q_nonhold[seg_idx, prev_idx], dtype=np.float32)
            hold_value = float(q_full[seg_idx, prev_idx, 0])
            adv = np.asarray(util - hold_value, dtype=np.float32)
            prob = stable_softmax_np(adv, temperature=selector_temperature)
            selector_soft_target[seg_idx, prev_idx] = prob
            selector_adv_nonhold[seg_idx, prev_idx] = adv
            best_idx = int(np.argmax(util))
            sorted_util = np.sort(util)[::-1]
            second_val = float(sorted_util[1]) if sorted_util.shape[0] > 1 else float(sorted_util[0])
            best_val = float(util[best_idx])
            expected_switch_value = float(np.sum(prob * util))
            expected_switch_advantage = float(expected_switch_value - hold_value)
            proposal_action_id = int(action_meta['nonhold_ids'][best_idx])
            proposal_changes_yaw = int(action_next_prev_idx[proposal_action_id] != int(prev_idx))
            selector_top1_nonhold_idx[seg_idx, prev_idx] = int(best_idx)
            selector_top1_action_id[seg_idx, prev_idx] = int(proposal_action_id)
            selector_top1_margin[seg_idx, prev_idx] = float(best_val - second_val)
            selector_entropy[seg_idx, prev_idx] = entropy_from_prob(prob)
            gate_best_switch_gain[seg_idx, prev_idx] = float(best_val)
            gate_hold_value[seg_idx, prev_idx] = float(hold_value)
            gate_best_switch_value[seg_idx, prev_idx] = float(best_val)
            gate_switch_advantage[seg_idx, prev_idx] = float(expected_switch_advantage)
            selector_expected_switch_value[seg_idx, prev_idx] = float(expected_switch_value)
            selector_expected_switch_advantage[seg_idx, prev_idx] = float(expected_switch_advantage)
            gate_label[seg_idx, prev_idx] = int(
                int(teacher_is_silence_hold[seg_idx]) == 0
                and int(proposal_changes_yaw) == 1
                and float(expected_switch_advantage) >= float(gate_adv_threshold)
                and float(best_val - second_val) >= float(gate_margin_threshold)
            )

    selector_top1_yaw_deg = action_meta['full_yaw_deg'][selector_top1_action_id].astype(np.float32, copy=False)
    selector_top1_yaw_rad = action_meta['full_yaw_rad'][selector_top1_action_id].astype(np.float32, copy=False)

    return {
        'file_id': str(file_payload['file_id']),
        'split': str(file_payload['split']),
        'segment_idx': np.asarray(file_payload['segment_idx'], dtype=np.int64),
        'start_label_frame': np.asarray(file_payload['start_label_frame'], dtype=np.int64),
        'start_time_s': np.asarray(file_payload['start_time_s'], dtype=np.float32),
        'duration_frames': np.asarray(file_payload['duration_frames'], dtype=np.int64),
        'task640_prev_yaw_deg': np.asarray(file_payload['task640_prev_yaw_deg'], dtype=np.float32),
        'task640_prev_yaw_rad': np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32),
        'task640_prev_yaw_bin': np.asarray(file_payload['task640_prev_yaw_bin'], dtype=np.int64),
        'teacher_yaw_rad': np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32),
        'teacher_yaw_bin': np.asarray(file_payload['teacher_yaw_bin'], dtype=np.int64),
        'teacher_is_silence_hold': teacher_is_silence_hold,
        'teacher_loss_margin': np.asarray(file_payload.get('teacher_loss_margin', np.zeros((nb_segments,), dtype=np.float32)), dtype=np.float32),
        'task640_hold_near_best': hold_near_best,
        'task640_best_gain': np.asarray(file_payload['task640_best_gain'], dtype=np.float32),
        'task640_teacher_top1_margin': np.asarray(file_payload['task640_teacher_top1_margin'], dtype=np.float32),
        'task640_teacher_top1_hold_margin': teacher_top1_hold_margin,
        'selector_utility_nonhold': utility_nonhold,
        'selector_q_nonhold': q_nonhold,
        'selector_adv_nonhold': selector_adv_nonhold,
        'q_full': q_full,
        'value_table': np.asarray(dp['value_table'][:-1], dtype=np.float32) if 'value_table' in dp else np.zeros((nb_segments, nb_prev), dtype=np.float32),
        'selector_soft_target': selector_soft_target,
        'selector_top1_nonhold_idx': selector_top1_nonhold_idx,
        'selector_top1_action_id': selector_top1_action_id,
        'selector_top1_yaw_deg': selector_top1_yaw_deg,
        'selector_top1_yaw_rad': selector_top1_yaw_rad,
        'selector_top1_margin': selector_top1_margin,
        'selector_entropy': selector_entropy,
        'selector_expected_switch_value': selector_expected_switch_value,
        'selector_expected_switch_advantage': selector_expected_switch_advantage,
        'gate_best_switch_gain': gate_best_switch_gain,
        'gate_hold_value': gate_hold_value,
        'gate_best_switch_value': gate_best_switch_value,
        'gate_switch_advantage': gate_switch_advantage,
        'gate_label': gate_label,
    }


def summarize_dual_teacher_states(teacher_payload, split_name='val'):
    file_ids = list(teacher_payload.get(f'{split_name}_file_ids', []))
    gate_vals = []
    gate_scores = []
    gate_adv = []
    gate_margins = []
    hold_nb = []
    silence = []
    selector_entropy = []
    action_hist = Counter()
    for file_id in file_ids:
        rec = teacher_payload['files'][file_id]
        gate = np.asarray(rec['gate_label'], dtype=np.int64).reshape(-1)
        gate_vals.append(gate.astype(np.float32))
        gate_scores.append(np.asarray(rec['gate_best_switch_value'], dtype=np.float32).reshape(-1))
        gate_adv.append(np.asarray(rec['gate_switch_advantage'], dtype=np.float32).reshape(-1))
        gate_margins.append(np.asarray(rec['selector_top1_margin'], dtype=np.float32).reshape(-1))
        hold_nb.append(np.asarray(rec['task640_hold_near_best'], dtype=np.int64).reshape(-1).astype(np.float32))
        selector_entropy.append(np.asarray(rec['selector_entropy'], dtype=np.float32).reshape(-1))
        silence_mask = np.repeat(np.asarray(rec['teacher_is_silence_hold'], dtype=np.int64)[:, None], np.asarray(rec['gate_label']).shape[1], axis=1)
        silence.append(silence_mask.reshape(-1).astype(np.float32))
        top1_ids = np.asarray(rec['selector_top1_action_id'], dtype=np.int64).reshape(-1)
        for action_id in top1_ids.tolist():
            action_hist[teacher_payload['selector_action_names_full'][int(action_id)]] += 1

    gate_vals = np.concatenate(gate_vals, axis=0) if gate_vals else np.zeros((0,), dtype=np.float32)
    gate_scores = np.concatenate(gate_scores, axis=0) if gate_scores else np.zeros((0,), dtype=np.float32)
    gate_adv = np.concatenate(gate_adv, axis=0) if gate_adv else np.zeros((0,), dtype=np.float32)
    gate_margins = np.concatenate(gate_margins, axis=0) if gate_margins else np.zeros((0,), dtype=np.float32)
    hold_nb = np.concatenate(hold_nb, axis=0) if hold_nb else np.zeros((0,), dtype=np.float32)
    silence = np.concatenate(silence, axis=0) if silence else np.zeros((0,), dtype=np.float32)
    selector_entropy = np.concatenate(selector_entropy, axis=0) if selector_entropy else np.zeros((0,), dtype=np.float32)
    return {
        'split': str(split_name),
        'num_files': int(len(file_ids)),
        'num_states': int(gate_vals.shape[0]),
        'gate_positive_rate': float(np.mean(gate_vals)) if gate_vals.size else 0.0,
        'gate_positive_rate_non_silence': float(np.sum(gate_vals * (1.0 - silence)) / max(float(np.sum(1.0 - silence)), 1.0)) if gate_vals.size else 0.0,
        'mean_best_switch_value': float(np.mean(gate_scores)) if gate_scores.size else 0.0,
        'median_best_switch_value': float(np.median(gate_scores)) if gate_scores.size else 0.0,
        'p90_best_switch_value': float(np.quantile(gate_scores, 0.9)) if gate_scores.size else 0.0,
        'mean_switch_advantage': float(np.mean(gate_adv)) if gate_adv.size else 0.0,
        'median_switch_advantage': float(np.median(gate_adv)) if gate_adv.size else 0.0,
        'p90_switch_advantage': float(np.quantile(gate_adv, 0.9)) if gate_adv.size else 0.0,
        'mean_selector_margin': float(np.mean(gate_margins)) if gate_margins.size else 0.0,
        'median_selector_margin': float(np.median(gate_margins)) if gate_margins.size else 0.0,
        'p10_selector_margin': float(np.quantile(gate_margins, 0.1)) if gate_margins.size else 0.0,
        'mean_selector_entropy': float(np.mean(selector_entropy)) if selector_entropy.size else 0.0,
        'hold_near_best_ratio': float(np.mean(hold_nb)) if hold_nb.size else 0.0,
        'silence_ratio': float(np.mean(silence)) if silence.size else 0.0,
        'selector_top1_histogram': dict(sorted(action_hist.items())),
    }


def build_dual_teacher_payload(
    sim_payload,
    selector_temperature=0.35,
    gate_adv_threshold=0.002,
    gate_margin_threshold=0.0,
    teacher_version='v2',
    discount=0.85,
    switch_cost=0.0,
    yaw_change_penalty=0.0,
    persistence_horizon=3,
    persistence_discount=0.7,
):
    meta = sim_payload['meta']
    action_meta = selector_action_meta(meta)
    files = {}
    for file_id, file_payload in sim_payload['files'].items():
        files[file_id] = build_dual_teacher_for_file(
            file_payload,
            meta,
            selector_temperature=selector_temperature,
            gate_adv_threshold=gate_adv_threshold,
            gate_margin_threshold=gate_margin_threshold,
            teacher_version=teacher_version,
            discount=discount,
            switch_cost=switch_cost,
            yaw_change_penalty=yaw_change_penalty,
            persistence_horizon=persistence_horizon,
            persistence_discount=persistence_discount,
        )
    payload = {
        'task': 'task850_dual_oracle_teacher',
        'teacher_version': str(teacher_version),
        'teacher_task_id': str(sim_payload.get('teacher_task_id', '612')),
        'subset_tag': str(sim_payload.get('subset_tag', '')),
        'teacher_source': str(sim_payload.get('teacher_source', 'strongabs')),
        'strong_teacher_yaw_deg': list(sim_payload.get('strong_teacher_yaw_deg', [])),
        'simulator_path': str(sim_payload.get('simulator_path', '')),
        'train_file_ids': list(sim_payload.get('train_file_ids', [])),
        'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        'selector_temperature': float(selector_temperature),
        'gate_adv_threshold': float(gate_adv_threshold),
        'gate_margin_threshold': float(gate_margin_threshold),
        'discount': float(discount),
        'switch_cost': float(switch_cost),
        'yaw_change_penalty': float(yaw_change_penalty),
        'persistence_horizon': int(persistence_horizon),
        'persistence_discount': float(persistence_discount),
        'selector_action_ids_nonhold': selector_action_meta(meta)['nonhold_ids'].astype(np.int64),
        'selector_action_names_nonhold': list(action_meta['nonhold_names']),
        'selector_action_yaw_deg_nonhold': action_meta['nonhold_yaw_deg'].astype(np.float32),
        'selector_action_yaw_rad_nonhold': action_meta['nonhold_yaw_rad'].astype(np.float32),
        'selector_action_names_full': list(action_meta['full_names']),
        'selector_action_yaw_deg_full': action_meta['full_yaw_deg'].astype(np.float32),
        'selector_action_yaw_rad_full': action_meta['full_yaw_rad'].astype(np.float32),
        'files': files,
    }
    payload['summary'] = {
        'train': summarize_dual_teacher_states(payload, 'train'),
        'val': summarize_dual_teacher_states(payload, 'val'),
    }
    return payload


def save_dual_teacher_payload(payload, output_path, summary_json, summary_md):
    ensure_dir(os.path.dirname(output_path))
    torch.save(payload, output_path)
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(payload['summary']), f, indent=2, ensure_ascii=False)
    with open(summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task850 Dual Oracle Teacher\n\n')
        f.write('- teacher_version: `{}`\n'.format(payload.get('teacher_version', 'v2')))
        f.write('- teacher_task_id: `{}`\n'.format(payload['teacher_task_id']))
        f.write('- subset_tag: `{}`\n'.format(payload['subset_tag']))
        f.write('- teacher_source: `{}`\n'.format(payload['teacher_source']))
        f.write('- selector_temperature: `{:.4f}`\n'.format(float(payload['selector_temperature'])))
        f.write('- gate_adv_threshold: `{:.6f}`\n'.format(float(payload['gate_adv_threshold'])))
        f.write('- gate_margin_threshold: `{:.6f}`\n'.format(float(payload['gate_margin_threshold'])))
        f.write('- discount: `{:.4f}`\n'.format(float(payload['discount'])))
        f.write('- switch_cost: `{:.6f}`\n'.format(float(payload['switch_cost'])))
        f.write('- yaw_change_penalty: `{:.6f}`\n'.format(float(payload['yaw_change_penalty'])))
        f.write('- persistence_horizon: `{}`\n'.format(int(payload.get('persistence_horizon', 3))))
        f.write('- persistence_discount: `{:.4f}`\n'.format(float(payload.get('persistence_discount', 0.7))))
        for split_name in ['train', 'val']:
            split = payload['summary'][split_name]
            f.write('\n## {}\n\n'.format(split_name))
            f.write('- num_files: `{}`\n'.format(split['num_files']))
            f.write('- num_states: `{}`\n'.format(split['num_states']))
            f.write('- gate_positive_rate: `{:.6f}`\n'.format(split['gate_positive_rate']))
            f.write('- gate_positive_rate_non_silence: `{:.6f}`\n'.format(split['gate_positive_rate_non_silence']))
            f.write('- mean_best_switch_value: `{:.6f}`\n'.format(split['mean_best_switch_value']))
            f.write('- median_best_switch_value: `{:.6f}`\n'.format(split['median_best_switch_value']))
            f.write('- p90_best_switch_value: `{:.6f}`\n'.format(split['p90_best_switch_value']))
            f.write('- mean_switch_advantage: `{:.6f}`\n'.format(split['mean_switch_advantage']))
            f.write('- median_switch_advantage: `{:.6f}`\n'.format(split['median_switch_advantage']))
            f.write('- p90_switch_advantage: `{:.6f}`\n'.format(split['p90_switch_advantage']))
            f.write('- mean_selector_margin: `{:.6f}`\n'.format(split['mean_selector_margin']))
            f.write('- mean_selector_entropy: `{:.6f}`\n'.format(split['mean_selector_entropy']))
            f.write('- hold_near_best_ratio: `{:.6f}`\n'.format(split['hold_near_best_ratio']))
            f.write('- silence_ratio: `{:.6f}`\n'.format(split['silence_ratio']))
            f.write('- selector_top1_histogram: `{}`\n'.format(json.dumps(split['selector_top1_histogram'], ensure_ascii=False)))


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def action_name_sequence_stats(action_name_sequences, yaw_sequences, initial_yaw_degs):
    hist = Counter()
    hold_flags = []
    switch_flags = []
    yaw_change_vals = []
    prefix_hist = Counter()
    for labels, yaw_schedule, initial_yaw_deg in zip(action_name_sequences, yaw_sequences, initial_yaw_degs):
        labels = list(labels)
        yaw_schedule = np.asarray(yaw_schedule, dtype=np.float32)
        if not labels:
            continue
        for label in labels:
            hist[str(label)] += 1
            hold_flags.append(1.0 if str(label) == 'hold' else 0.0)
        if len(labels) > 1:
            switch_flags.extend([1.0 if labels[idx] != labels[idx - 1] else 0.0 for idx in range(1, len(labels))])
        prev = np.concatenate((np.asarray([math.radians(float(initial_yaw_deg))], dtype=np.float32), yaw_schedule[:-1]), axis=0)
        yaw_change_vals.extend([abs(math.degrees(wrap_angle_rad(float(cur) - float(prev_yaw)))) for cur, prev_yaw in zip(yaw_schedule, prev)])
        prefix_hist[' '.join(labels[:3])] += 1
    dominant_prefix = None
    dominant_rate = 0.0
    total_sequences = max(len(action_name_sequences), 1)
    if prefix_hist:
        dominant_prefix, count = max(prefix_hist.items(), key=lambda kv: kv[1])
        dominant_rate = float(count / total_sequences)
    return {
        'action_histogram': dict(sorted(hist.items())),
        'hold_ratio': float(np.mean(hold_flags)) if hold_flags else 0.0,
        'update_rate': float(1.0 - np.mean(hold_flags)) if hold_flags else 0.0,
        'switch_rate': float(np.mean(switch_flags)) if switch_flags else 0.0,
        'avg_yaw_change_deg': float(np.mean(yaw_change_vals)) if yaw_change_vals else 0.0,
        'dominant_first_three_prefix': dominant_prefix,
        'dominant_first_three_prefix_rate': dominant_rate,
        'first_three_prefix_histogram': dict(sorted(prefix_hist.items())),
        'initial_yaw_hist': {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in initial_yaw_degs).items())},
    }


def compute_oracle_rollout_metrics(file_payload, yaw_schedule_rad, candidate_yaws_rad):
    teacher_yaw = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
    duration = np.asarray(file_payload['duration_frames'], dtype=np.float32)
    yaw_schedule_rad = np.asarray(yaw_schedule_rad, dtype=np.float32)
    weight_sum = float(np.clip(np.sum(duration), EPS, None))
    align = np.asarray([1.0 - (angular_distance_rad(y, t) / math.pi) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)
    mae = np.asarray([abs(math.degrees(angular_distance_rad(y, t))) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)
    static_align = []
    for yaw_rad in np.asarray(candidate_yaws_rad, dtype=np.float32).tolist():
        arr = np.asarray([1.0 - (angular_distance_rad(yaw_rad, t) / math.pi) for t in teacher_yaw], dtype=np.float32)
        static_align.append(float(np.sum(duration * arr) / weight_sum))
    best_static = float(max(static_align)) if static_align else 0.0
    return {
        'mean_oracle_alignment': float(np.sum(duration * align) / weight_sum),
        'mean_target_yaw_mae_deg': float(np.sum(duration * mae) / weight_sum),
        'best_static_oracle_alignment': best_static,
        'static_advantage': float((np.sum(duration * align) / weight_sum) - best_static),
    }


def action_name_from_action_id(action_id, action_names):
    return str(action_names[int(action_id)])


def write_schedule_rollout_csv(
    sim_payload,
    file_ids,
    rollout_dir,
    yaw_schedule_by_file,
    action_names_by_file,
    initial_yaw_degs,
    oracle_mode='dual_teacher',
):
    ensure_dir(rollout_dir)
    meta = sim_payload['meta']
    candidate_yaws_rad = np.asarray(meta['task640_prev_yaw_rad'], dtype=np.float32)
    action_name_sequences = []
    yaw_sequences = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    initial_list = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        yaw_schedule = np.asarray(yaw_schedule_by_file[file_id], dtype=np.float32)
        action_names = list(action_names_by_file[file_id])
        initial_yaw_deg = float(initial_yaw_degs[file_id])
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                yaw_rad = float(yaw_schedule[local_idx])
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{float(initial_yaw_deg):.3f}',
                    f'{float(yaw_rad):.6f}',
                    f'{float(math.degrees(yaw_rad)):.3f}',
                    int(round(float(math.degrees(yaw_rad)))),
                    str(oracle_mode),
                    int(meta.get('update_frames', 1)),
                    0.0,
                ])
        action_name_sequences.append(action_names)
        yaw_sequences.append(yaw_schedule)
        initial_list.append(float(initial_yaw_deg))
        metric = compute_oracle_rollout_metrics(file_payload, yaw_schedule, candidate_yaws_rad)
        oracle_align_vals.append(float(metric['mean_oracle_alignment']))
        oracle_mae_vals.append(float(metric['mean_target_yaw_mae_deg']))
        static_adv_vals.append(float(metric['static_advantage']))
    stats = action_name_sequence_stats(action_name_sequences, yaw_sequences, initial_list)
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['static_advantage'] = mean_or_zero(static_adv_vals)
    return stats


def dual_teacher_rollout(
    sim_payload,
    teacher_payload,
    file_ids,
    gate_adv_threshold,
    initial_yaw_mode,
    initial_yaw_choices_deg,
    seed,
    split_name,
):
    meta = sim_payload['meta']
    action_yaw_rad = np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32)
    action_names = list(meta['task640_action_names'])
    yaw_schedule_by_file = {}
    action_names_by_file = {}
    initial_yaw_degs = {}
    stats_rows = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        teacher_file = teacher_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        file_yaw = []
        file_actions = []
        file_gate_scores = []
        for seg_idx in range(int(np.asarray(file_payload['segment_idx']).shape[0])):
            prev_idx = int(nearest_prev_idx(file_payload['task640_prev_yaw_rad'], current_yaw))
            gate_score = float(np.asarray(teacher_file['gate_switch_advantage'], dtype=np.float32)[seg_idx, prev_idx])
            selector_action_id = int(np.asarray(teacher_file['selector_top1_action_id'], dtype=np.int64)[seg_idx, prev_idx])
            silence_hold = int(np.asarray(teacher_file['teacher_is_silence_hold'], dtype=np.int64)[seg_idx])
            proposal_changes = int(action_to_prev_idx_map(meta, np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32))[selector_action_id] != int(prev_idx))
            action_id = 0
            if silence_hold == 0 and proposal_changes == 1 and gate_score >= float(gate_adv_threshold):
                action_id = int(selector_action_id)
                current_yaw = float(action_yaw_rad[action_id])
            file_yaw.append(float(current_yaw))
            file_actions.append(action_name_from_action_id(action_id, action_names))
            file_gate_scores.append(float(gate_score))
            stats_rows.append({
                'file_id': str(file_id),
                'segment_idx': int(file_payload['segment_idx'][seg_idx]),
                'prev_idx': int(prev_idx),
                'gate_score': float(gate_score),
                'chosen_action_id': int(action_id),
                'chosen_action': action_name_from_action_id(action_id, action_names),
                'selector_action_id': int(selector_action_id),
                'selector_action': action_name_from_action_id(selector_action_id, action_names),
                'proposal_changes_yaw': int(proposal_changes),
                'silence_hold': int(silence_hold),
            })
        yaw_schedule_by_file[file_id] = np.asarray(file_yaw, dtype=np.float32)
        action_names_by_file[file_id] = list(file_actions)
        initial_yaw_degs[file_id] = float(initial_yaw_deg)
    return yaw_schedule_by_file, action_names_by_file, initial_yaw_degs, stats_rows


def fixed_yaw0_rollout(sim_payload, file_ids, initial_yaw_mode, initial_yaw_choices_deg, seed, split_name):
    yaw_schedule_by_file = {}
    action_names_by_file = {}
    initial_yaw_degs = {}
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        nseg = int(np.asarray(file_payload['segment_idx']).shape[0])
        yaw_schedule_by_file[file_id] = np.zeros((nseg,), dtype=np.float32)
        action_names_by_file[file_id] = ['hold'] * nseg
        initial_yaw_degs[file_id] = float(initial_yaw_deg)
    return yaw_schedule_by_file, action_names_by_file, initial_yaw_degs


def strong_teacher_schedule_rollout(sim_payload, file_ids, initial_yaw_mode, initial_yaw_choices_deg, seed, split_name):
    yaw_schedule_by_file = {}
    action_names_by_file = {}
    initial_yaw_degs = {}
    action_name_by_deg = {
        round(-90.0, 6): 'yaw_m90',
        round(-60.0, 6): 'yaw_m60',
        round(-30.0, 6): 'yaw_m30',
        round(0.0, 6): 'yaw_0',
        round(30.0, 6): 'yaw_p30',
        round(60.0, 6): 'yaw_p60',
        round(90.0, 6): 'yaw_p90',
    }
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        yaw = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
        labels = []
        prev = math.radians(float(initial_yaw_deg))
        for yaw_rad in yaw.tolist():
            if abs(math.degrees(angular_distance_rad(prev, yaw_rad))) < 1e-5:
                labels.append('hold')
            else:
                yaw_deg = round(float(math.degrees(float(yaw_rad))), 6)
                labels.append(action_name_by_deg.get(yaw_deg, 'yaw_{:+.1f}'.format(float(math.degrees(float(yaw_rad))))))
            prev = float(yaw_rad)
        yaw_schedule_by_file[file_id] = yaw.astype(np.float32, copy=False)
        action_names_by_file[file_id] = labels
        initial_yaw_degs[file_id] = float(initial_yaw_deg)
    return yaw_schedule_by_file, action_names_by_file, initial_yaw_degs


def write_stats_rows_csv(rows, path):
    ensure_dir(os.path.dirname(path))
    if not rows:
        with open(path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['empty'])
        return
    keys = list(rows[0].keys())
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_dual_teacher_eval(args):
    sim_payload = load_simulator(args.simulator_path)
    teacher_payload = torch.load(args.teacher_path, map_location='cpu', weights_only=False)
    run_mode = infer_run_mode(sim_payload.get('subset_tag', 'smallval8'))
    split_name = 'smallval' if run_mode == 'smallval' else 'smoke'
    file_ids = list(sim_payload.get('val_file_ids', []))
    threshold_values = parse_csv_floats(args.gate_adv_thresholds)
    if not threshold_values:
        threshold_values = [float(teacher_payload.get('gate_adv_threshold', 0.002))]

    threshold_rows = []
    best_pick = None
    for threshold in threshold_values:
        yaw_by_file, action_by_file, initial_map, _ = dual_teacher_rollout(
            sim_payload,
            teacher_payload,
            file_ids,
            gate_adv_threshold=float(threshold),
            initial_yaw_mode=args.initial_yaw_mode,
            initial_yaw_choices_deg=tuple(parse_csv_floats(args.initial_yaw_choices_deg)),
            seed=args.seed,
            split_name=split_name,
        )
        tmp_dir = os.path.join(args.eval_root, '_threshold_scan', 'thr_{:.6f}'.format(float(threshold)))
        stats = write_schedule_rollout_csv(
            sim_payload,
            file_ids,
            tmp_dir,
            yaw_by_file,
            action_by_file,
            initial_map,
            oracle_mode='dual_oracle_teacher',
        )
        row = {
            'gate_adv_threshold': float(threshold),
            'mean_oracle_alignment': float(stats['mean_oracle_alignment']),
            'mean_target_yaw_mae_deg': float(stats['mean_target_yaw_mae_deg']),
            'static_advantage': float(stats['static_advantage']),
            'hold_ratio': float(stats['hold_ratio']),
            'update_rate': float(stats['update_rate']),
            'switch_rate': float(stats['switch_rate']),
            'avg_yaw_change_deg': float(stats['avg_yaw_change_deg']),
            'dominant_first_three_prefix': stats['dominant_first_three_prefix'],
            'dominant_first_three_prefix_rate': float(stats['dominant_first_three_prefix_rate']),
        }
        threshold_rows.append(row)
        key = (float(row['static_advantage']), float(row['mean_oracle_alignment']), -float(row['hold_ratio']))
        if best_pick is None or key > best_pick[0]:
            best_pick = (key, float(threshold), row)

    selected_threshold = float(best_pick[1])
    dual_rollout_dir = os.path.join(args.eval_root, split_name, 'dual_teacher_rollouts')
    fixed_rollout_dir = os.path.join(args.eval_root, split_name, 'fixed_yaw0_rollouts')
    strong_rollout_dir = os.path.join(args.eval_root, split_name, 'strong_teacher_rollouts')
    feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')

    dual_yaw, dual_actions, dual_initial, dual_rows = dual_teacher_rollout(
        sim_payload,
        teacher_payload,
        file_ids,
        gate_adv_threshold=selected_threshold,
        initial_yaw_mode=args.initial_yaw_mode,
        initial_yaw_choices_deg=tuple(parse_csv_floats(args.initial_yaw_choices_deg)),
        seed=args.seed,
        split_name=split_name,
    )
    dual_stats = write_schedule_rollout_csv(sim_payload, file_ids, dual_rollout_dir, dual_yaw, dual_actions, dual_initial, oracle_mode='dual_oracle_teacher')
    write_stats_rows_csv(dual_rows, os.path.join(args.eval_root, split_name, 'dual_teacher_steps.csv'))

    fixed_yaw, fixed_actions, fixed_initial = fixed_yaw0_rollout(
        sim_payload,
        file_ids,
        initial_yaw_mode=args.initial_yaw_mode,
        initial_yaw_choices_deg=tuple(parse_csv_floats(args.initial_yaw_choices_deg)),
        seed=args.seed,
        split_name=split_name,
    )
    fixed_stats = write_schedule_rollout_csv(sim_payload, file_ids, fixed_rollout_dir, fixed_yaw, fixed_actions, fixed_initial, oracle_mode='fixed_yaw0')

    strong_yaw, strong_actions, strong_initial = strong_teacher_schedule_rollout(
        sim_payload,
        file_ids,
        initial_yaw_mode=args.initial_yaw_mode,
        initial_yaw_choices_deg=tuple(parse_csv_floats(args.initial_yaw_choices_deg)),
        seed=args.seed,
        split_name=split_name,
    )
    strong_stats = write_schedule_rollout_csv(sim_payload, file_ids, strong_rollout_dir, strong_yaw, strong_actions, strong_initial, oracle_mode='strong_teacher')

    device = pick_device(args.device)
    dual_induced = evaluate_induced_seld_local(
        rollout_dir=dual_rollout_dir,
        evaluator_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=device,
        subset_file_ids=file_ids,
        subset_tag=sim_payload.get('subset_tag', split_name),
        oracle_suffix_tag='task850_dual_oracle_teacher',
        induced_output_dir=os.path.join(args.eval_root, split_name, 'dual_teacher_induced'),
        feat_label_root=feat_cache_root,
    )
    fixed_induced = evaluate_induced_seld_local(
        rollout_dir=fixed_rollout_dir,
        evaluator_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=device,
        subset_file_ids=file_ids,
        subset_tag=sim_payload.get('subset_tag', split_name),
        oracle_suffix_tag='task850_fixed_yaw0',
        induced_output_dir=os.path.join(args.eval_root, split_name, 'fixed_yaw0_induced'),
        feat_label_root=feat_cache_root,
    )
    strong_induced = evaluate_induced_seld_local(
        rollout_dir=strong_rollout_dir,
        evaluator_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device=device,
        subset_file_ids=file_ids,
        subset_tag=sim_payload.get('subset_tag', split_name),
        oracle_suffix_tag='task850_strong_teacher',
        induced_output_dir=os.path.join(args.eval_root, split_name, 'strong_teacher_induced'),
        feat_label_root=feat_cache_root,
    )

    defaults = task800_default_paths(split_name, args.teacher_task_id)
    ref_rows = []
    for name, path_key in [('task640v2_both', 'task640v2_ref'), ('task702_best', 'task702_ref')]:
        ref = read_ref_summary(defaults[path_key])
        if ref is not None:
            ref_rows.append({
                'policy_name': name,
                'rl_seld': float(ref.get('SELD_score', ref.get('SELD', float('nan')))),
            })

    comparison_rows = [
        {
            'policy_name': 'dual_oracle_teacher',
            'rl_seld': float(dual_induced['SELD']),
            'oracle_alignment': float(dual_stats['mean_oracle_alignment']),
            'target_yaw_mae_deg': float(dual_stats['mean_target_yaw_mae_deg']),
            'static_advantage': float(dual_stats['static_advantage']),
            'hold_ratio': float(dual_stats['hold_ratio']),
            'update_rate': float(dual_stats['update_rate']),
        },
        {
            'policy_name': 'strong_teacher_schedule',
            'rl_seld': float(strong_induced['SELD']),
            'oracle_alignment': float(strong_stats['mean_oracle_alignment']),
            'target_yaw_mae_deg': float(strong_stats['mean_target_yaw_mae_deg']),
            'static_advantage': float(strong_stats['static_advantage']),
            'hold_ratio': float(strong_stats['hold_ratio']),
            'update_rate': float(strong_stats['update_rate']),
        },
        {
            'policy_name': 'fixed_yaw0',
            'rl_seld': float(fixed_induced['SELD']),
            'oracle_alignment': float(fixed_stats['mean_oracle_alignment']),
            'target_yaw_mae_deg': float(fixed_stats['mean_target_yaw_mae_deg']),
            'static_advantage': float(fixed_stats['static_advantage']),
            'hold_ratio': float(fixed_stats['hold_ratio']),
            'update_rate': float(fixed_stats['update_rate']),
        },
    ] + ref_rows

    summary = {
        'task': 'task850_dual_oracle_teacher_eval',
        'teacher_path': str(args.teacher_path),
        'teacher_version': str(teacher_payload.get('teacher_version', 'v2')),
        'simulator_path': str(args.simulator_path),
        'teacher_task_id': str(args.teacher_task_id),
        'subset_tag': str(sim_payload.get('subset_tag', split_name)),
        'split_name': str(split_name),
        'selected_gate_adv_threshold': float(selected_threshold),
        'threshold_scan': threshold_rows,
        'rollout_stats': {
            'dual_oracle_teacher': dual_stats,
            'strong_teacher_schedule': strong_stats,
            'fixed_yaw0': fixed_stats,
        },
        'induced_seld': {
            'dual_oracle_teacher': dual_induced,
            'strong_teacher_schedule': strong_induced,
            'fixed_yaw0': fixed_induced,
        },
        'comparison_rows': comparison_rows,
    }

    ensure_dir(args.eval_root)
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2, ensure_ascii=False)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task850 Dual Oracle Teacher Eval\n\n')
        f.write('- simulator_path: `{}`\n'.format(args.simulator_path))
        f.write('- teacher_path: `{}`\n'.format(args.teacher_path))
        f.write('- split_name: `{}`\n'.format(split_name))
        f.write('- selected_gate_adv_threshold: `{:.6f}`\n'.format(selected_threshold))
        f.write('\n## Comparison\n\n')
        for row in comparison_rows:
            f.write('- `{}`: SELD=`{:.6f}`'.format(row['policy_name'], float(row['rl_seld'])))
            if 'oracle_alignment' in row:
                f.write(', oracle_alignment=`{:.6f}`'.format(float(row['oracle_alignment'])))
                f.write(', target_yaw_mae_deg=`{:.3f}`'.format(float(row['target_yaw_mae_deg'])))
                f.write(', static_advantage=`{:.6f}`'.format(float(row['static_advantage'])))
                f.write(', hold_ratio=`{:.6f}`'.format(float(row['hold_ratio'])))
                f.write(', update_rate=`{:.6f}`'.format(float(row['update_rate'])))
            f.write('\n')
        f.write('\n## Threshold Scan\n\n')
        for row in threshold_rows:
            f.write('- thr=`{:.6f}`: static_adv=`{:.6f}`, oracle_align=`{:.6f}`, hold_ratio=`{:.6f}`, update_rate=`{:.6f}`, prefix=`{}`\n'.format(
                float(row['gate_adv_threshold']),
                float(row['static_advantage']),
                float(row['mean_oracle_alignment']),
                float(row['hold_ratio']),
                float(row['update_rate']),
                row['dominant_first_three_prefix'],
            ))
    print(json.dumps({
        'summary_json': args.summary_json,
        'selected_gate_adv_threshold': float(selected_threshold),
        'dual_teacher_seld': float(dual_induced['SELD']),
        'strong_teacher_seld': float(strong_induced['SELD']),
        'fixed_yaw0_seld': float(fixed_induced['SELD']),
    }, indent=2))


def parse_csv_floats(text):
    return [float(x) for x in str(text or '').split(',') if str(x).strip()]


def build_parser():
    parser = argparse.ArgumentParser(description='Build and evaluate task850 dual oracle teachers from task650 strongabs simulators.')
    sub = parser.add_subparsers(dest='command', required=True)

    build_p = sub.add_parser('build')
    build_p.add_argument('--simulator-path', required=True)
    build_p.add_argument('--output-path', required=True)
    build_p.add_argument('--summary-json', required=True)
    build_p.add_argument('--summary-md', required=True)
    build_p.add_argument('--selector-temperature', type=float, default=0.35)
    build_p.add_argument('--gate-adv-threshold', type=float, default=0.002)
    build_p.add_argument('--gate-margin-threshold', type=float, default=0.0)
    build_p.add_argument('--teacher-version', default='v2', choices=['v2', 'v3'])
    build_p.add_argument('--discount', type=float, default=0.85)
    build_p.add_argument('--switch-cost', type=float, default=0.0)
    build_p.add_argument('--yaw-change-penalty', type=float, default=0.0)
    build_p.add_argument('--persistence-horizon', type=int, default=3)
    build_p.add_argument('--persistence-discount', type=float, default=0.7)

    eval_p = sub.add_parser('eval')
    eval_p.add_argument('--simulator-path', required=True)
    eval_p.add_argument('--teacher-path', required=True)
    eval_p.add_argument('--teacher-task-id', default='612')
    eval_p.add_argument('--evaluator-job-id', default='oracle612')
    eval_p.add_argument('--device', default='auto')
    eval_p.add_argument('--eval-root', required=True)
    eval_p.add_argument('--summary-json', required=True)
    eval_p.add_argument('--summary-md', required=True)
    eval_p.add_argument('--seed', type=int, default=7)
    eval_p.add_argument('--initial-yaw-mode', default='fixed')
    eval_p.add_argument('--initial-yaw-choices-deg', default='0')
    eval_p.add_argument('--gate-adv-thresholds', default='0.0,0.0005,0.001,0.002,0.005,0.01')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == 'build':
        sim_payload = load_simulator(args.simulator_path)
        sim_payload['simulator_path'] = args.simulator_path
        teacher_payload = build_dual_teacher_payload(
            sim_payload,
            selector_temperature=float(args.selector_temperature),
            gate_adv_threshold=float(args.gate_adv_threshold),
            gate_margin_threshold=float(args.gate_margin_threshold),
            teacher_version=str(args.teacher_version),
            discount=float(args.discount),
            switch_cost=float(args.switch_cost),
            yaw_change_penalty=float(args.yaw_change_penalty),
            persistence_horizon=int(args.persistence_horizon),
            persistence_discount=float(args.persistence_discount),
        )
        save_dual_teacher_payload(teacher_payload, args.output_path, args.summary_json, args.summary_md)
        print(json.dumps({
            'output_path': args.output_path,
            'teacher_version': str(args.teacher_version),
            'summary_json': args.summary_json,
            'gate_adv_threshold': float(args.gate_adv_threshold),
            'selector_temperature': float(args.selector_temperature),
            'discount': float(args.discount),
            'switch_cost': float(args.switch_cost),
            'yaw_change_penalty': float(args.yaw_change_penalty),
            'persistence_horizon': int(args.persistence_horizon),
            'persistence_discount': float(args.persistence_discount),
        }, indent=2))
        return
    summarize_dual_teacher_eval(args)


if __name__ == '__main__':
    main()
