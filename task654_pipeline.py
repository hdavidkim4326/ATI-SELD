#!/usr/bin/env python3
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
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


VARIANT_CONFIGS = {
    'short_horizon_base': {
        'description': 'Task651 short-horizon reward 그대로 사용한다.',
        'action_scales': {},
        'success_action_weights': {},
        'confidence_gate': None,
        'positive_filter_only': True,
    },
    'action_conditional': {
        'description': 'yaw_m30 / yaw_p30 base action은 false positive가 많아서 positive hold reward를 절반만 남긴다.',
        'action_scales': {
            ACTION_IDS['yaw_m30']: 0.5,
            ACTION_IDS['yaw_p30']: 0.5,
        },
        'success_action_weights': {},
        'confidence_gate': None,
        'positive_filter_only': True,
    },
    'action_plus_confidence': {
        'description': 'action suppression에 더해 작은 top1_hold_margin + 15~45도 geometry만 full confidence로 남긴다.',
        'action_scales': {
            ACTION_IDS['yaw_m30']: 0.5,
            ACTION_IDS['yaw_p30']: 0.5,
        },
        'success_action_weights': {},
        'confidence_gate': {
            'margin_keep': 0.005,
            'margin_soft': 0.01,
            'margin_soft_scale': 0.5,
            'margin_far_scale': 0.0,
            'dist_good_low': 15.0,
            'dist_good_high': 45.0,
            'dist_soft_high': 60.0,
            'dist_near_scale': 0.5,
            'dist_soft_scale': 0.5,
            'dist_far_scale': 0.0,
            'ambiguity_min': None,
            'ambiguity_low_scale': 1.0,
        },
        'positive_filter_only': True,
    },
    'success_aware_full': {
        'description': 'success-like action군과 15~45도/low-margin 구간만 상대적으로 남기고 나머지는 강하게 downweight한다.',
        'action_scales': {
            ACTION_IDS['yaw_m30']: 0.25,
            ACTION_IDS['yaw_p30']: 0.25,
        },
        'success_action_weights': {
            ACTION_IDS['yaw_m90']: 1.0,
            ACTION_IDS['yaw_p90']: 1.0,
            ACTION_IDS['yaw_p60']: 0.85,
            ACTION_IDS['yaw_m60']: 0.75,
            ACTION_IDS['yaw_0']: 0.5,
            ACTION_IDS['yaw_m30']: 0.25,
            ACTION_IDS['yaw_p30']: 0.25,
        },
        'confidence_gate': {
            'margin_keep': 0.005,
            'margin_soft': 0.01,
            'margin_soft_scale': 0.5,
            'margin_far_scale': 0.0,
            'dist_good_low': 15.0,
            'dist_good_high': 45.0,
            'dist_soft_high': 75.0,
            'dist_near_scale': 0.5,
            'dist_soft_scale': 0.25,
            'dist_far_scale': 0.0,
            'ambiguity_min': 1.005,
            'ambiguity_low_scale': 0.5,
        },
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


def action_name(action_id):
    action_id = int(action_id)
    if 0 <= action_id < len(ACTION_NAMES):
        return ACTION_NAMES[action_id]
    return f'action_{action_id}'


def bucketize(value, edges):
    value = float(value)
    for lo, hi, label in edges:
        if value >= lo and value < hi:
            return label
    return edges[-1][2]


def take_state_value(array_like, seg_idx, prev_idx):
    arr = np.asarray(array_like)
    if arr.ndim == 1:
        return float(arr[seg_idx])
    if arr.ndim >= 2:
        return float(arr[seg_idx, prev_idx])
    return float(arr.item())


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


def success_action_weight(base_action, config):
    return float(config.get('success_action_weights', {}).get(int(base_action), 1.0))


def action_scale(base_action, config):
    return float(config.get('action_scales', {}).get(int(base_action), 1.0))


def confidence_gate_terms(top1_hold_margin, prev_vs_base_yaw_dist_deg, ambiguity, config):
    gate = config.get('confidence_gate')
    if gate is None:
        return {
            'confidence_scale': 1.0,
            'margin_scale': 1.0,
            'distance_scale': 1.0,
            'ambiguity_scale': 1.0,
        }

    margin = float(top1_hold_margin)
    distance = float(prev_vs_base_yaw_dist_deg)
    ambiguity = float(ambiguity)

    if margin < float(gate['margin_keep']):
        margin_scale = 1.0
    elif margin < float(gate['margin_soft']):
        margin_scale = float(gate['margin_soft_scale'])
    else:
        margin_scale = float(gate['margin_far_scale'])

    if distance < float(gate['dist_good_low']):
        distance_scale = float(gate['dist_near_scale'])
    elif distance <= float(gate['dist_good_high']):
        distance_scale = 1.0
    elif distance <= float(gate['dist_soft_high']):
        distance_scale = float(gate['dist_soft_scale'])
    else:
        distance_scale = float(gate['dist_far_scale'])

    ambiguity_min = gate.get('ambiguity_min')
    if ambiguity_min is None:
        ambiguity_scale = 1.0
    else:
        ambiguity_scale = 1.0 if ambiguity >= float(ambiguity_min) else float(gate['ambiguity_low_scale'])

    return {
        'confidence_scale': float(margin_scale * distance_scale * ambiguity_scale),
        'margin_scale': float(margin_scale),
        'distance_scale': float(distance_scale),
        'ambiguity_scale': float(ambiguity_scale),
    }


def redesign_hold_gain_terms(raw_hold_gain, base_action, prev_vs_base_yaw_dist_deg, top1_hold_margin, ambiguity, config):
    gain = float(raw_hold_gain)
    action_factor = action_scale(base_action, config)
    success_weight = success_action_weight(base_action, config)
    conf = confidence_gate_terms(top1_hold_margin, prev_vs_base_yaw_dist_deg, ambiguity, config)
    combined_scale = float(action_factor * success_weight * conf['confidence_scale'])
    redesigned = gain
    if not (config.get('positive_filter_only', True) and gain <= 0.0):
        redesigned = min(gain * combined_scale, gain)
    action_penalty = max(gain - gain * action_factor, 0.0) if gain > 0.0 else 0.0
    return {
        'redesigned_gain': float(redesigned),
        'success_aware_weight': float(success_weight),
        'action_scale': float(action_factor),
        'action_penalty': float(action_penalty),
        'confidence_gate_scale': float(conf['confidence_scale']),
        'margin_scale': float(conf['margin_scale']),
        'distance_scale': float(conf['distance_scale']),
        'ambiguity_scale': float(conf['ambiguity_scale']),
        'combined_scale': float(combined_scale),
    }


def compute_redesigned_tables(file_payload, meta, short_tables, switch_cost, horizon, gamma, config):
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    utility_table = np.asarray(file_payload['task640_action_utilities_raw'], dtype=np.float32)
    prev_yaw_candidates_deg = np.asarray(file_payload['task640_prev_yaw_deg'], dtype=np.float32)
    top1_hold_margin_table = np.asarray(file_payload['task640_teacher_top1_hold_margin'], dtype=np.float32)
    ambiguity_table = np.asarray(file_payload['ambiguity'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    action_meta = action_meta_from_dataset(meta)
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    base_action_table = np.asarray(short_tables['base_action_table'], dtype=np.int64)

    local_hold_gain = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    redesigned_local_gain = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    positive_mask = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    filtered_positive_mask = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int64)
    prev_vs_base_yaw_dist_deg = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    success_aware_weight = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    action_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    action_penalty_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    confidence_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    margin_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    distance_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    ambiguity_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)
    combined_scale_table = np.ones((nb_segments, nb_prev, nb_actions), dtype=np.float32)

    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            prev_yaw_deg = float(prev_yaw_candidates_deg[prev_idx])
            margin = take_state_value(top1_hold_margin_table, seg_idx, prev_idx)
            ambiguity = take_state_value(ambiguity_table, seg_idx, prev_idx)
            utility = utility_table[seg_idx, prev_idx]
            for prev_action_id in range(nb_actions):
                base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                raw_gain = float(utility[0] - utility[base_action])
                if base_action == 0:
                    base_yaw_deg = prev_yaw_deg
                else:
                    base_yaw_deg = float(action_meta['yaw_deg'][int(base_action)])
                yaw_dist = abs(((base_yaw_deg - prev_yaw_deg + 180.0) % 360.0) - 180.0)
                term_payload = redesign_hold_gain_terms(raw_gain, base_action, yaw_dist, margin, ambiguity, config)
                redesigned_gain = float(term_payload['redesigned_gain'])
                local_hold_gain[seg_idx, prev_idx, prev_action_id] = raw_gain
                redesigned_local_gain[seg_idx, prev_idx, prev_action_id] = redesigned_gain
                positive_mask[seg_idx, prev_idx, prev_action_id] = int(raw_gain > 0.0)
                filtered_positive_mask[seg_idx, prev_idx, prev_action_id] = int(redesigned_gain > 0.0)
                prev_vs_base_yaw_dist_deg[seg_idx, prev_idx, prev_action_id] = yaw_dist
                success_aware_weight[seg_idx, prev_idx, prev_action_id] = float(term_payload['success_aware_weight'])
                action_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['action_scale'])
                action_penalty_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['action_penalty'])
                confidence_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['confidence_gate_scale'])
                margin_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['margin_scale'])
                distance_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['distance_scale'])
                ambiguity_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['ambiguity_scale'])
                combined_scale_table[seg_idx, prev_idx, prev_action_id] = float(term_payload['combined_scale'])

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
        'success_aware_weight': success_aware_weight,
        'action_scale_table': action_scale_table,
        'action_penalty_table': action_penalty_table,
        'confidence_scale_table': confidence_scale_table,
        'margin_scale_table': margin_scale_table,
        'distance_scale_table': distance_scale_table,
        'ambiguity_scale_table': ambiguity_scale_table,
        'combined_scale_table': combined_scale_table,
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
    prone_short_pos = []
    prone_red_pos = []
    success_like_short_pos = []
    success_like_red_pos = []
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
            'success_aware_weight': redesigned_tables['success_aware_weight'],
            'action_scale_table': redesigned_tables['action_scale_table'],
            'action_penalty_table': redesigned_tables['action_penalty_table'],
            'confidence_scale_table': redesigned_tables['confidence_scale_table'],
            'margin_scale_table': redesigned_tables['margin_scale_table'],
            'distance_scale_table': redesigned_tables['distance_scale_table'],
            'ambiguity_scale_table': redesigned_tables['ambiguity_scale_table'],
            'combined_scale_table': redesigned_tables['combined_scale_table'],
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

        base_actions = np.asarray(short_tables['base_action_table'], dtype=np.int64)
        yaw_dist = np.asarray(redesigned_tables['prev_vs_base_yaw_dist_deg'], dtype=np.float32)
        margins = np.asarray(file_payload['task640_teacher_top1_hold_margin'], dtype=np.float32)
        margins = np.repeat(margins[:, :, None], base_actions.shape[-1], axis=2)
        prone_mask = np.isin(base_actions, [ACTION_IDS['yaw_m30'], ACTION_IDS['yaw_p30']]) | (yaw_dist > 45.0)
        success_like_mask = (
            np.isin(base_actions, [ACTION_IDS['yaw_m90'], ACTION_IDS['yaw_p90'], ACTION_IDS['yaw_p60']])
            & (yaw_dist >= 15.0)
            & (yaw_dist <= 45.0)
            & (margins < 0.01)
        )
        if np.any(prone_mask):
            prone_short_pos.append(float(np.mean(short_adv[prone_mask] > 0.0)))
            prone_red_pos.append(float(np.mean(redesigned_adv[prone_mask] > 0.0)))
        if np.any(success_like_mask):
            success_like_short_pos.append(float(np.mean(short_adv[success_like_mask] > 0.0)))
            success_like_red_pos.append(float(np.mean(redesigned_adv[success_like_mask] > 0.0)))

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
        'task': 'task654',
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
        'task': 'task654',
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
            'redesigned': 'task651 backbone with success-aware weighting + action-conditional suppression + confidence-gated filtering applied to positive hold gains only',
        },
        'positive_ratio': {
            'one_step': float(np.mean(one_step_adv_all > 0.0)) if one_step_adv_all.size else 0.0,
            'short_horizon': float(np.mean(short_adv_all > 0.0)) if short_adv_all.size else 0.0,
            'redesigned': float(np.mean(redesigned_adv_all > 0.0)) if redesigned_adv_all.size else 0.0,
        },
        'subset_suppression': {
            'false_positive_prone_short_positive_ratio': float(np.mean(prone_short_pos)) if prone_short_pos else 0.0,
            'false_positive_prone_redesigned_positive_ratio': float(np.mean(prone_red_pos)) if prone_red_pos else 0.0,
            'success_like_short_positive_ratio': float(np.mean(success_like_short_pos)) if success_like_short_pos else 0.0,
            'success_like_redesigned_positive_ratio': float(np.mean(success_like_red_pos)) if success_like_red_pos else 0.0,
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
        fid.write('# Task654 Reward Cache\n\n')
        fid.write(f'- variant: `{args.variant}`\n')
        fid.write(f'- description: {config["description"]}\n')
        fid.write(f'- subset_tag: `{subset_info["tag"]}`\n')
        fid.write(f'- switch_cost: `{float(args.switch_cost):.6f}`\n')
        fid.write(f'- horizon: `{int(args.horizon)}`\n')
        fid.write(f'- gamma: `{float(args.gamma):.4f}`\n')
        fid.write(f'- one_step_positive_ratio: `{summary["positive_ratio"]["one_step"]:.6f}`\n')
        fid.write(f'- short_horizon_positive_ratio: `{summary["positive_ratio"]["short_horizon"]:.6f}`\n')
        fid.write(f'- redesigned_positive_ratio: `{summary["positive_ratio"]["redesigned"]:.6f}`\n')
        fid.write(f'- false_positive_prone_short_positive_ratio: `{summary["subset_suppression"]["false_positive_prone_short_positive_ratio"]:.6f}`\n')
        fid.write(f'- false_positive_prone_redesigned_positive_ratio: `{summary["subset_suppression"]["false_positive_prone_redesigned_positive_ratio"]:.6f}`\n')
        fid.write(f'- success_like_short_positive_ratio: `{summary["subset_suppression"]["success_like_short_positive_ratio"]:.6f}`\n')
        fid.write(f'- success_like_redesigned_positive_ratio: `{summary["subset_suppression"]["success_like_redesigned_positive_ratio"]:.6f}`\n')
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
    planner_bundle_by_file = {}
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
        planner_bundle_by_file[file_id] = (planner_bundle, base_bundle)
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
        oracle_suffix_tag=f'task654_planner_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}',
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
        oracle_suffix_tag=f'task654_base_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}',
        force_rebuild=True,
    )
    planner_imitation = summarize_rollouts(planner_results, meta)
    base_imitation = summarize_rollouts(base_results, meta)

    file_level_rows = []
    planner_file_eval_root = os.path.join(output_root, f'{label}_planner_file_eval')
    base_file_eval_root = os.path.join(output_root, f'{label}_base_file_eval')
    for file_id in file_ids:
        planner_bundle, base_bundle = planner_bundle_by_file[file_id]
        planner_file_induced = per_file_induced_seld(
            planner_rollout_dir,
            planner_file_eval_root,
            file_id,
            teacher_task_id,
            evaluator_job_id,
            subset_tag=f'{cache_payload["subset_tag"]}_{label}_{file_id}_planner',
            oracle_suffix_tag=f'task654_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}_{file_id}_planner',
        )
        base_file_induced = per_file_induced_seld(
            base_rollout_dir,
            base_file_eval_root,
            file_id,
            teacher_task_id,
            evaluator_job_id,
            subset_tag=f'{cache_payload["subset_tag"]}_{label}_{file_id}_base',
            oracle_suffix_tag=f'task654_{cache_payload["variant"]}_{cache_payload["subset_tag"]}_{label}_{file_id}_base',
        )
        planner_rows = planner_bundle.result.rows
        base_actions_overridden = [
            row['base_action'] for row in planner_rows if row['residual_action'] == 'OVERRIDE_HOLD' and row['base_action_id'] != 0
        ]
        dominant_overridden_action = Counter(base_actions_overridden).most_common(1)[0][0] if base_actions_overridden else ''
        file_level_rows.append({
            'split': split_name,
            'label': label,
            'file_id': file_id,
            'planner_gain_over_base': float(planner_bundle.total_gain),
            'planner_hold_ratio': float(np.mean([row['chosen_action_id'] == 0 for row in planner_rows])) if planner_rows else 0.0,
            'planner_override_rate': float(planner_bundle.override_rate),
            'planner_switch_rate': float(np.mean([
                planner_rows[idx]['chosen_action_id'] != planner_rows[idx - 1]['chosen_action_id']
                for idx in range(1, len(planner_rows))
            ])) if len(planner_rows) > 1 else 0.0,
            'planner_final_abs_yaw_mae': float(np.mean([abs(row['yaw_deg'] - row['target_yaw_deg']) for row in planner_rows])) if planner_rows else float('nan'),
            'base_final_abs_yaw_mae': float(np.mean([abs(row['yaw_deg'] - row['target_yaw_deg']) for row in base_bundle.result.rows])) if base_bundle.result.rows else float('nan'),
            'planner_seld': float(planner_file_induced['SELD']),
            'base_seld': float(base_file_induced['SELD']),
            'delta_seld': float(planner_file_induced['SELD'] - base_file_induced['SELD']),
            'dominant_overridden_action': dominant_overridden_action,
            'planner_file_success': int(float(planner_file_induced['SELD'] - base_file_induced['SELD']) < 0.0),
            'planner_file_failure': int(float(planner_file_induced['SELD'] - base_file_induced['SELD']) > 0.0),
        })

    planner_summary = {
        'planner_gain_over_base': float(planner_gain),
        'planner_override_rate': float(planner_override_count) / float(max(planner_override_possible, 1)),
        'planner_override_count': int(planner_override_count),
        'planner_return': float(planner_gain),
        'imitation_metrics': planner_imitation,
        'induced_seld': planner_induced,
        'comparison_gaps': build_gaps(planner_induced, refs),
        'file_level': file_level_rows,
    }
    base_summary = {
        'imitation_metrics': base_imitation,
        'induced_seld': base_induced,
        'comparison_gaps': build_gaps(base_induced, refs),
        'file_level': file_level_rows,
    }
    return planner_summary, base_summary


def cmd_build_cache(args):
    build_reward_cache(args)


def per_file_induced_seld(rollout_dir, output_root, file_id, teacher_task_id, evaluator_job_id, subset_tag, oracle_suffix_tag):
    cache_path = Path(output_root) / f'{file_id}.json'
    ensure_dir(str(cache_path.parent))
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    induced = evaluate_induced_seld_from_rollout_dir(
        rollout_dir=rollout_dir,
        evaluator_task_id=str(teacher_task_id),
        evaluator_job_id=str(evaluator_job_id),
        device=torch.device('cpu'),
        subset_file_ids=[file_id],
        subset_tag=subset_tag,
        oracle_suffix_tag=oracle_suffix_tag,
        force_rebuild=True,
        induced_output_dir=str(cache_path.parent / f'{file_id}_induced'),
    )
    cache_path.write_text(json.dumps(induced, indent=2))
    return induced


def annotate_rollout_rows(file_payload, rollout_rows):
    annotated = []
    prev_action_id = 0
    prev_bins = np.asarray(file_payload['task640_prev_yaw_bin'], dtype=np.int64)
    for row in rollout_rows:
        row = dict(row)
        prev_yaw_bin = int(row['prev_yaw_bin'])
        matches = np.where(prev_bins == prev_yaw_bin)[0]
        if matches.size:
            prev_idx = int(matches[0])
        else:
            prev_idx = int(np.argmin(np.abs(prev_bins.astype(np.float32) - float(prev_yaw_bin))))
        row['prev_idx'] = prev_idx
        row['prev_action_id'] = int(prev_action_id)
        prev_action_id = int(row['chosen_action_id'])
        annotated.append(row)
    return annotated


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
        'task': 'task654',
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
        fid.write('# Task654 Planner Summary\n\n')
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


def safe_float(value):
    if value in ('', None):
        return float('nan')
    return float(value)


def safe_int(value):
    if value in ('', None):
        return 0
    return int(float(value))


def load_rollout_rows(csv_path):
    rows = []
    with open(csv_path, 'r', encoding='utf-8') as fid:
        reader = csv.DictReader(fid)
        for row in reader:
            row['segment_idx'] = safe_int(row['segment_idx'])
            row['prev_yaw_deg'] = safe_float(row['prev_yaw_deg'])
            row['prev_yaw_bin'] = safe_int(row['prev_yaw_bin'])
            row['base_action_id'] = safe_int(row['base_action_id'])
            row['chosen_action_id'] = safe_int(row['chosen_action_id'])
            row['target_action_id'] = safe_int(row.get('target_action_id'))
            row['yaw_deg'] = safe_float(row.get('yaw_deg'))
            row['target_yaw_deg'] = safe_float(row.get('target_yaw_deg'))
            row['reward_gain'] = safe_float(row.get('reward_gain'))
            row['top1_top2_margin'] = safe_float(row.get('top1_top2_margin'))
            row['top1_hold_margin'] = safe_float(row.get('top1_hold_margin'))
            row['hold_near_best'] = safe_int(row.get('hold_near_best'))
            row['pred_entropy'] = safe_float(row.get('pred_entropy'))
            rows.append(row)
    rows.sort(key=lambda item: item['segment_idx'])
    return rows


def reward_application_rows_for_variant(root, teacher_task_id, variant, cache_payload, planner_summary, job_id, subset_label):
    rows = []
    for split_name in ('train', 'val'):
        file_outcomes = {
            row['file_id']: row
            for row in planner_summary[f'planner_{split_name}'].get('file_level', [])
        }
        for file_id in cache_payload[f'{split_name}_file_ids']:
            rollout_csv = root / 'results_l2' / 'task654_planner' / job_id / split_name / f'{split_name}_planner' / f'{file_id}.csv'
            if not rollout_csv.exists():
                continue
            file_payload = cache_payload['files'][file_id]
            planner_rows = annotate_rollout_rows(file_payload, load_rollout_rows(str(rollout_csv)))
            file_outcome = file_outcomes.get(file_id, {})
            q_short = np.asarray(file_payload['q_h_short'])
            q_red = np.asarray(file_payload['q_h'])
            local_gain = np.asarray(file_payload['local_hold_gain'])
            red_gain = np.asarray(file_payload['redesigned_local_gain'])
            success_weight = np.asarray(file_payload['success_aware_weight'])
            action_penalty = np.asarray(file_payload['action_penalty_table'])
            action_scale_arr = np.asarray(file_payload['action_scale_table'])
            conf_scale = np.asarray(file_payload['confidence_scale_table'])
            margin_scale = np.asarray(file_payload['margin_scale_table'])
            distance_scale = np.asarray(file_payload['distance_scale_table'])
            ambiguity_scale = np.asarray(file_payload['ambiguity_scale_table'])
            combined_scale = np.asarray(file_payload['combined_scale_table'])
            yaw_dist = np.asarray(file_payload['prev_vs_base_yaw_dist_deg'])
            ambiguity_arr = np.asarray(file_payload['ambiguity'])
            for row in planner_rows:
                seg_idx = int(row['segment_idx'])
                prev_idx = int(row['prev_idx'])
                prev_action_id = int(row['prev_action_id'])
                old_reward = float(q_short[seg_idx, prev_idx, prev_action_id, 1] - q_short[seg_idx, prev_idx, prev_action_id, 0])
                redesigned_reward = float(q_red[seg_idx, prev_idx, prev_action_id, 1] - q_red[seg_idx, prev_idx, prev_action_id, 0])
                ambiguity_value = take_state_value(ambiguity_arr, seg_idx, prev_idx)
                rows.append({
                    'variant': variant,
                    'subset': subset_label,
                    'split': split_name,
                    'file_id': file_id,
                    'segment_idx': seg_idx,
                    'base_action': row['base_action'],
                    'base_action_id': int(row['base_action_id']),
                    'previous_yaw_deg': float(row['prev_yaw_deg']),
                    'old_reward': old_reward,
                    'redesigned_reward': redesigned_reward,
                    'local_hold_gain': float(local_gain[seg_idx, prev_idx, prev_action_id]),
                    'redesigned_local_gain': float(red_gain[seg_idx, prev_idx, prev_action_id]),
                    'success_aware_weight': float(success_weight[seg_idx, prev_idx, prev_action_id]),
                    'action_penalty': float(action_penalty[seg_idx, prev_idx, prev_action_id]),
                    'action_scale': float(action_scale_arr[seg_idx, prev_idx, prev_action_id]),
                    'confidence_gate_scale': float(conf_scale[seg_idx, prev_idx, prev_action_id]),
                    'margin_scale': float(margin_scale[seg_idx, prev_idx, prev_action_id]),
                    'distance_scale': float(distance_scale[seg_idx, prev_idx, prev_action_id]),
                    'ambiguity_scale': float(ambiguity_scale[seg_idx, prev_idx, prev_action_id]),
                    'combined_scale': float(combined_scale[seg_idx, prev_idx, prev_action_id]),
                    'prev_vs_base_yaw_dist_deg': float(yaw_dist[seg_idx, prev_idx, prev_action_id]),
                    'top1_hold_margin': float(row['top1_hold_margin']),
                    'top1_top2_margin': float(row['top1_top2_margin']),
                    'ambiguity': ambiguity_value,
                    'planner_choice': row['residual_action'],
                    'planner_chose_hold': int(row['residual_action'] == 'OVERRIDE_HOLD'),
                    'reward_positive': int(redesigned_reward > 0.0),
                    'external_success_label': int(file_outcome.get('planner_file_success', 0)),
                    'external_failure_label': int(file_outcome.get('planner_file_failure', 0)),
                    'file_delta_seld': float(file_outcome.get('delta_seld', float('nan'))),
                })
    return rows


def action_condition_breakdown(rows):
    feature_specs = {
        'base_action': None,
        'prev_vs_base_yaw_dist_deg': [(0.0, 15.0, '0-15'), (15.0, 45.0, '15-45'), (45.0, 75.0, '45-75'), (75.0, 120.0, '75-120'), (120.0, 1e9, '120+')],
        'top1_hold_margin': [(0.0, 0.005, '0-0.005'), (0.005, 0.01, '0.005-0.01'), (0.01, 0.02, '0.01-0.02'), (0.02, 1e9, '0.02+')],
        'ambiguity': [(-1e9, 1.005, '<1.005'), (1.005, 1.01, '1.005-1.01'), (1.01, 1e9, '1.01+')],
    }
    out = []
    for feature, edges in feature_specs.items():
        grouped = defaultdict(list)
        for row in rows:
            key = row[feature] if edges is None else bucketize(row[feature], edges)
            grouped[(row['variant'], feature, key)].append(row)
        for (variant, feature_name, key), items in sorted(grouped.items()):
            reward_positive_items = [r for r in items if r['reward_positive'] == 1]
            out.append({
                'variant': variant,
                'group_type': feature_name,
                'group_key': key,
                'count': len(items),
                'reward_positive_ratio': float(np.mean([r['reward_positive'] for r in items])),
                'planner_hold_ratio': float(np.mean([r['planner_chose_hold'] for r in items])),
                'external_success_ratio': float(np.mean([r['external_success_label'] for r in items])),
                'external_failure_ratio': float(np.mean([r['external_failure_label'] for r in items])),
                'false_positive_rate_within_reward_positive': float(np.mean([r['external_failure_label'] for r in reward_positive_items])) if reward_positive_items else 0.0,
                'true_positive_rate_within_reward_positive': float(np.mean([r['external_success_label'] for r in reward_positive_items])) if reward_positive_items else 0.0,
                'mean_old_reward': float(np.mean([r['old_reward'] for r in items])),
                'mean_redesigned_reward': float(np.mean([r['redesigned_reward'] for r in items])),
            })
    return out


def load_json(path):
    return json.loads(Path(path).read_text())


def cmd_package(args):
    root = Path(os.getcwd())
    variants = args.variants.split()
    teacher_task_id = str(args.teacher_task_id)
    sweep_dir = root / 'policy_eval' / 'task654_sweep'
    package_dir = root / 'results_l2' / 'task654_package'
    ensure_dir(str(sweep_dir))
    ensure_dir(str(package_dir))

    smoke_ref = load_json(root / f'policy_eval/task640v2_both_both_smoke_t{teacher_task_id}_reval/summary.json')
    smoke_ref_seld = float(smoke_ref['induced_seld']['SELD'])
    smoke_ref_gap = float(smoke_ref['comparison_gaps']['gap_to_lag_prev_teacher_SELD'])

    smoke_rows = []
    reward_application_rows = []
    file_level_rows = []
    eligible = []

    for variant in variants:
        smoke_job_id = f'{variant}_smoke_t{teacher_task_id}'
        cache_summary_path = root / 'results_l2' / 'task654_reward_cache' / smoke_job_id / 'summary.json'
        planner_summary_path = root / 'results_l2' / 'task654_planner' / smoke_job_id / 'summary.json'
        cache_payload_path = root / 'results_l2' / 'task654_reward_cache' / smoke_job_id / 'reward_cache.pt'
        if not cache_summary_path.exists() or not planner_summary_path.exists() or not cache_payload_path.exists():
            continue
        cache_summary = load_json(cache_summary_path)
        planner_summary = load_json(planner_summary_path)
        cache_payload = torch.load(str(cache_payload_path), map_location='cpu', weights_only=False)
        planner_val = planner_summary['planner_val']
        row = {
            'variant': variant,
            'induced_seld': float(planner_val['induced_seld']['SELD']),
            'gain_over_base': float(planner_val['planner_gain_over_base']),
            'hold_ratio': float(planner_val['imitation_metrics']['hold_ratio']),
            'override_rate': float(planner_val['planner_override_rate']),
            'switch_rate': float(planner_val['imitation_metrics']['switch_rate']),
            'final_abs_yaw_mae': float(planner_val['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'gap_to_lag_prev_teacher': float(planner_val['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', 'nan')),
            'gap_to_task640v2': float(planner_val['comparison_gaps'].get('gap_to_task640v2_SELD', 'nan')),
            'short_positive_ratio': float(cache_summary['positive_ratio']['short_horizon']),
            'redesigned_positive_ratio': float(cache_summary['positive_ratio']['redesigned']),
            'false_positive_prone_short_positive_ratio': float(cache_summary['subset_suppression']['false_positive_prone_short_positive_ratio']),
            'false_positive_prone_redesigned_positive_ratio': float(cache_summary['subset_suppression']['false_positive_prone_redesigned_positive_ratio']),
            'success_like_short_positive_ratio': float(cache_summary['subset_suppression']['success_like_short_positive_ratio']),
            'success_like_redesigned_positive_ratio': float(cache_summary['subset_suppression']['success_like_redesigned_positive_ratio']),
            'short_pos_to_red_neg': int(cache_summary['sign_flip_stats']['short_pos_to_red_neg']),
            'short_neg_to_red_pos': int(cache_summary['sign_flip_stats']['short_neg_to_red_pos']),
        }
        smoke_rows.append(row)
        if (
            row['induced_seld'] <= smoke_ref_seld
            and row['gap_to_lag_prev_teacher'] <= smoke_ref_gap
            and row['hold_ratio'] > 0.0
            and row['hold_ratio'] < 0.5
            and row['gain_over_base'] > 0.0
        ):
            eligible.append(row)

        reward_application_rows.extend(
            reward_application_rows_for_variant(root, teacher_task_id, variant, cache_payload, planner_summary, smoke_job_id, 'smoke')
        )
        for split_name in ('train', 'val'):
            for file_row in planner_summary[f'planner_{split_name}'].get('file_level', []):
                payload = dict(file_row)
                payload['variant'] = variant
                payload['subset'] = 'smoke'
                file_level_rows.append(payload)

    smoke_rows.sort(key=lambda r: r['induced_seld'])
    if smoke_rows:
        write_csv(str(sweep_dir / 'smoke_results.csv'), smoke_rows, list(smoke_rows[0].keys()))
    promotion = {
        'task': 'task654',
        'smoke_reference_seld': smoke_ref_seld,
        'smoke_reference_gap_to_lag_prev_teacher': smoke_ref_gap,
        'eligible_variants': eligible,
        'promoted_variant': eligible[0]['variant'] if eligible else None,
    }
    with open(sweep_dir / 'promotion_decision.json', 'w', encoding='utf-8') as fid:
        json.dump(promotion, fid, indent=2)

    smallval_rows = []
    promoted_variant = promotion['promoted_variant']
    if promoted_variant:
        smallval_job_id = f'{promoted_variant}_smallval_t{teacher_task_id}'
        smallval_summary_path = root / 'results_l2' / 'task654_planner' / smallval_job_id / 'summary.json'
        if smallval_summary_path.exists():
            planner_summary = load_json(smallval_summary_path)
            planner_val = planner_summary['planner_val']
            smallval_rows.append({
                'variant': promoted_variant,
                'induced_seld': float(planner_val['induced_seld']['SELD']),
                'gain_over_base': float(planner_val['planner_gain_over_base']),
                'hold_ratio': float(planner_val['imitation_metrics']['hold_ratio']),
                'override_rate': float(planner_val['planner_override_rate']),
                'switch_rate': float(planner_val['imitation_metrics']['switch_rate']),
                'final_abs_yaw_mae': float(planner_val['imitation_metrics']['final_absolute_yaw_sequence_mae']),
                'gap_to_lag_prev_teacher': float(planner_val['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD', 'nan')),
                'gap_to_task640v2': float(planner_val['comparison_gaps'].get('gap_to_task640v2_SELD', 'nan')),
            })
            for split_name in ('train', 'val'):
                for file_row in planner_summary[f'planner_{split_name}'].get('file_level', []):
                    payload = dict(file_row)
                    payload['variant'] = promoted_variant
                    payload['subset'] = 'smallval'
                    file_level_rows.append(payload)
    if smallval_rows:
        write_csv(str(sweep_dir / 'smallval_results.csv'), smallval_rows, list(smallval_rows[0].keys()))
    else:
        (sweep_dir / 'smallval_results.csv').write_text('variant,status,reason\n<none>,skipped,no candidate satisfied smoke promotion rule\n', encoding='utf-8')

    reward_application_rows.sort(key=lambda row: (row['variant'], row['split'], row['file_id'], row['segment_idx']))
    if reward_application_rows:
        write_csv(str(package_dir / 'reward_application_table.csv'), reward_application_rows, list(reward_application_rows[0].keys()))
    false_positive_rows = [row for row in reward_application_rows if row['reward_positive'] == 1 and row['external_failure_label'] == 1]
    false_negative_rows = [row for row in reward_application_rows if row['reward_positive'] == 0 and row['external_success_label'] == 1]
    true_positive_rows = [row for row in reward_application_rows if row['reward_positive'] == 1 and row['external_success_label'] == 1]
    false_positive_rows.sort(key=lambda row: abs(row['redesigned_reward']), reverse=True)
    false_negative_rows.sort(key=lambda row: abs(row['old_reward']), reverse=True)
    true_positive_rows.sort(key=lambda row: abs(row['redesigned_reward']), reverse=True)
    if false_positive_rows:
        write_csv(str(package_dir / 'false_positive_cases.csv'), false_positive_rows, list(false_positive_rows[0].keys()))
    else:
        write_csv(str(package_dir / 'false_positive_cases.csv'), [], ['variant', 'file_id'])
    if false_negative_rows:
        write_csv(str(package_dir / 'false_negative_cases.csv'), false_negative_rows, list(false_negative_rows[0].keys()))
    else:
        write_csv(str(package_dir / 'false_negative_cases.csv'), [], ['variant', 'file_id'])
    if true_positive_rows:
        write_csv(str(package_dir / 'true_positive_cases.csv'), true_positive_rows, list(true_positive_rows[0].keys()))
    else:
        write_csv(str(package_dir / 'true_positive_cases.csv'), [], ['variant', 'file_id'])

    breakdown_rows = action_condition_breakdown(reward_application_rows)
    if breakdown_rows:
        write_csv(str(package_dir / 'action_condition_breakdown.csv'), breakdown_rows, list(breakdown_rows[0].keys()))
    else:
        write_csv(str(package_dir / 'action_condition_breakdown.csv'), [], ['variant', 'group_type'])

    file_level_rows.sort(key=lambda row: row.get('delta_seld', 0.0))
    if file_level_rows:
        write_csv(str(package_dir / 'file_level_leaderboard.csv'), file_level_rows, list(file_level_rows[0].keys()))
    else:
        write_csv(str(package_dir / 'file_level_leaderboard.csv'), [], ['variant', 'file_id'])

    comparison_rows = []
    for row in smoke_rows:
        comparison_rows.append({'variant': row['variant'], 'subset': 'smoke', **row})
    for row in smallval_rows:
        comparison_rows.append({'variant': row['variant'], 'subset': 'smallval', **row})
    if comparison_rows:
        write_csv(str(package_dir / 'comparison.csv'), comparison_rows, list(comparison_rows[0].keys()))

    current_v2_smoke = load_json(root / f'policy_eval/task640v2_both_both_smoke_t{teacher_task_id}_reval/summary.json')
    current_v2_smallval_paths = sorted(root.glob(f'policy_eval/task640v2_both_full_t{teacher_task_id}_*_smallval8/summary.json'))
    current_v2_smallval = load_json(current_v2_smallval_paths[-1]) if current_v2_smallval_paths else load_json(root / f'policy_eval/task640v2_both_both_smallval_t{teacher_task_id}_reval/summary.json')
    task650 = load_json(root / f'results_l2/task650_planner/task650_smoke_t{teacher_task_id}/summary.json')
    task651 = load_json(root / f'results_l2/task651_planner/task651_smoke_t{teacher_task_id}/summary.json')
    task640v3_smoke = load_json(root / f'policy_eval/task640v3_task640v3_smoke_t{teacher_task_id}/summary.json')
    baselines_smoke = load_json(root / 'results_l2/baselines/smoke/summary.json')
    baselines_smallval = load_json(root / 'results_l2/baselines/smallval/summary.json')

    best_smoke = smoke_rows[0] if smoke_rows else None
    false_positive_reduced = any(
        row['redesigned_positive_ratio'] < row['short_positive_ratio'] for row in smoke_rows
    )
    true_positive_killed = any(
        row['success_like_redesigned_positive_ratio'] < row['success_like_short_positive_ratio'] for row in smoke_rows
    )
    summary = {
        'task': 'task654',
        'purpose': 'Success-aware reward redesign planner-first validation focused on keeping only trustworthy hold-positive regions.',
        'variants': variants,
        'reward_variant_definitions': {variant: VARIANT_CONFIGS[variant] for variant in variants},
        'smoke_results_csv': 'policy_eval/task654_sweep/smoke_results.csv',
        'smallval_results_csv': 'policy_eval/task654_sweep/smallval_results.csv',
        'promotion_decision': promotion,
        'best_smoke_variant': best_smoke['variant'] if best_smoke else None,
        'best_smoke_induced_seld': float(best_smoke['induced_seld']) if best_smoke else None,
        'current_task640v2_smoke': float(current_v2_smoke['induced_seld']['SELD']),
        'current_task640v2_smallval': float(current_v2_smallval['induced_seld']['SELD']),
        'task650_smoke_planner': float(task650['planner_val']['induced_seld']['SELD']),
        'task651_smoke_planner': float(task651['planner_val']['induced_seld']['SELD']),
        'task640v3_smoke': float(task640v3_smoke['induced_seld']['SELD']),
        'lag_prev_teacher_smoke': float(baselines_smoke['baselines']['lag_prev_teacher']['induced_seld']['SELD']),
        'lag_prev_teacher_smallval': float(baselines_smallval['baselines']['lag_prev_teacher']['induced_seld']['SELD']),
        'false_positive_reduced': bool(false_positive_reduced),
        'true_positive_killed': bool(true_positive_killed),
        'rl_worth_continuing': False,
        'mainline_policy': 'task640v2_both',
        'case_counts': {
            'false_positive': len(false_positive_rows),
            'false_negative': len(false_negative_rows),
            'true_positive': len(true_positive_rows),
        },
    }
    with open(package_dir / 'summary.json', 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(package_dir / 'summary.md', 'w', encoding='utf-8') as fid:
        fid.write('# Task654 Reward Redesign Package\n\n')
        fid.write(f"- best smoke variant: `{summary['best_smoke_variant']}`\n")
        fid.write(f"- best smoke induced SELD: `{summary['best_smoke_induced_seld']}`\n")
        fid.write(f"- current task640v2_both smoke: `{summary['current_task640v2_smoke']:.6f}`\n")
        fid.write(f"- current task640v2_both small-val: `{summary['current_task640v2_smallval']:.6f}`\n")
        fid.write(f"- task650 smoke planner: `{summary['task650_smoke_planner']:.6f}`\n")
        fid.write(f"- task651 smoke planner: `{summary['task651_smoke_planner']:.6f}`\n")
        fid.write(f"- lag_prev_teacher smoke: `{summary['lag_prev_teacher_smoke']:.6f}`\n")
        fid.write(f"- false positive reduced: `{summary['false_positive_reduced']}`\n")
        fid.write(f"- true positive killed: `{summary['true_positive_killed']}`\n")
        fid.write(f"- promoted variant: `{promotion['promoted_variant']}`\n")
        fid.write('- RL worth continuing: `false`\n')
        fid.write('- keep mainline: `task640v2_both`\n')
        if smoke_rows:
            fid.write('\n## Smoke Variants\n')
            for row in smoke_rows:
                fid.write(
                    f"- {row['variant']}: SELD `{row['induced_seld']:.6f}`, gain `{row['gain_over_base']:.6f}`, "
                    f"hold_ratio `{row['hold_ratio']:.6f}`, positive `{row['short_positive_ratio']:.6f}->{row['redesigned_positive_ratio']:.6f}`\n"
                )
    print(json.dumps(summary, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task654 planner-first reward redesign validation.')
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

    package = subparsers.add_parser('package')
    package.add_argument('--teacher-task-id', required=True)
    package.add_argument('--variants', required=True)
    package.set_defaults(func=cmd_package)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
