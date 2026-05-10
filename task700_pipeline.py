#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_task640 import build_gaps, compare_refs, pick_device
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    action_meta_from_dataset,
    apply_absolute_action,
    previous_yaw_index,
    summarize_rollouts,
    wrap_angle_rad,
)
from task642_pipeline import base_feature_vector, standardize
from task650_pipeline import (
    evaluate_rollout_bundle,
    latest_full_checkpoint,
    latest_full_smallval_summary,
    next_state_from_action,
    ref_subset_tag,
    select_base_action,
)
from task660_pipeline import ensure_simulator, parse_horizons

EPS = 1e-8
DEFAULT_HORIZONS = (1, 3, 5)
TARGET_HORIZON = 3
PAIR_MARGIN = 0.01


def latest_matching_path(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return matches[0] if matches else ''


try:
    import glob
except Exception:  # pragma: no cover
    glob = None


def default_paths(run_mode, teacher_task_id):
    run_mode = str(run_mode or 'smoke')
    teacher_task_id = str(teacher_task_id)
    latest_ckpt = latest_full_checkpoint(teacher_task_id)
    latest_smallval = latest_full_smallval_summary(teacher_task_id)
    if run_mode == 'smallval':
        return {
            'dataset_path': os.path.join(os.getcwd(), 'policy_datasets', f'task640_teacher{teacher_task_id}_allprevyaw.pt'),
            'subset_manifest': 'policy_datasets/subsets/task63_smallval8_subset.json',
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
        'base_checkpoint': latest_ckpt or f'policy_models/task640v2_both_both_smoke_t{teacher_task_id}/best.pt',
        'simulator_path': f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}/simulator.pt',
        'task634_ref': 'policy_eval/task634_smoke634_smoke/summary.json',
        'task635_ref': 'policy_eval/task635_smoke635/summary.json',
        'task636_ref': 'policy_eval/task636_smoke636/summary.json',
        'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
        'task640v3_ref': 'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
    }


def softmax_np(score):
    score = np.asarray(score, dtype=np.float32)
    centered = score - float(np.max(score))
    prob = np.exp(centered)
    prob = prob / max(float(np.sum(prob)), EPS)
    return prob.astype(np.float32)


def entropy_norm_from_prob(prob):
    prob = np.asarray(prob, dtype=np.float32)
    ent = float(-(prob * np.log2(prob + EPS)).sum())
    denom = math.log2(max(int(prob.shape[0]), 2))
    return ent / max(denom, EPS)


def distribution_summary(score):
    prob = softmax_np(score)
    order = np.sort(prob)
    top1 = float(order[-1]) if order.size else 0.0
    top2 = float(order[-2]) if order.size >= 2 else 0.0
    return {
        'prob': prob,
        'max_prob': top1,
        'top1_margin_prob': top1 - top2,
        'entropy_norm': entropy_norm_from_prob(prob),
    }


def circular_local_support(prob, action_id):
    prob = np.asarray(prob, dtype=np.float32)
    n = int(prob.shape[0])
    if n == 0:
        return 0.0
    action_id = int(action_id) % n
    left = (action_id - 1) % n
    right = (action_id + 1) % n
    return float(prob[action_id] + 0.5 * prob[left] + 0.5 * prob[right])


def angular_error_deg(pred_yaw_rad, target_yaw_rad):
    return float(abs(wrap_angle_rad(float(pred_yaw_rad) - float(target_yaw_rad))) * 180.0 / np.pi)


def angle_norm(a_rad, b_rad):
    return float(abs(wrap_angle_rad(float(a_rad) - float(b_rad))) / np.pi)


ATI_ACTION_FEATURE_NAMES = [
    'curr_prob',
    'curr_local_support',
    'curr_prob_vs_base',
    'curr_prob_gap_to_top1',
    'next_max_prob',
    'next_top1_margin_prob',
    'next_entropy_norm',
    'jump_norm',
    'base_delta_norm',
    'ang_improve_vs_base',
    'is_base_action',
    'is_hold_action',
] + [f'action_onehot_{idx}' for idx in range(8)]


STATE_EXTRA_FEATURE_NAMES = [
    'ambiguity',
    'l3_conf',
    'current_max_prob',
    'current_top1_margin_prob',
    'current_entropy_norm',
] + [f'prev_action_onehot_{idx}' for idx in range(8)]


@dataclass
class FileFeatureResult:
    state_features: np.ndarray
    action_features: np.ndarray
    base_action_table: np.ndarray
    next_prev_idx: np.ndarray
    next_prev_action: np.ndarray
    initial_prev_idx: int
    aggregated_state_rows: list


@dataclass
class FileTargetResult:
    ati_reward_table: np.ndarray
    base_value_tables: dict
    advantage_tables: dict
    greedy_action_tables: dict
    aggregated_state_rows: list


@dataclass
class CriticEvalResult:
    summary: dict
    per_action_rows: list
    calibration_rows: list


@dataclass
class PolicyTrainEval:
    summary: dict


@dataclass
class PlannerRolloutBundle:
    result: RolloutResult
    proxy_return: float
    override_rate: float
    action_histogram: np.ndarray
    confusion_rows: list


class ActionCritic(nn.Module):
    def __init__(self, state_dim, action_feat_dim, hidden_dim, num_actions):
        super().__init__()
        self.num_actions = int(num_actions)
        self.state_encoder = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
        )
        self.action_head = nn.Sequential(
            nn.Linear(int(hidden_dim) + int(action_feat_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim // 2)),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(int(hidden_dim // 2), 1)
        self.logvar_head = nn.Linear(int(hidden_dim // 2), 1)

    def forward(self, state_feat, action_feat):
        hidden = self.state_encoder(state_feat)
        hidden = hidden.unsqueeze(1).expand(-1, action_feat.shape[1], -1)
        x = torch.cat([hidden, action_feat], dim=-1)
        z = self.action_head(x)
        mean = self.mean_head(z).squeeze(-1)
        logvar = self.logvar_head(z).squeeze(-1)
        sigma = F.softplus(logvar) + 1e-3
        return mean, sigma


class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, num_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(num_actions)),
        )

    def forward(self, x):
        return self.net(x)


class PolicyDataset(torch.utils.data.Dataset):
    def __init__(self, target_payload, split_name, horizon, mode='planner_imitation_small', temperature=0.10, base_mix=0.30):
        self.state_features = []
        self.base_prob = []
        self.soft_target = []
        self.hard_action = []
        self.sample_weight = []
        file_ids = list(target_payload.get(f'{split_name}_file_ids', []))
        if not file_ids:
            file_ids = list(target_payload['files'].keys())
        for file_id in file_ids:
            file_payload = target_payload['files'][file_id]
            raw_payload = target_payload['files_raw'][file_id]
            state_features = np.asarray(file_payload['state_features'], dtype=np.float32)
            adv_table = np.asarray(file_payload['advantage_tables'][int(horizon)], dtype=np.float32)
            greedy_table = np.asarray(file_payload['greedy_action_tables'][int(horizon)], dtype=np.int64)
            score_table = np.asarray(raw_payload['score_table'], dtype=np.float32)
            nb_segments, nb_prev, nb_prev_actions, state_dim = state_features.shape
            nb_actions = adv_table.shape[-1]
            repeated_score = np.repeat(score_table[:, :, None, :], nb_prev_actions, axis=2)
            base_prob = np.reshape([softmax_np(row) for row in repeated_score.reshape(-1, nb_actions)], (-1, nb_actions)).astype(np.float32)
            flat_state = state_features.reshape(-1, state_dim).astype(np.float32)
            flat_adv = adv_table.reshape(-1, nb_actions).astype(np.float32)
            flat_greedy = greedy_table.reshape(-1).astype(np.int64)
            if mode == 'planner_imitation_small':
                soft = np.eye(nb_actions, dtype=np.float32)[flat_greedy]
                weight = 1.0 + np.maximum(np.max(flat_adv, axis=1), 0.0)
            else:
                pos_adv = np.maximum(flat_adv, 0.0)
                pos_sum = np.sum(pos_adv, axis=1, keepdims=True)
                soft_adv = np.where(
                    pos_sum > 0.0,
                    np.exp(pos_adv / max(float(temperature), 1e-3)),
                    0.0,
                )
                soft_adv = soft_adv / np.maximum(np.sum(soft_adv, axis=1, keepdims=True), EPS)
                has_pos = (pos_sum[:, 0] > 0.0).astype(np.float32)[:, None]
                soft = has_pos * ((1.0 - float(base_mix)) * soft_adv + float(base_mix) * base_prob) + (1.0 - has_pos) * base_prob
                weight = 1.0 + np.maximum(np.max(flat_adv, axis=1), 0.0)
            self.state_features.append(flat_state)
            self.base_prob.append(base_prob)
            self.soft_target.append(soft.astype(np.float32))
            self.hard_action.append(flat_greedy)
            self.sample_weight.append(weight.astype(np.float32))
        self.state_features = np.concatenate(self.state_features, axis=0) if self.state_features else np.zeros((0, 1), dtype=np.float32)
        self.base_prob = np.concatenate(self.base_prob, axis=0) if self.base_prob else np.zeros((0, 8), dtype=np.float32)
        self.soft_target = np.concatenate(self.soft_target, axis=0) if self.soft_target else np.zeros((0, 8), dtype=np.float32)
        self.hard_action = np.concatenate(self.hard_action, axis=0) if self.hard_action else np.zeros((0,), dtype=np.int64)
        self.sample_weight = np.concatenate(self.sample_weight, axis=0) if self.sample_weight else np.zeros((0,), dtype=np.float32)

    def __len__(self):
        return int(self.hard_action.shape[0])

    def __getitem__(self, index):
        return {
            'state_feature': torch.from_numpy(self.state_features[index]),
            'base_prob': torch.from_numpy(self.base_prob[index]),
            'soft_target': torch.from_numpy(self.soft_target[index]),
            'hard_action': torch.tensor(int(self.hard_action[index]), dtype=torch.long),
            'sample_weight': torch.tensor(float(self.sample_weight[index]), dtype=torch.float32),
        }


def ati_state_feature_vector(file_payload, seg_idx, prev_idx, prev_action_id, base_action):
    context = np.asarray(file_payload['context_table'][seg_idx, prev_idx], dtype=np.float32)
    score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
    base_feat = base_feature_vector(context, score, base_action)
    dist = distribution_summary(score)
    prev_onehot = np.zeros((score.shape[0],), dtype=np.float32)
    prev_onehot[int(prev_action_id)] = 1.0
    extra = np.asarray([
        float(file_payload['ambiguity'][seg_idx]),
        float(file_payload['l3_conf'][seg_idx]),
        float(dist['max_prob']),
        float(dist['top1_margin_prob']),
        float(dist['entropy_norm']),
    ], dtype=np.float32)
    return np.concatenate([base_feat, extra, prev_onehot], axis=0).astype(np.float32)


def ati_action_feature_vector(file_payload, meta, seg_idx, prev_idx, prev_action_id, base_action, action_id, next_prev_idx_table):
    score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
    prob = softmax_np(score)
    base_prob = float(prob[int(base_action)])
    top1_prob = float(np.max(prob))
    prev_yaw_rad = float(file_payload['task640_prev_yaw_rad'][prev_idx])
    action_meta = action_meta_from_dataset(meta)
    action_yaw_rad, _, _ = apply_absolute_action(int(action_id), prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
    base_yaw_rad, _, _ = apply_absolute_action(int(base_action), prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])

    if int(seg_idx) + 1 < int(file_payload['score_table'].shape[0]):
        next_prev_idx = int(next_prev_idx_table[prev_idx, action_id])
        next_score = np.asarray(file_payload['score_table'][seg_idx + 1, next_prev_idx], dtype=np.float32)
        next_dist = distribution_summary(next_score)
        next_max_prob = float(next_dist['max_prob'])
        next_margin = float(next_dist['top1_margin_prob'])
        next_entropy = float(next_dist['entropy_norm'])
    else:
        current_dist = distribution_summary(score)
        next_max_prob = float(current_dist['max_prob'])
        next_margin = float(current_dist['top1_margin_prob'])
        next_entropy = float(current_dist['entropy_norm'])

    teacher_yaw_rad = float(file_payload['teacher_yaw_rad'][seg_idx])
    base_err = angular_error_deg(base_yaw_rad, teacher_yaw_rad)
    action_err = angular_error_deg(action_yaw_rad, teacher_yaw_rad)
    ang_improve = (base_err - action_err) / 180.0

    jump_norm = angle_norm(action_yaw_rad, prev_yaw_rad)
    base_delta_norm = angle_norm(action_yaw_rad, base_yaw_rad)

    action_onehot = np.zeros((score.shape[0],), dtype=np.float32)
    action_onehot[int(action_id)] = 1.0
    feat = np.concatenate([
        np.asarray([
            float(prob[int(action_id)]),
            float(circular_local_support(prob, action_id)),
            float(prob[int(action_id)] - base_prob),
            float(prob[int(action_id)] - top1_prob),
            float(next_max_prob),
            float(next_margin),
            float(next_entropy),
            float(jump_norm),
            float(base_delta_norm),
            float(ang_improve),
            float(int(action_id) == int(base_action)),
            float(int(action_id) == 0),
        ], dtype=np.float32),
        action_onehot,
    ], axis=0)
    return feat.astype(np.float32)


def ati_reward_from_action_feature(action_feature):
    f = np.asarray(action_feature, dtype=np.float32)
    curr_prob = float(f[0])
    curr_local_support = float(f[1])
    curr_prob_vs_base = float(f[2])
    next_max_prob = float(f[4])
    next_margin = float(f[5])
    next_entropy = float(f[6])
    jump_norm = float(f[7])
    base_delta_norm = float(f[8])
    ang_improve = float(f[9])
    return float(
        0.20 * curr_prob
        + 0.20 * curr_local_support
        + 0.10 * curr_prob_vs_base
        + 0.20 * next_max_prob
        + 0.15 * next_margin
        - 0.15 * next_entropy
        + 0.15 * ang_improve
        - 0.10 * jump_norm
        - 0.05 * base_delta_norm
    )


def build_file_features(file_payload, meta, switch_cost):
    score_table = np.asarray(file_payload['score_table'], dtype=np.float32)
    nb_segments, nb_prev, nb_actions = score_table.shape
    prev_yaw_candidates_rad = np.asarray(file_payload['task640_prev_yaw_rad'], dtype=np.float32)
    next_prev_idx = np.zeros((nb_prev, nb_actions), dtype=np.int16)
    next_prev_action = np.zeros((nb_actions,), dtype=np.int8)
    base_action_table = np.zeros((nb_segments, nb_prev, nb_actions), dtype=np.int8)

    for prev_idx in range(nb_prev):
        for action_id in range(nb_actions):
            next_idx, next_action = next_state_from_action(int(action_id), int(prev_idx), action_meta_from_dataset(meta), prev_yaw_candidates_rad)
            next_prev_idx[prev_idx, action_id] = int(next_idx)
            next_prev_action[action_id] = int(next_action)

    sample_feat = ati_state_feature_vector(file_payload, 0, 0, 0, 0)
    sample_action_feat = ati_action_feature_vector(file_payload, meta, 0, 0, 0, 0, 0, next_prev_idx)
    state_features = np.zeros((nb_segments, nb_prev, nb_actions, sample_feat.shape[0]), dtype=np.float16)
    action_features = np.zeros((nb_segments, nb_prev, nb_actions, nb_actions, sample_action_feat.shape[0]), dtype=np.float16)

    aggregated_rows = []
    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            score = np.asarray(score_table[seg_idx, prev_idx], dtype=np.float32)
            for prev_action_id in range(nb_actions):
                base_action = int(select_base_action(score, prev_action_id, switch_cost))
                base_action_table[seg_idx, prev_idx, prev_action_id] = base_action
                state_features[seg_idx, prev_idx, prev_action_id] = ati_state_feature_vector(
                    file_payload,
                    seg_idx,
                    prev_idx,
                    prev_action_id,
                    base_action,
                ).astype(np.float16)
                for action_id in range(nb_actions):
                    action_features[seg_idx, prev_idx, prev_action_id, action_id] = ati_action_feature_vector(
                        file_payload,
                        meta,
                        seg_idx,
                        prev_idx,
                        prev_action_id,
                        base_action,
                        action_id,
                        next_prev_idx,
                    ).astype(np.float16)

    prev_idx = int(previous_yaw_index(0.0, prev_yaw_candidates_rad))
    prev_action_id = 0
    for seg_idx in range(nb_segments):
        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
        aggregated_rows.append({
            'segment_idx': int(seg_idx),
            'prev_idx': int(prev_idx),
            'prev_action_id': int(prev_action_id),
            'base_action_id': int(base_action),
        })
        prev_idx = int(next_prev_idx[prev_idx, base_action])
        prev_action_id = int(next_prev_action[base_action])

    return FileFeatureResult(
        state_features=state_features,
        action_features=action_features,
        base_action_table=base_action_table,
        next_prev_idx=next_prev_idx,
        next_prev_action=next_prev_action,
        initial_prev_idx=int(previous_yaw_index(0.0, prev_yaw_candidates_rad)),
        aggregated_state_rows=aggregated_rows,
    )


def aggregate_feature_stats(file_features, sim_payload, split_name='all'):
    action_names = list(sim_payload['meta']['task640_action_names'])
    target_ids = list(sim_payload['files'].keys()) if split_name == 'all' else list(sim_payload[f'{split_name}_file_ids'])
    counts = {action: 0 for action in action_names}
    states = 0
    for file_id in target_ids:
        feat = file_features[file_id]
        for row in feat['aggregated_state_rows']:
            states += 1
            counts[action_names[int(row['base_action_id'])]] += 1
    rows = []
    for action in action_names:
        rows.append({
            'split': split_name,
            'action': action,
            'count': int(counts[action]),
            'ratio': float(counts[action]) / float(max(states, 1)),
        })
    return rows


def cmd_build_features(args):
    sim_payload = ensure_simulator(args)
    ensure_dir(os.path.dirname(args.output_path))
    file_features = {}
    for file_id, file_payload in sim_payload['files'].items():
        file_features[file_id] = build_file_features(file_payload, sim_payload['meta'], float(args.switch_cost))
    payload = {
        'task': 'task700',
        'purpose': 'ATI feature bank for full-action critic on top of task640v2_both',
        'teacher_task_id': str(args.teacher_task_id),
        'subset_tag': sim_payload['subset_tag'],
        'subset_manifest': sim_payload.get('subset_manifest', args.subset_manifest),
        'base_checkpoint': sim_payload.get('base_checkpoint', args.base_checkpoint),
        'switch_cost': float(args.switch_cost),
        'meta': sim_payload['meta'],
        'action_space': list(sim_payload['meta']['task640_action_names']),
        'state_feature_definition': 'task640v2_both context + base score vector + base action + prev action + ambiguity/confidence/current decisiveness',
        'action_feature_definition': 'current support/local support, next-state decisiveness proxy, jump/base-delta cost, weak angular-improvement anchor, action identity',
        'train_file_ids': list(sim_payload.get('train_file_ids', [])),
        'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        'state_extra_feature_names': STATE_EXTRA_FEATURE_NAMES,
        'action_feature_names': ATI_ACTION_FEATURE_NAMES,
        'files_raw': sim_payload['files'],
        'files': {},
    }
    for file_id, feat in file_features.items():
        payload['files'][file_id] = {
            'state_features': feat.state_features,
            'action_features': feat.action_features,
            'base_action_table': feat.base_action_table,
            'next_prev_idx': feat.next_prev_idx,
            'next_prev_action': feat.next_prev_action,
            'initial_prev_idx': feat.initial_prev_idx,
            'aggregated_state_rows': feat.aggregated_state_rows,
        }
    torch.save(payload, args.output_path)

    feature_rows = aggregate_feature_stats(payload['files'], sim_payload, split_name='all')
    summary = {
        'task': 'task700',
        'subset_tag': sim_payload['subset_tag'],
        'base_checkpoint': sim_payload.get('base_checkpoint', args.base_checkpoint),
        'action_space': list(sim_payload['meta']['task640_action_names']),
        'ati_feature_definition': {
            'directional_support_concentration': 'current action support, local circular support, next-state max-prob, next-state top1 margin, entropy',
            'ambiguity_diffuseness': 'current ambiguity + current/next score entropy proxies',
            'temporal_stability_consistency': 'base-relative delta, next-state decisiveness after applying action',
            'control_cost': 'prev-yaw jump norm and base-action delta norm',
            'base_relative': 'base action id, current-vs-base support, base score vector within state features',
        },
        'target_priority': [
            'frozen external evaluator chunk score unavailable at state-action granularity',
            'fallback composite ATI target built from downstream-ease proxies and weak angular anchor',
            'teacher yaw angular error is not used alone; only as a weak calibration term',
        ],
        'num_files': int(len(sim_payload['files'])),
        'num_states': int(sum(v['state_features'].shape[0] * v['state_features'].shape[1] * v['state_features'].shape[2] for v in payload['files'].values())),
        'feature_distribution_preview': feature_rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task700 ATI Feature Bank\n\n')
        fid.write(f'- subset_tag: `{sim_payload["subset_tag"]}`\n')
        fid.write(f'- base_checkpoint: `{sim_payload.get("base_checkpoint", args.base_checkpoint)}`\n')
        fid.write('- directional support: `current action support + local support + next-state decisiveness`\n')
        fid.write('- control cost: `prev jump norm + base delta norm`\n')
        fid.write('- external alignment hierarchy: `frozen external evaluator unavailable per state-action; composite ATI fallback used`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(feature_rows[0].keys()) if feature_rows else ['split', 'action'])
        writer.writeheader()
        writer.writerows(feature_rows)
    print(json.dumps({'feature_path': args.output_path, 'subset_tag': sim_payload['subset_tag'], 'num_files': len(sim_payload['files'])}, indent=2))


def compute_file_targets(feature_file, file_payload, meta, horizons, gamma):
    horizons = sorted(int(h) for h in horizons)
    hmax = max(horizons)
    cached_horizons = list(range(1, hmax + 1))
    state_features = np.asarray(feature_file['state_features'], dtype=np.float32)
    action_features = np.asarray(feature_file['action_features'], dtype=np.float32)
    base_action_table = np.asarray(feature_file['base_action_table'], dtype=np.int64)
    next_prev_idx = np.asarray(feature_file['next_prev_idx'], dtype=np.int64)
    next_prev_action = np.asarray(feature_file['next_prev_action'], dtype=np.int64)
    nb_segments, nb_prev, nb_prev_actions, nb_actions, _ = action_features.shape

    reward_table = np.zeros((nb_segments, nb_prev, nb_prev_actions, nb_actions), dtype=np.float32)
    for seg_idx in range(nb_segments):
        for prev_idx in range(nb_prev):
            for prev_action_id in range(nb_prev_actions):
                for action_id in range(nb_actions):
                    reward_table[seg_idx, prev_idx, prev_action_id, action_id] = ati_reward_from_action_feature(
                        action_features[seg_idx, prev_idx, prev_action_id, action_id]
                    )

    base_values = np.zeros((hmax + 1, nb_segments + 1, nb_prev, nb_prev_actions), dtype=np.float32)
    advantage_tables = {int(h): np.zeros((nb_segments, nb_prev, nb_prev_actions, nb_actions), dtype=np.float16) for h in cached_horizons}
    greedy_action_tables = {int(h): np.zeros((nb_segments, nb_prev, nb_prev_actions), dtype=np.int8) for h in cached_horizons}

    for horizon in range(1, hmax + 1):
        for seg_idx in range(nb_segments - 1, -1, -1):
            for prev_idx in range(nb_prev):
                next_idx_vec = next_prev_idx[prev_idx]
                next_action_vec = next_prev_action
                for prev_action_id in range(nb_prev_actions):
                    reward_vec = reward_table[seg_idx, prev_idx, prev_action_id]
                    follow = reward_vec + float(gamma) * base_values[horizon - 1, seg_idx + 1, next_idx_vec, next_action_vec]
                    base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
                    base_value = float(follow[base_action])
                    base_values[horizon, seg_idx, prev_idx, prev_action_id] = base_value
                    adv = follow - base_value
                    advantage_tables[horizon][seg_idx, prev_idx, prev_action_id] = adv.astype(np.float16)
                    best_action = int(np.argmax(adv))
                    greedy_action_tables[horizon][seg_idx, prev_idx, prev_action_id] = best_action if float(adv[best_action]) > 0.0 else base_action

    aggregated_rows = []
    prev_idx = int(feature_file['initial_prev_idx'])
    prev_action_id = 0
    for seg_idx in range(nb_segments):
        row = {
            'segment_idx': int(seg_idx),
            'prev_idx': int(prev_idx),
            'prev_action_id': int(prev_action_id),
            'base_action_id': int(base_action_table[seg_idx, prev_idx, prev_action_id]),
        }
        for horizon in horizons:
            adv = np.asarray(advantage_tables[horizon][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            best_action = int(np.argmax(adv))
            row[f'h{horizon}_best_action'] = int(best_action)
            row[f'h{horizon}_best_advantage'] = float(adv[best_action])
            for action_id in range(nb_actions):
                row[f'h{horizon}_adv_{action_id}'] = float(adv[action_id])
        aggregated_rows.append(row)
        base_action = int(base_action_table[seg_idx, prev_idx, prev_action_id])
        prev_idx = int(next_prev_idx[prev_idx, base_action])
        prev_action_id = int(next_prev_action[base_action])

    return FileTargetResult(
        ati_reward_table=reward_table.astype(np.float16),
        base_value_tables={int(h): base_values[int(h)].astype(np.float16) for h in horizons},
        advantage_tables=advantage_tables,
        greedy_action_tables=greedy_action_tables,
        aggregated_state_rows=aggregated_rows,
    )


def aggregate_advantage_stats(file_targets, feature_payload, horizons, split_name='all'):
    action_names = list(feature_payload['action_space'])
    target_ids = list(feature_payload['files'].keys()) if split_name == 'all' else list(feature_payload[f'{split_name}_file_ids'])
    stats_rows = []
    best_rows = []
    for horizon in horizons:
        per_action_values = {action_id: [] for action_id in range(len(action_names))}
        per_action_positive = {action_id: 0 for action_id in range(len(action_names))}
        per_action_best = {action_id: 0 for action_id in range(len(action_names))}
        total_states = 0
        for file_id in target_ids:
            rows = file_targets[file_id]['aggregated_state_rows']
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


def cmd_build_targets(args):
    feature_payload = torch.load(args.feature_path, map_location='cpu', weights_only=False)
    horizons = parse_horizons(args.horizons)
    ensure_dir(os.path.dirname(args.output_path))
    file_targets = {}
    for file_id, feature_file in feature_payload['files'].items():
        result = compute_file_targets(
            feature_file=feature_file,
            file_payload=feature_payload['files_raw'][file_id],
            meta=feature_payload['meta'],
            horizons=horizons,
            gamma=float(args.gamma),
        )
        file_targets[file_id] = {
            'ati_reward_table': result.ati_reward_table,
            'base_value_tables': result.base_value_tables,
            'advantage_tables': result.advantage_tables,
            'greedy_action_tables': result.greedy_action_tables,
            'aggregated_state_rows': result.aggregated_state_rows,
        }
    target_payload = {
        **feature_payload,
        'task': 'task700',
        'purpose': 'ATI-style full-action target cache and H-step advantages anchored to task640v2_both',
        'gamma': float(args.gamma),
        'horizons': horizons,
        'target_hierarchy': [
            'frozen external evaluator chunk score unavailable per state-action; not used directly',
            'composite ATI target built from downstream-ease proxies',
            'weak angular-improvement anchor included only as calibration term, not as sole objective',
        ],
        'return_definition': 'A_H(s,a)=J_H(s,a->pi0)-J_H(s,pi0), where J_H is discounted composite ATI quality over H steps',
        'files': {file_id: {**feature_payload['files'][file_id], **file_targets[file_id]} for file_id in feature_payload['files'].keys()},
    }
    torch.save(target_payload, args.output_path)
    stats_rows, best_rows = aggregate_advantage_stats(file_targets, feature_payload, horizons, split_name='all')
    summary = {
        'task': 'task700',
        'subset_tag': feature_payload['subset_tag'],
        'base_checkpoint': feature_payload['base_checkpoint'],
        'gamma': float(args.gamma),
        'horizons': horizons,
        'return_definition': target_payload['return_definition'],
        'target_hierarchy': target_payload['target_hierarchy'],
        'per_action_advantage_stats': stats_rows,
        'per_action_best_over_base': best_rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task700 Target Cache\n\n')
        fid.write(f'- subset_tag: `{feature_payload["subset_tag"]}`\n')
        fid.write(f'- gamma: `{float(args.gamma):.3f}`\n')
        fid.write(f'- horizons: `{", ".join(str(h) for h in horizons)}`\n')
        fid.write('- return: `discounted composite ATI quality delta after one candidate action then base policy`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(stats_rows[0].keys()) if stats_rows else ['split', 'horizon', 'action'])
        writer.writeheader()
        writer.writerows(stats_rows)
    print(json.dumps({'target_path': args.output_path, 'subset_tag': feature_payload['subset_tag'], 'horizons': horizons}, indent=2))


class CriticDataset(torch.utils.data.Dataset):
    def __init__(self, target_payload, split_name, horizon):
        self.state_features = []
        self.action_features = []
        self.targets = []
        file_ids = list(target_payload.get(f'{split_name}_file_ids', []))
        if not file_ids:
            file_ids = list(target_payload['files'].keys())
        for file_id in file_ids:
            file_payload = target_payload['files'][file_id]
            adv_table = np.asarray(file_payload['advantage_tables'][int(horizon)], dtype=np.float32)
            self.state_features.append(np.asarray(file_payload['state_features'], dtype=np.float32).reshape(-1, file_payload['state_features'].shape[-1]))
            self.action_features.append(np.asarray(file_payload['action_features'], dtype=np.float32).reshape(-1, adv_table.shape[-1], file_payload['action_features'].shape[-1]))
            self.targets.append(adv_table.reshape(-1, adv_table.shape[-1]))
        self.state_features = np.concatenate(self.state_features, axis=0) if self.state_features else np.zeros((0, 1), dtype=np.float32)
        self.action_features = np.concatenate(self.action_features, axis=0) if self.action_features else np.zeros((0, 8, 1), dtype=np.float32)
        self.targets = np.concatenate(self.targets, axis=0) if self.targets else np.zeros((0, 8), dtype=np.float32)

    def __len__(self):
        return int(self.targets.shape[0])

    def __getitem__(self, index):
        return {
            'state_feature': torch.from_numpy(self.state_features[index]),
            'action_feature': torch.from_numpy(self.action_features[index]),
            'target': torch.from_numpy(self.targets[index]),
        }


def pairwise_ranking_loss(pred, target, margin):
    diff = target.unsqueeze(-1) - target.unsqueeze(-2)
    mask = diff > float(margin)
    pred_diff = pred.unsqueeze(-1) - pred.unsqueeze(-2)
    loss = F.relu(float(margin) - pred_diff)
    if torch.any(mask):
        return loss[mask].mean()
    return pred.new_tensor(0.0)


def rank_corr_row(pred_row, target_row):
    pred = np.asarray(pred_row, dtype=np.float32)
    target = np.asarray(target_row, dtype=np.float32)
    if pred.size <= 1:
        return 0.0
    pred_rank = np.argsort(np.argsort(pred))
    target_rank = np.argsort(np.argsort(target))
    pred_rank = pred_rank.astype(np.float32)
    target_rank = target_rank.astype(np.float32)
    pred_rank -= float(np.mean(pred_rank))
    target_rank -= float(np.mean(target_rank))
    denom = float(np.linalg.norm(pred_rank) * np.linalg.norm(target_rank))
    if denom <= EPS:
        return 0.0
    return float(np.dot(pred_rank, target_rank) / denom)


def evaluate_critic(model, loader, device, margin, subset_name, split_name, action_names):
    model.eval()
    reg_losses = []
    pair_losses = []
    pred_rows = []
    target_rows = []
    sigma_rows = []
    with torch.no_grad():
        for batch in loader:
            state = batch['state_feature'].to(device)
            action = batch['action_feature'].to(device)
            target = batch['target'].to(device)
            pred, sigma = model(state, action)
            reg = (((pred - target) ** 2) / (sigma ** 2 + EPS) + torch.log(sigma + EPS)).mean()
            pair = pairwise_ranking_loss(pred, target, margin)
            reg_losses.append(float(reg.item()))
            pair_losses.append(float(pair.item()))
            pred_rows.append(pred.cpu().numpy())
            target_rows.append(target.cpu().numpy())
            sigma_rows.append(sigma.cpu().numpy())
    pred_rows = np.concatenate(pred_rows, axis=0) if pred_rows else np.zeros((0, len(action_names)), dtype=np.float32)
    target_rows = np.concatenate(target_rows, axis=0) if target_rows else np.zeros((0, len(action_names)), dtype=np.float32)
    sigma_rows = np.concatenate(sigma_rows, axis=0) if sigma_rows else np.zeros((0, len(action_names)), dtype=np.float32)
    top_action_acc = float(np.mean(np.argmax(pred_rows, axis=1) == np.argmax(target_rows, axis=1))) if pred_rows.shape[0] else 0.0
    rank_corr = float(np.mean([rank_corr_row(pred_rows[i], target_rows[i]) for i in range(pred_rows.shape[0])])) if pred_rows.shape[0] else 0.0
    abs_err = np.abs(pred_rows - target_rows)
    sigma_corr = 0.0
    if abs_err.size and float(np.std(sigma_rows)) > EPS and float(np.std(abs_err)) > EPS:
        sigma_corr = float(np.corrcoef(sigma_rows.reshape(-1), abs_err.reshape(-1))[0, 1])
    per_action_rows = []
    calibration_rows = []
    for action_id, action_name in enumerate(action_names):
        pred_col = pred_rows[:, action_id] if pred_rows.size else np.zeros((0,), dtype=np.float32)
        target_col = target_rows[:, action_id] if target_rows.size else np.zeros((0,), dtype=np.float32)
        sigma_col = sigma_rows[:, action_id] if sigma_rows.size else np.zeros((0,), dtype=np.float32)
        action_corr = 0.0
        if pred_col.size and float(np.std(pred_col)) > EPS and float(np.std(target_col)) > EPS:
            action_corr = float(np.corrcoef(pred_col, target_col)[0, 1])
        per_action_rows.append({
            'subset': subset_name,
            'split': split_name,
            'action_id': int(action_id),
            'action': action_name,
            'rank_corr': action_corr,
            'pred_mean': float(np.mean(pred_col)) if pred_col.size else 0.0,
            'target_mean': float(np.mean(target_col)) if target_col.size else 0.0,
        })
        calibration_rows.append({
            'subset': subset_name,
            'split': split_name,
            'action_id': int(action_id),
            'action': action_name,
            'sigma_mean': float(np.mean(sigma_col)) if sigma_col.size else 0.0,
            'abs_error_mean': float(np.mean(np.abs(pred_col - target_col))) if pred_col.size else 0.0,
        })
    return CriticEvalResult(
        summary={
            'subset': subset_name,
            'split': split_name,
            'reg_loss': float(np.mean(reg_losses)) if reg_losses else 0.0,
            'pairwise_loss': float(np.mean(pair_losses)) if pair_losses else 0.0,
            'top_action_accuracy': top_action_acc,
            'rank_corr': rank_corr,
            'sigma_abs_error_corr': sigma_corr,
        },
        per_action_rows=per_action_rows,
        calibration_rows=calibration_rows,
    )


def fit_standardizers(train_state, val_state, train_action, val_action):
    train_state_std, val_state_std, state_mean, state_std = standardize(train_state, val_state)
    train_action_flat = train_action.reshape(-1, train_action.shape[-1]) if train_action.size else np.zeros((0, train_action.shape[-1]), dtype=np.float32)
    val_action_flat = val_action.reshape(-1, val_action.shape[-1]) if val_action.size else np.zeros((0, train_action.shape[-1]), dtype=np.float32)
    train_action_std, val_action_std, action_mean, action_std = standardize(train_action_flat, val_action_flat)
    train_action_std = train_action_std.reshape(train_action.shape)
    val_action_std = val_action_std.reshape(val_action.shape)
    return train_state_std, val_state_std, state_mean, state_std, train_action_std, val_action_std, action_mean, action_std


def train_critic(target_payload, device, horizon, hidden_dim=128, batch_size=256, max_epochs=8, lr=1e-3, weight_decay=1e-4, rank_weight=0.25, pair_margin=PAIR_MARGIN):
    train_ds = CriticDataset(target_payload, 'train', horizon)
    val_ds = CriticDataset(target_payload, 'val', horizon)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('critic dataset is empty')
    train_state_std, val_state_std, state_mean, state_std, train_action_std, val_action_std, action_mean, action_std = fit_standardizers(
        train_ds.state_features,
        val_ds.state_features,
        train_ds.action_features,
        val_ds.action_features,
    )
    train_ds.state_features = train_state_std
    val_ds.state_features = val_state_std
    train_ds.action_features = train_action_std
    val_ds.action_features = val_action_std

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
    model = ActionCritic(
        int(train_ds.state_features.shape[1]),
        int(train_ds.action_features.shape[-1]),
        int(hidden_dim),
        int(len(target_payload['action_space'])),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    action_names = list(target_payload['action_space'])
    best = None
    best_state = None
    history = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            state = batch['state_feature'].to(device)
            action = batch['action_feature'].to(device)
            target = batch['target'].to(device)
            optimizer.zero_grad()
            pred, sigma = model(state, action)
            reg = (((pred - target) ** 2) / (sigma ** 2 + EPS) + torch.log(sigma + EPS)).mean()
            pair = pairwise_ranking_loss(pred, target, pair_margin)
            loss = reg + float(rank_weight) * pair
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        val_eval = evaluate_critic(model, val_loader, device, pair_margin, target_payload['subset_tag'], 'val', action_names)
        epoch_summary = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(train_losses)) if train_losses else 0.0,
            **val_eval.summary,
        }
        history.append(epoch_summary)
        if best is None or epoch_summary['reg_loss'] < best['reg_loss']:
            best = epoch_summary
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    train_eval = evaluate_critic(model, train_loader, device, pair_margin, target_payload['subset_tag'], 'train', action_names)
    val_eval = evaluate_critic(model, val_loader, device, pair_margin, target_payload['subset_tag'], 'val', action_names)
    return {
        'model': model,
        'state_mean': state_mean,
        'state_std': state_std,
        'action_mean': action_mean,
        'action_std': action_std,
        'best_summary': best,
        'history': history,
        'train_eval': train_eval,
        'val_eval': val_eval,
    }


def cmd_train_critic(args):
    target_payload = torch.load(args.target_path, map_location='cpu', weights_only=False)
    device = pick_device(args.device)
    train_result = train_critic(
        target_payload=target_payload,
        device=device,
        horizon=int(args.horizon),
        hidden_dim=int(args.hidden_dim),
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        rank_weight=float(args.rank_weight),
        pair_margin=float(args.pair_margin),
    )
    model = train_result['model']
    ensure_dir(os.path.dirname(args.checkpoint_path))
    ckpt = {
        'model_state': model.state_dict(),
        'state_mean': train_result['state_mean'],
        'state_std': train_result['state_std'],
        'action_mean': train_result['action_mean'],
        'action_std': train_result['action_std'],
        'hidden_dim': int(args.hidden_dim),
        'state_dim': int(train_result['state_mean'].shape[-1]),
        'action_dim': int(train_result['action_mean'].shape[-1]),
        'horizon': int(args.horizon),
        'target_path': args.target_path,
        'best_summary': train_result['best_summary'],
        'history': train_result['history'],
        'train_eval': train_result['train_eval'].summary,
        'val_eval': train_result['val_eval'].summary,
        'per_action_rank_rows': train_result['val_eval'].per_action_rows,
        'calibration_rows': train_result['val_eval'].calibration_rows,
    }
    torch.save(ckpt, args.checkpoint_path)
    summary = {
        'status': 'trained',
        'checkpoint_path': args.checkpoint_path,
        'horizon': int(args.horizon),
        'best_summary': train_result['best_summary'],
        'train_eval': train_result['train_eval'].summary,
        'val_eval': train_result['val_eval'].summary,
        'per_action_rank_rows': train_result['val_eval'].per_action_rows,
        'calibration_rows': train_result['val_eval'].calibration_rows,
    }
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task700 Critic\n\n')
        fid.write(f'- horizon: `{int(args.horizon)}`\n')
        fid.write(f'- val_rank_corr: `{train_result["val_eval"].summary["rank_corr"]:.6f}`\n')
        fid.write(f'- val_top_action_accuracy: `{train_result["val_eval"].summary["top_action_accuracy"]:.6f}`\n')
        fid.write(f'- val_sigma_abs_error_corr: `{train_result["val_eval"].summary["sigma_abs_error_corr"]:.6f}`\n')
    with open(args.per_action_rank_corr_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(train_result['val_eval'].per_action_rows[0].keys()) if train_result['val_eval'].per_action_rows else ['subset', 'split', 'action'])
        writer.writeheader()
        writer.writerows(train_result['val_eval'].per_action_rows)
    with open(args.critic_calibration_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(train_result['val_eval'].calibration_rows[0].keys()) if train_result['val_eval'].calibration_rows else ['subset', 'split', 'action'])
        writer.writeheader()
        writer.writerows(train_result['val_eval'].calibration_rows)
    print(json.dumps(summary, indent=2))


def evaluate_policy_train(model, loader, device, subset_name, split_name):
    model.eval()
    losses = []
    top1 = []
    pred_mean = []
    with torch.no_grad():
        for batch in loader:
            state = batch['state_feature'].to(device)
            base_prob = batch['base_prob'].to(device)
            soft_target = batch['soft_target'].to(device)
            hard_action = batch['hard_action'].to(device)
            weight = batch['sample_weight'].to(device)
            delta = model(state)
            combined_logits = torch.log(base_prob + EPS) + delta
            logp = F.log_softmax(combined_logits, dim=-1)
            main_loss = -(soft_target * logp).sum(-1)
            base_ce = -(base_prob * logp).sum(-1)
            loss = ((main_loss + 0.20 * base_ce) * weight).mean()
            losses.append(float(loss.item()))
            pred = torch.argmax(logp, dim=-1)
            top1.append(float(torch.mean((pred == hard_action).float()).item()))
            pred_mean.append(float(torch.mean(torch.softmax(combined_logits, dim=-1).max(dim=-1).values).item()))
    return PolicyTrainEval(summary={
        'subset': subset_name,
        'split': split_name,
        'loss': float(np.mean(losses)) if losses else 0.0,
        'top_action_accuracy': float(np.mean(top1)) if top1 else 0.0,
        'prediction_mean': float(np.mean(pred_mean)) if pred_mean else 0.0,
    })


def train_policy_model(target_payload, device, horizon, mode, hidden_dim=128, batch_size=256, max_epochs=6, lr=1e-3, weight_decay=1e-4):
    train_ds = PolicyDataset(target_payload, 'train', horizon, mode=mode)
    val_ds = PolicyDataset(target_payload, 'val', horizon, mode=mode)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('policy dataset is empty')
    train_state_std, val_state_std, state_mean, state_std = standardize(train_ds.state_features, val_ds.state_features)
    train_ds.state_features = train_state_std
    val_ds.state_features = val_state_std
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(int(batch_size), len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(int(batch_size), len(val_ds)), shuffle=False)
    model = PolicyNet(int(train_ds.state_features.shape[1]), int(hidden_dim), int(train_ds.base_prob.shape[1])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    best = None
    best_state = None
    history = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            state = batch['state_feature'].to(device)
            base_prob = batch['base_prob'].to(device)
            soft_target = batch['soft_target'].to(device)
            hard_action = batch['hard_action'].to(device)
            weight = batch['sample_weight'].to(device)
            optimizer.zero_grad()
            delta = model(state)
            combined_logits = torch.log(base_prob + EPS) + delta
            logp = F.log_softmax(combined_logits, dim=-1)
            if mode == 'planner_imitation_small':
                main_loss = F.nll_loss(logp, hard_action, reduction='none')
            else:
                main_loss = -(soft_target * logp).sum(-1)
            base_ce = -(base_prob * logp).sum(-1)
            delta_penalty = (delta ** 2).mean(dim=-1)
            loss = ((main_loss + 0.20 * base_ce + 0.01 * delta_penalty) * weight).mean()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        val_eval = evaluate_policy_train(model, val_loader, device, target_payload['subset_tag'], 'val')
        epoch_summary = {
            'epoch': int(epoch),
            'train_loss': float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            **val_eval.summary,
        }
        history.append(epoch_summary)
        if best is None or epoch_summary['loss'] < best['loss']:
            best = epoch_summary
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    train_eval = evaluate_policy_train(model, train_loader, device, target_payload['subset_tag'], 'train')
    val_eval = evaluate_policy_train(model, val_loader, device, target_payload['subset_tag'], 'val')
    return {
        'model': model,
        'state_mean': state_mean,
        'state_std': state_std,
        'best_summary': best,
        'history': history,
        'train_eval': train_eval,
        'val_eval': val_eval,
    }


def load_critic_checkpoint(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = ActionCritic(int(ckpt['state_dim']), int(ckpt['action_dim']), int(ckpt['hidden_dim']), 8).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return ckpt, model


def load_policy_checkpoint(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = PolicyNet(int(ckpt['state_dim']), int(ckpt['hidden_dim']), int(ckpt['num_actions'])).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return ckpt, model


def predict_critic_tables(target_payload, ckpt, model, device):
    state_mean = np.asarray(ckpt['state_mean'], dtype=np.float32)
    state_std = np.asarray(ckpt['state_std'], dtype=np.float32)
    action_mean = np.asarray(ckpt['action_mean'], dtype=np.float32)
    action_std = np.asarray(ckpt['action_std'], dtype=np.float32)
    pred_tables = {}
    sigma_tables = {}
    rank_rows = []
    calib_rows = []
    action_names = list(target_payload['action_space'])
    for file_id, file_payload in target_payload['files'].items():
        state_features = np.asarray(file_payload['state_features'], dtype=np.float32)
        action_features = np.asarray(file_payload['action_features'], dtype=np.float32)
        target_adv = np.asarray(file_payload['advantage_tables'][int(ckpt['horizon'])], dtype=np.float32)
        state_std_feat = ((state_features - state_mean) / state_std).astype(np.float32)
        action_std_feat = ((action_features - action_mean) / action_std).astype(np.float32)
        flat_state = torch.from_numpy(state_std_feat.reshape(-1, state_std_feat.shape[-1])).to(device)
        flat_action = torch.from_numpy(action_std_feat.reshape(-1, action_std_feat.shape[-2], action_std_feat.shape[-1])).to(device)
        with torch.no_grad():
            pred, sigma = model(flat_state, flat_action)
        pred = pred.cpu().numpy().reshape(target_adv.shape)
        sigma = sigma.cpu().numpy().reshape(target_adv.shape)
        pred_tables[file_id] = pred.astype(np.float16)
        sigma_tables[file_id] = sigma.astype(np.float16)
        flat_pred = pred.reshape(-1, pred.shape[-1])
        flat_target = target_adv.reshape(-1, target_adv.shape[-1])
        flat_sigma = sigma.reshape(-1, sigma.shape[-1])
        subset_name = target_payload['subset_tag']
        split_name = 'train' if file_id in set(target_payload.get('train_file_ids', [])) else 'val'
        for action_id, action_name in enumerate(action_names):
            pred_col = flat_pred[:, action_id]
            target_col = flat_target[:, action_id]
            sigma_col = flat_sigma[:, action_id]
            corr = 0.0
            if pred_col.size and float(np.std(pred_col)) > EPS and float(np.std(target_col)) > EPS:
                corr = float(np.corrcoef(pred_col, target_col)[0, 1])
            rank_rows.append({
                'subset': subset_name,
                'split': split_name,
                'file_id': file_id,
                'action_id': int(action_id),
                'action': action_name,
                'rank_corr': corr,
            })
            calib_rows.append({
                'subset': subset_name,
                'split': split_name,
                'file_id': file_id,
                'action_id': int(action_id),
                'action': action_name,
                'sigma_mean': float(np.mean(sigma_col)) if sigma_col.size else 0.0,
                'abs_error_mean': float(np.mean(np.abs(pred_col - target_col))) if pred_col.size else 0.0,
            })
    return pred_tables, sigma_tables, rank_rows, calib_rows


def rollout_with_variant(file_id, target_file, file_payload, meta, variant_cfg, evaluator_horizon, pred_tables=None, sigma_tables=None, policy_runner=None):
    action_meta = action_meta_from_dataset(meta)
    nb_segments = int(np.asarray(file_payload['score_table']).shape[0])
    prev_idx = int(target_file['initial_prev_idx'])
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
    action_hist = np.zeros((int(len(file_payload['score_table'][0, 0])),), dtype=np.int64)

    for seg_idx in range(nb_segments):
        score = np.asarray(file_payload['score_table'][seg_idx, prev_idx], dtype=np.float32)
        prob = softmax_np(score)
        base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
        if variant_cfg['mode'] == 'base':
            chosen_action = base_action
        elif variant_cfg['mode'] == 'raw':
            horizon = int(variant_cfg['horizon'])
            remaining = nb_segments - seg_idx
            use_h = min(horizon, remaining)
            chosen_action = int(target_file['greedy_action_tables'][use_h][seg_idx, prev_idx, prev_action_id])
        elif variant_cfg['mode'] == 'critic':
            adv = np.asarray(pred_tables[file_id][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            best_action = int(np.argmax(adv))
            chosen_action = best_action if float(adv[best_action]) > 0.0 else base_action
        elif variant_cfg['mode'] == 'conservative':
            adv = np.asarray(pred_tables[file_id][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            sigma = np.asarray(sigma_tables[file_id][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            base_logprob = np.log(prob + EPS)
            lam = float(variant_cfg['lambda'])
            beta = float(variant_cfg['beta'])
            combined = base_logprob + lam * adv / (1.0 + beta * sigma)
            chosen_action = int(np.argmax(combined))
        elif variant_cfg['mode'] == 'policy':
            if policy_runner is None:
                raise ValueError('policy mode requires policy_runner')
            state_feat = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            state_std = ((state_feat - policy_runner['state_mean']) / policy_runner['state_std']).astype(np.float32)
            state_tensor = torch.from_numpy(state_std[None, :]).to(policy_runner['device'])
            with torch.no_grad():
                delta = policy_runner['model'](state_tensor).squeeze(0).cpu().numpy()
            combined = np.log(prob + EPS) + float(variant_cfg.get('delta_scale', 1.0)) * delta
            chosen_action = int(np.argmax(combined))
        else:
            raise ValueError(f'unsupported mode: {variant_cfg["mode"]}')

        yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(chosen_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
        target_action = int(file_payload['task640_teacher_top1_action'][seg_idx, prev_idx])
        target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
            target_action,
            float(file_payload['task640_prev_yaw_rad'][prev_idx]),
            action_meta,
            meta['bin_step_deg'],
            meta['nb_bins'],
        )
        proxy_reward = float(target_file['ati_reward_table'][seg_idx, prev_idx, prev_action_id, chosen_action])
        proxy_return += proxy_reward
        action_hist[chosen_action] += 1
        override_count += int(chosen_action != base_action)
        entropy = float(-(prob * np.log2(prob + EPS)).sum())
        rows.append({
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
            'planner_variant': variant_cfg['name'],
            'horizon': int(variant_cfg.get('horizon', evaluator_horizon)),
            'top1_top2_margin': float(file_payload['task640_teacher_top1_margin'][seg_idx, prev_idx]),
            'top1_hold_margin': float(file_payload['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
            'hold_near_best': int(file_payload['task640_hold_near_best'][seg_idx, prev_idx]),
            'conditional_hold_activation': 0,
            'pred_entropy': float(entropy),
        })
        confusion_rows.append({
            'planner_variant': variant_cfg['name'],
            'file_id': file_id,
            'segment_idx': int(file_payload['segment_idx'][seg_idx]),
            'base_action': action_meta['names'][base_action],
            'chosen_action': action_meta['names'][chosen_action],
            'override': int(chosen_action != base_action),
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
        prev_idx = int(target_file['next_prev_idx'][prev_idx, chosen_action])
        prev_action_id = int(target_file['next_prev_action'][chosen_action])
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


def evaluate_variant(target_payload, file_ids, variant_cfg, output_root, teacher_task_id, evaluator_job_id, refs, pred_tables=None, sigma_tables=None, policy_runner=None):
    meta = target_payload['meta']
    results = []
    proxy_return = 0.0
    override_rates = []
    action_hist = []
    confusion_rows = []
    for file_id in file_ids:
        bundle = rollout_with_variant(
            file_id=file_id,
            target_file=target_payload['files'][file_id],
            file_payload=target_payload['files_raw'][file_id],
            meta=meta,
            variant_cfg=variant_cfg,
            evaluator_horizon=int(variant_cfg.get('horizon', TARGET_HORIZON)),
            pred_tables=pred_tables,
            sigma_tables=sigma_tables,
            policy_runner=policy_runner,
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
        subset_tag=target_payload['subset_tag'],
        oracle_suffix_tag=f'task700_{variant_cfg["name"]}_{target_payload["subset_tag"]}',
        force_rebuild=True,
    )
    imitation_metrics = summarize_rollouts(results, meta)
    file_level_rows = []
    for result in results:
        pred = np.asarray(result.pred_action_ids, dtype=np.int64)
        counts = np.bincount(pred, minlength=len(target_payload['action_space']))
        dominant_action = target_payload['action_space'][int(np.argmax(counts))]
        file_level_rows.append({
            'file_id': result.file_id,
            'planner_variant': variant_cfg['name'],
            'proxy_return': float(sum(row['proxy_reward'] for row in result.rows)),
            'hold_ratio': float(np.mean(pred == 0)) if pred.size else 0.0,
            'switch_rate': float(np.mean(pred[1:] != pred[:-1])) if pred.size > 1 else 0.0,
            'dominant_action': dominant_action,
            'num_segments': int(pred.size),
        })
    summary = {
        'variant': variant_cfg['name'],
        'mode': variant_cfg['mode'],
        'horizon': int(variant_cfg.get('horizon', TARGET_HORIZON)),
        'proxy_return': float(proxy_return),
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'full_action_histogram': np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * len(target_payload['action_space']),
        'imitation_metrics': imitation_metrics,
        'induced_seld': induced,
        'comparison_gaps': build_gaps(induced, refs),
        'file_level_rows': file_level_rows,
        'confusion_rows': confusion_rows,
    }
    return summary


def write_variant_summary(output_dir, summary):
    ensure_dir(output_dir)
    with open(os.path.join(output_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    with open(os.path.join(output_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write(f"# {summary['variant']}\n\n")
        fid.write(f"- induced_seld: `{summary['induced_seld']['SELD']:.6f}`\n")
        fid.write(f"- hold_ratio: `{summary['imitation_metrics']['hold_ratio']:.6f}`\n")
        fid.write(f"- switch_rate: `{summary['imitation_metrics']['switch_rate']:.6f}`\n")
        fid.write(f"- proxy_return: `{summary['proxy_return']:.6f}`\n")


def cmd_plan(args):
    target_payload = torch.load(args.target_path, map_location='cpu', weights_only=False)
    refs = compare_refs(
        ref_subset_tag(target_payload['subset_tag']),
        task634_ref=args.task634_ref_summary,
        task635_ref=args.task635_ref_summary,
        task636_ref=args.task636_ref_summary,
        task639v3_ref=args.task639v3_ref_summary,
        task640v3_ref=args.task640v3_ref_summary,
        task640v2_ref=args.task640v2_ref_summary,
    )
    file_ids = list(target_payload['files'].keys())
    ensure_dir(args.output_root)
    pred_tables = sigma_tables = None
    critic_summary = None
    rank_rows = []
    calib_rows = []
    if args.critic_checkpoint and os.path.isfile(args.critic_checkpoint):
        device = pick_device(args.device)
        ckpt, model = load_critic_checkpoint(args.critic_checkpoint, device)
        pred_tables, sigma_tables, rank_rows, calib_rows = predict_critic_tables(target_payload, ckpt, model, device)
        critic_summary = {
            'checkpoint_path': args.critic_checkpoint,
            'horizon': int(ckpt['horizon']),
            'best_summary': ckpt.get('best_summary', {}),
            'train_eval': ckpt.get('train_eval', {}),
            'val_eval': ckpt.get('val_eval', {}),
        }
    variants = [
        {'name': 'base_policy', 'mode': 'base', 'horizon': 1},
        {'name': 'greedy_raw_h1', 'mode': 'raw', 'horizon': 1},
        {'name': 'greedy_raw_h3', 'mode': 'raw', 'horizon': 3},
    ]
    if 5 in target_payload['horizons']:
        variants.append({'name': 'greedy_raw_h5', 'mode': 'raw', 'horizon': 5})
    if pred_tables is not None:
        variants.append({'name': 'greedy_critic_h3', 'mode': 'critic', 'horizon': int(TARGET_HORIZON)})
        variants.append({'name': 'conservative_critic_l0p5_b1p0', 'mode': 'conservative', 'horizon': int(TARGET_HORIZON), 'lambda': 0.5, 'beta': 1.0})
        variants.append({'name': 'conservative_critic_l1p0_b1p0', 'mode': 'conservative', 'horizon': int(TARGET_HORIZON), 'lambda': 1.0, 'beta': 1.0})

    results = []
    all_confusion = []
    all_file_rows = []
    base_file_rows = {}
    for variant in variants:
        output_dir = os.path.join(args.output_root, variant['name'])
        summary = evaluate_variant(
            target_payload=target_payload,
            file_ids=file_ids,
            variant_cfg=variant,
            output_root=output_dir,
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            refs=refs,
            pred_tables=pred_tables,
            sigma_tables=sigma_tables,
        )
        results.append(summary)
        all_confusion.extend(summary['confusion_rows'])
        if summary['variant'] == 'base_policy':
            base_file_rows = {row['file_id']: row for row in summary['file_level_rows']}
        write_variant_summary(os.path.join(args.policy_eval_root, variant['name']), summary)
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
            'subset_tag': target_payload['subset_tag'],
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
        'task': 'task700',
        'subset_tag': target_payload['subset_tag'],
        'action_space': list(target_payload['action_space']),
        'ati_feature_definition': target_payload.get('state_feature_definition'),
        'target_definition_hierarchy': target_payload.get('target_hierarchy'),
        'return_definition': target_payload.get('return_definition'),
        'horizons': list(target_payload['horizons']),
        'gamma': float(target_payload['gamma']),
        'switch_cost': float(target_payload['switch_cost']),
        'critic_summary': critic_summary,
        'per_action_rank_rows': rank_rows,
        'calibration_rows': calib_rows,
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
        fid.write('# Task700 Planner Summary\n\n')
        fid.write(f'- subset_tag: `{target_payload["subset_tag"]}`\n')
        fid.write(f'- best_planner: `{best_planner["variant"] if best_planner else ""}`\n')
        fid.write(f'- best_planner_seld: `{best_planner["induced_seld"]:.6f}`\n' if best_planner else '- best_planner_seld: `nan`\n')
        fid.write(f'- current_task640v2_benchmark: `{float(current_benchmark) if current_benchmark is not None else float("nan"):.6f}`\n')
        fid.write(f'- headroom_exists: `{headroom_exists}`\n')
    with open(args.summary_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(comparison_rows[0].keys()) if comparison_rows else ['subset_tag', 'variant'])
        writer.writeheader()
        writer.writerows(comparison_rows)
    with open(args.per_action_advantage_stats_csv, 'w', encoding='utf-8', newline='') as fid:
        stats_rows, best_rows = aggregate_advantage_stats(
            {file_id: target_payload['files'][file_id] for file_id in file_ids},
            target_payload,
            target_payload['horizons'],
            split_name='all',
        )
        writer = csv.DictWriter(fid, fieldnames=list(stats_rows[0].keys()) if stats_rows else ['split', 'horizon', 'action'])
        writer.writeheader()
        writer.writerows(stats_rows)
    with open(args.per_action_rank_corr_csv, 'w', encoding='utf-8', newline='') as fid:
        rows = rank_rows or [{'subset': target_payload['subset_tag'], 'split': 'all', 'file_id': '', 'action_id': 0, 'action': target_payload['action_space'][0], 'rank_corr': 0.0}]
        writer = csv.DictWriter(fid, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rank_rows)
    with open(args.critic_calibration_csv, 'w', encoding='utf-8', newline='') as fid:
        rows = calib_rows or [{'subset': target_payload['subset_tag'], 'split': 'all', 'file_id': '', 'action_id': 0, 'action': target_payload['action_space'][0], 'sigma_mean': 0.0, 'abs_error_mean': 0.0}]
        writer = csv.DictWriter(fid, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(calib_rows)
    with open(args.file_level_leaderboard_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(all_file_rows[0].keys()) if all_file_rows else ['file_id', 'planner_variant'])
        writer.writeheader()
        writer.writerows(all_file_rows)
    with open(args.planner_vs_base_confusion_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(all_confusion[0].keys()) if all_confusion else ['planner_variant', 'file_id', 'segment_idx', 'base_action', 'chosen_action', 'override'])
        writer.writeheader()
        writer.writerows(all_confusion)
    torch.save({'target_payload': target_payload, 'summary': summary}, args.plan_payload_path)
    print(json.dumps({'summary_json': args.summary_json, 'best_planner': best_planner, 'headroom_exists': headroom_exists}, indent=2))


def cmd_train_policy(args):
    smoke_payload = torch.load(args.target_path, map_location='cpu', weights_only=False)
    smallval_payload = torch.load(args.smallval_target_path, map_location='cpu', weights_only=False) if args.smallval_target_path and os.path.isfile(args.smallval_target_path) else None
    device = pick_device(args.device)
    defaults_smoke = default_paths('smoke', args.teacher_task_id)
    refs_smoke = compare_refs(
        'smoke',
        task634_ref=defaults_smoke['task634_ref'],
        task635_ref=defaults_smoke['task635_ref'],
        task636_ref=defaults_smoke['task636_ref'],
        task639v3_ref=defaults_smoke['task639v3_ref'],
        task640v3_ref=defaults_smoke['task640v3_ref'],
        task640v2_ref=defaults_smoke['task640v2_ref'],
    )
    if smallval_payload is not None:
        defaults_smallval = default_paths('smallval', args.teacher_task_id)
        refs_smallval = compare_refs(
            'smallval8',
            task634_ref=defaults_smallval['task634_ref'],
            task635_ref=defaults_smallval['task635_ref'],
            task636_ref=defaults_smallval['task636_ref'],
            task639v3_ref=defaults_smallval['task639v3_ref'],
            task640v3_ref=defaults_smallval['task640v3_ref'],
            task640v2_ref=defaults_smallval['task640v2_ref'],
        )
    else:
        refs_smallval = None

    variants = [
        {'name': 'planner_imitation_small', 'mode': 'planner_imitation_small'},
        {'name': 'advantage_weighted_policy_improvement_small', 'mode': 'advantage_weighted_policy_improvement_small'},
    ]
    smoke_results = []
    trained = []
    ensure_dir(os.path.dirname(args.smoke_results_csv))
    ensure_dir(os.path.dirname(args.smallval_results_csv))
    ensure_dir(os.path.dirname(args.summary_json))
    for variant in variants:
        train_result = train_policy_model(
            target_payload=smoke_payload,
            device=device,
            horizon=int(args.horizon),
            mode=variant['mode'],
            hidden_dim=int(args.hidden_dim),
            batch_size=int(args.batch_size),
            max_epochs=int(args.max_epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        ckpt_dir = os.path.join(args.policy_model_root, variant['name'])
        ensure_dir(ckpt_dir)
        ckpt_path = os.path.join(ckpt_dir, 'best.pt')
        ckpt = {
            'model_state': train_result['model'].state_dict(),
            'state_mean': train_result['state_mean'],
            'state_std': train_result['state_std'],
            'hidden_dim': int(args.hidden_dim),
            'state_dim': int(train_result['state_mean'].shape[-1]),
            'num_actions': int(len(smoke_payload['action_space'])),
            'variant_name': variant['name'],
            'mode': variant['mode'],
            'horizon': int(args.horizon),
            'target_path': args.target_path,
            'best_summary': train_result['best_summary'],
            'history': train_result['history'],
            'train_eval': train_result['train_eval'].summary,
            'val_eval': train_result['val_eval'].summary,
        }
        torch.save(ckpt, ckpt_path)
        policy_runner = {
            'model': train_result['model'],
            'state_mean': np.asarray(train_result['state_mean'], dtype=np.float32),
            'state_std': np.asarray(train_result['state_std'], dtype=np.float32),
            'device': device,
        }
        smoke_eval = evaluate_variant(
            target_payload=smoke_payload,
            file_ids=list(smoke_payload['files'].keys()),
            variant_cfg={'name': variant['name'], 'mode': 'policy', 'horizon': int(args.horizon), 'delta_scale': float(args.delta_scale)},
            output_root=os.path.join(args.policy_eval_root, f'{variant["name"]}_smoke_artifacts'),
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            refs=refs_smoke,
            policy_runner=policy_runner,
        )
        smoke_summary_dir = os.path.join(args.policy_eval_root, f'{variant["name"]}_smoke')
        write_variant_summary(smoke_summary_dir, smoke_eval)
        smoke_results.append({
            'subset': 'smoke',
            'variant': variant['name'],
            'mode': variant['mode'],
            'induced_seld': float(smoke_eval['induced_seld']['SELD']),
            'hold_ratio': float(smoke_eval['imitation_metrics']['hold_ratio']),
            'switch_rate': float(smoke_eval['imitation_metrics']['switch_rate']),
            'final_absolute_yaw_mae': float(smoke_eval['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'gap_to_task640v2': smoke_eval['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': smoke_eval['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
            'override_rate': float(smoke_eval['override_rate']),
            'proxy_return': float(smoke_eval['proxy_return']),
            'train_top_action_accuracy': float(train_result['train_eval'].summary['top_action_accuracy']),
            'val_top_action_accuracy': float(train_result['val_eval'].summary['top_action_accuracy']),
        })
        trained.append({
            'variant': variant['name'],
            'checkpoint_path': ckpt_path,
            'smoke_eval': smoke_eval,
            'train_summary': {
                'best_summary': train_result['best_summary'],
                'train_eval': train_result['train_eval'].summary,
                'val_eval': train_result['val_eval'].summary,
            },
        })
    with open(args.smoke_results_csv, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(smoke_results[0].keys()) if smoke_results else ['subset', 'variant'])
        writer.writeheader()
        writer.writerows(smoke_results)

    best_smoke = min(trained, key=lambda item: item['smoke_eval']['induced_seld']['SELD']) if trained else None
    smallval_results = []
    if best_smoke and smallval_payload is not None:
        ckpt, model = load_policy_checkpoint(best_smoke['checkpoint_path'], device)
        policy_runner = {
            'model': model,
            'state_mean': np.asarray(ckpt['state_mean'], dtype=np.float32),
            'state_std': np.asarray(ckpt['state_std'], dtype=np.float32),
            'device': device,
        }
        smallval_eval = evaluate_variant(
            target_payload=smallval_payload,
            file_ids=list(smallval_payload['files'].keys()),
            variant_cfg={'name': best_smoke['variant'], 'mode': 'policy', 'horizon': int(args.horizon), 'delta_scale': float(args.delta_scale)},
            output_root=os.path.join(args.policy_eval_root, f'{best_smoke["variant"]}_smallval_artifacts'),
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            refs=refs_smallval,
            policy_runner=policy_runner,
        )
        smallval_summary_dir = os.path.join(args.policy_eval_root, f'{best_smoke["variant"]}_smallval')
        write_variant_summary(smallval_summary_dir, smallval_eval)
        smallval_results.append({
            'subset': 'smallval',
            'variant': best_smoke['variant'],
            'mode': ckpt['mode'],
            'induced_seld': float(smallval_eval['induced_seld']['SELD']),
            'hold_ratio': float(smallval_eval['imitation_metrics']['hold_ratio']),
            'switch_rate': float(smallval_eval['imitation_metrics']['switch_rate']),
            'final_absolute_yaw_mae': float(smallval_eval['imitation_metrics']['final_absolute_yaw_sequence_mae']),
            'gap_to_task640v2': smallval_eval['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_lag_prev_teacher': smallval_eval['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
            'override_rate': float(smallval_eval['override_rate']),
            'proxy_return': float(smallval_eval['proxy_return']),
        })
    with open(args.smallval_results_csv, 'w', encoding='utf-8', newline='') as fid:
        if smallval_results:
            writer = csv.DictWriter(fid, fieldnames=list(smallval_results[0].keys()))
            writer.writeheader()
            writer.writerows(smallval_results)
        else:
            writer = csv.writer(fid)
            writer.writerow(['subset', 'variant', 'status'])
            writer.writerow(['smallval', '<none>', 'skipped'])

    result = {
        'status': 'trained',
        'policy_variants': trained,
        'smoke_results': smoke_results,
        'best_smoke_variant': best_smoke['variant'] if best_smoke else None,
        'smallval_results': smallval_results,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as fid:
        json.dump(result, fid, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as fid:
        fid.write('# Task700 Offline Policy Improvement\n\n')
        fid.write(f'- best_smoke_variant: `{result["best_smoke_variant"]}`\n')
        if smoke_results:
            best_smoke_row = min(smoke_results, key=lambda row: row['induced_seld'])
            fid.write(f'- best_smoke_seld: `{best_smoke_row["induced_seld"]:.6f}`\n')
        if smallval_results:
            fid.write(f'- smallval_variant: `{smallval_results[0]["variant"]}`\n')
            fid.write(f'- smallval_seld: `{smallval_results[0]["induced_seld"]:.6f}`\n')
    print(json.dumps(result, indent=2))


def cmd_package(args):
    smoke = json.load(open(args.smoke_summary_json, 'r', encoding='utf-8')) if args.smoke_summary_json and os.path.isfile(args.smoke_summary_json) else None
    smallval = json.load(open(args.smallval_summary_json, 'r', encoding='utf-8')) if args.smallval_summary_json and os.path.isfile(args.smallval_summary_json) else None
    policy = json.load(open(args.policy_summary_json, 'r', encoding='utf-8')) if args.policy_summary_json and os.path.isfile(args.policy_summary_json) else None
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
    smoke_headroom = bool(smoke and smoke.get('headroom_exists'))
    smallval_headroom = bool(smallval and smallval.get('headroom_exists'))
    best_smoke_policy = None
    best_smallval_policy = None
    if policy and policy.get('smoke_results'):
        best_smoke_policy = min(policy['smoke_results'], key=lambda row: row['induced_seld'])
    if policy and policy.get('smallval_results'):
        best_smallval_policy = min(policy['smallval_results'], key=lambda row: row['induced_seld'])
    smoke_policy_beats_benchmark = bool(best_smoke_policy and refs_smoke.get('task640v2') is not None and float(best_smoke_policy['induced_seld']) < float(refs_smoke['task640v2']))
    smallval_policy_beats_benchmark = bool(best_smallval_policy and refs_smallval.get('task640v2') is not None and float(best_smallval_policy['induced_seld']) <= float(refs_smallval['task640v2']))
    if not smoke_headroom or not smallval_headroom:
        verdict = 'no headroom'
    elif policy is not None and (not smoke_policy_beats_benchmark or (best_smallval_policy is not None and not smallval_policy_beats_benchmark)):
        verdict = 'learning bottleneck'
    else:
        verdict = 'success'
    package = {
        'task': 'task700',
        'purpose': 'ATI-style full-action critic + planner-first offline policy improvement check on top of task640v2_both',
        'smoke_summary': smoke,
        'smallval_summary': smallval,
        'policy_summary': policy,
        'comparison_rows': comparison_rows,
        'headroom_rows': headroom_rows,
        'failure_or_success_verdict': verdict,
        'overall_headroom': smallval_headroom,
        'recommended_next_step': (
            'offline conservative policy improvement may be worth continuing carefully' if verdict == 'success' else (
                'planner headroom exists but policy could not follow it; treat as learning bottleneck and stop before RL'
                if verdict == 'learning bottleneck'
                else 'stop at critic/planner stage; no reliable generalizing headroom was shown'
            )
        ),
    }
    ensure_dir(args.output_root)
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(package, fid, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('# Task700 Package\n\n')
        fid.write(f'- smoke_headroom: `{bool(smoke and smoke.get("headroom_exists"))}`\n')
        fid.write(f'- smallval_headroom: `{bool(smallval and smallval.get("headroom_exists"))}`\n')
        fid.write(f'- smoke_policy_beats_benchmark: `{smoke_policy_beats_benchmark}`\n')
        fid.write(f'- smallval_policy_beats_benchmark: `{smallval_policy_beats_benchmark}`\n')
        fid.write(f'- verdict: `{verdict}`\n')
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
    parser = argparse.ArgumentParser(description='Task700 ATI critic + planner-first pipeline')
    sub = parser.add_subparsers(dest='command', required=True)

    build_features = sub.add_parser('build-features')
    build_features.add_argument('--teacher-task-id', default='612')
    build_features.add_argument('--simulator-path', default='')
    build_features.add_argument('--generated-simulator-path', default='')
    build_features.add_argument('--dataset-path', default='')
    build_features.add_argument('--base-checkpoint', default='')
    build_features.add_argument('--subset-manifest', default='')
    build_features.add_argument('--switch-cost', type=float, default=0.005)
    build_features.add_argument('--device', default='auto')
    build_features.add_argument('--output-path', required=True)
    build_features.add_argument('--summary-json', required=True)
    build_features.add_argument('--summary-md', required=True)
    build_features.add_argument('--summary-csv', required=True)
    build_features.set_defaults(func=cmd_build_features)

    build_targets = sub.add_parser('build-targets')
    build_targets.add_argument('--teacher-task-id', default='612')
    build_targets.add_argument('--feature-path', required=True)
    build_targets.add_argument('--gamma', type=float, default=0.9)
    build_targets.add_argument('--horizons', default='1,3,5')
    build_targets.add_argument('--output-path', required=True)
    build_targets.add_argument('--summary-json', required=True)
    build_targets.add_argument('--summary-md', required=True)
    build_targets.add_argument('--summary-csv', required=True)
    build_targets.set_defaults(func=cmd_build_targets)

    train_critic = sub.add_parser('train-critic')
    train_critic.add_argument('--teacher-task-id', default='612')
    train_critic.add_argument('--target-path', required=True)
    train_critic.add_argument('--device', default='auto')
    train_critic.add_argument('--hidden-dim', type=int, default=128)
    train_critic.add_argument('--batch-size', type=int, default=256)
    train_critic.add_argument('--max-epochs', type=int, default=8)
    train_critic.add_argument('--lr', type=float, default=1e-3)
    train_critic.add_argument('--weight-decay', type=float, default=1e-4)
    train_critic.add_argument('--rank-weight', type=float, default=0.25)
    train_critic.add_argument('--pair-margin', type=float, default=PAIR_MARGIN)
    train_critic.add_argument('--horizon', type=int, default=TARGET_HORIZON)
    train_critic.add_argument('--checkpoint-path', required=True)
    train_critic.add_argument('--summary-json', required=True)
    train_critic.add_argument('--summary-md', required=True)
    train_critic.add_argument('--per-action-rank-corr-csv', required=True)
    train_critic.add_argument('--critic-calibration-csv', required=True)
    train_critic.set_defaults(func=cmd_train_critic)

    plan = sub.add_parser('plan')
    plan.add_argument('--teacher-task-id', default='612')
    plan.add_argument('--run-mode', default='smoke')
    plan.add_argument('--target-path', required=True)
    plan.add_argument('--critic-checkpoint', default='')
    plan.add_argument('--device', default='auto')
    plan.add_argument('--evaluator-job-id', default='oracle612')
    plan.add_argument('--output-root', required=True)
    plan.add_argument('--policy-eval-root', required=True)
    plan.add_argument('--summary-json', required=True)
    plan.add_argument('--summary-md', required=True)
    plan.add_argument('--summary-csv', required=True)
    plan.add_argument('--plan-payload-path', required=True)
    plan.add_argument('--per-action-advantage-stats-csv', required=True)
    plan.add_argument('--per-action-rank-corr-csv', required=True)
    plan.add_argument('--critic-calibration-csv', required=True)
    plan.add_argument('--file-level-leaderboard-csv', required=True)
    plan.add_argument('--planner-vs-base-confusion-csv', required=True)
    plan.add_argument('--task634-ref-summary', default='')
    plan.add_argument('--task635-ref-summary', default='')
    plan.add_argument('--task636-ref-summary', default='')
    plan.add_argument('--task639v3-ref-summary', default='')
    plan.add_argument('--task640v3-ref-summary', default='')
    plan.add_argument('--task640v2-ref-summary', default='')
    plan.set_defaults(func=cmd_plan)

    train_policy = sub.add_parser('train-policy')
    train_policy.add_argument('--teacher-task-id', default='612')
    train_policy.add_argument('--target-path', required=True)
    train_policy.add_argument('--smallval-target-path', default='')
    train_policy.add_argument('--device', default='auto')
    train_policy.add_argument('--hidden-dim', type=int, default=128)
    train_policy.add_argument('--batch-size', type=int, default=256)
    train_policy.add_argument('--max-epochs', type=int, default=6)
    train_policy.add_argument('--lr', type=float, default=1e-3)
    train_policy.add_argument('--weight-decay', type=float, default=1e-4)
    train_policy.add_argument('--horizon', type=int, default=1)
    train_policy.add_argument('--delta-scale', type=float, default=1.0)
    train_policy.add_argument('--evaluator-job-id', default='oracle612')
    train_policy.add_argument('--policy-model-root', required=True)
    train_policy.add_argument('--policy-eval-root', required=True)
    train_policy.add_argument('--smoke-results-csv', required=True)
    train_policy.add_argument('--smallval-results-csv', required=True)
    train_policy.add_argument('--summary-json', required=True)
    train_policy.add_argument('--summary-md', required=True)
    train_policy.set_defaults(func=cmd_train_policy)

    package = sub.add_parser('package')
    package.add_argument('--teacher-task-id', default='612')
    package.add_argument('--output-root', required=True)
    package.add_argument('--smoke-summary-json', default='')
    package.add_argument('--smallval-summary-json', default='')
    package.add_argument('--policy-summary-json', default='')
    package.set_defaults(func=cmd_package)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
