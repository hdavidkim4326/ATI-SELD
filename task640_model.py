import csv
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from task63_policy import ensure_dir


EPS = 1e-8


TASK640_BASE_STATE_VARIANTS = {'task640_base', 'task641_base'}


def state_variant_defaults(state_variant):
    state_variant = str(state_variant or 'task640_base')
    defaults = {
        'task640_base': {
            'description': 'local FOA patch (mel+IV) + cheap summaries + previous yaw conditioning',
            'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context'],
            'feature_notes': [
                'Current task640 baseline context: current summary stats, current dir_hist, one-step deltas, and previous yaw conditioning.',
            ],
        },
        'task641_base': {
            'description': 'task640v2_both baseline state re-run: local FOA patch + cheap summaries + previous yaw conditioning',
            'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context'],
            'feature_notes': [
                'State is identical to task640v2_both and serves as the re-run baseline for task641 state ablation.',
            ],
        },
        'task641_histdelta': {
            'description': 'task640 base state + recent directional-histogram change summaries',
            'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context', 'hist_temporal_change'],
            'feature_notes': [
                'Adds recent 3-step directional histogram mean-abs-change and variance so the model can detect unstable vs stable direction fields.',
                'Hypothesis: hold is more appropriate when current directional evidence is drifting only slightly or remaining locally stable.',
            ],
        },
        'task641_alignonly': {
            'description': 'task640 base state + previous-yaw alignment features',
            'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context', 'prev_yaw_alignment'],
            'feature_notes': [
                'Adds dominant-direction vs previous-yaw alignment, histogram-peak vs previous-yaw alignment, and support mass around previous yaw.',
                'Hypothesis: hold should become easier to recognize when current evidence is already aligned with the previous yaw.',
            ],
        },
        'task641_fullstate': {
            'description': 'task640 base state + histogram temporal change + previous-yaw alignment + ambiguity/energy/confidence trends',
            'feature_groups': ['patch', 'obs', 'dir_hist', 'current_delta', 'prev_context', 'hist_temporal_change', 'prev_yaw_alignment', 'trend_features'],
            'feature_notes': [
                'Combines recent directional histogram dynamics, previous-yaw alignment cues, and ambiguity/energy/confidence trend summaries.',
                'Hypothesis: under-hold is partly caused by insufficient temporal context about whether the scene is actually changing or merely noisy.',
            ],
        },
    }
    if state_variant not in defaults:
        raise ValueError('unsupported state_variant: {}'.format(state_variant))
    result = dict(defaults[state_variant])
    result['state_variant'] = state_variant
    return result


def wrap_angle_rad(angle):
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def circular_bin_error(pred_bins, target_bins, nb_bins):
    pred_bins = np.asarray(pred_bins, dtype=np.int64)
    target_bins = np.asarray(target_bins, dtype=np.int64)
    diff = np.abs(pred_bins - target_bins)
    return np.minimum(diff, nb_bins - diff)


def compute_switch_rate(action_ids):
    action_ids = np.asarray(action_ids, dtype=np.int64)
    if action_ids.size <= 1:
        return 0.0
    return float(np.mean(action_ids[1:] != action_ids[:-1]))


def yaw_deg_to_bin(yaw_deg, bin_step_deg, nb_bins):
    yaw_deg = float(((float(yaw_deg) + 180.0) % 360.0) - 180.0)
    yaw_bin = int(np.floor((yaw_deg + 180.0) / max(float(bin_step_deg), EPS)))
    return min(max(yaw_bin, 0), int(nb_bins) - 1)


def soft_target_from_utility(utility_raw, temperature=0.25):
    utility_raw = np.asarray(utility_raw, dtype=np.float32)
    mean = float(np.mean(utility_raw))
    std = float(np.std(utility_raw))
    z = (utility_raw - mean) / max(std, EPS)
    scaled = z / max(float(temperature), EPS)
    scaled = scaled - float(np.max(scaled))
    prob = np.exp(scaled)
    prob = prob / (float(np.sum(prob)) + EPS)
    return prob.astype(np.float32)


def compute_prev_yaw_teacher_top1_distance_bins(file_entry, seg_idx, prev_idx, meta):
    top1_action = int(file_entry['task640_teacher_top1_action'][int(seg_idx), int(prev_idx)])
    prev_bin = int(file_entry['task640_prev_yaw_bin'][int(prev_idx)])
    if top1_action == 0:
        return 0.0
    action_yaw_deg = float(meta['task640_action_yaw_deg'][top1_action])
    action_bin = yaw_deg_to_bin(action_yaw_deg, meta['bin_step_deg'], meta['nb_bins'])
    return float(np.minimum(abs(action_bin - prev_bin), int(meta['nb_bins']) - abs(action_bin - prev_bin)))


def task640_hold_activation_flag(
    top1_action,
    hold_near_best,
    top1_margin,
    top1_hold_margin,
    ambiguity,
    prev_yaw_distance_bins,
    objective_name='base',
    objective_config=None,
):
    objective_name = str(objective_name or 'base')
    cfg = dict(objective_config or {})
    if int(top1_action) == 0 or int(hold_near_best) != 1:
        return 0
    if objective_name == 'task640v3':
        return 1
    if objective_name != 'task640v3_conditional':
        return 0

    rule = str(cfg.get('conditional_rule', 'strict_margin'))
    top1_margin = float(top1_margin)
    top1_hold_margin = float(top1_hold_margin)
    ambiguity = float(ambiguity)
    prev_yaw_distance_bins = float(prev_yaw_distance_bins)

    if rule == 'strict_margin':
        return int(
            top1_hold_margin <= float(cfg.get('cond_hold_margin', 0.006))
            and top1_margin <= float(cfg.get('cond_tie_margin', 0.002))
        )
    if rule == 'ambiguity_gated':
        return int(
            top1_hold_margin <= float(cfg.get('cond_hold_margin', 0.006))
            and ambiguity >= float(cfg.get('cond_ambiguity_thresh', 1.008))
        )
    if rule == 'local_rotation_gated':
        return int(
            top1_hold_margin <= float(cfg.get('cond_hold_margin', 0.006))
            and prev_yaw_distance_bins <= float(cfg.get('cond_prev_yaw_dist_max', 3.0))
        )
    raise ValueError('unsupported conditional_rule: {}'.format(rule))


def task640_target_from_utility(
    utility_raw,
    top1_action,
    hold_near_best,
    top1_margin=0.0,
    top1_hold_margin=0.0,
    ambiguity=0.0,
    prev_yaw_distance_bins=0.0,
    objective_name='base',
    objective_config=None,
    temperature=0.25,
):
    objective_name = str(objective_name or 'base')
    cfg = objective_config or {}
    base_prob = soft_target_from_utility(utility_raw, temperature=temperature)
    if objective_name not in ('task640v3', 'task640v3_conditional'):
        return base_prob
    hold_activation = task640_hold_activation_flag(
        top1_action=top1_action,
        hold_near_best=hold_near_best,
        top1_margin=top1_margin,
        top1_hold_margin=top1_hold_margin,
        ambiguity=ambiguity,
        prev_yaw_distance_bins=prev_yaw_distance_bins,
        objective_name=objective_name,
        objective_config=cfg,
    )
    if int(hold_activation) != 1:
        return base_prob

    gamma_hold = float(cfg.get('target_gamma_hold', 0.6))
    template_top1 = float(cfg.get('target_template_top1', 0.45))
    template_hold = float(cfg.get('target_template_hold', 0.35))
    shaped = np.zeros_like(base_prob, dtype=np.float32)
    shaped[0] = template_hold
    shaped[int(top1_action)] = template_top1
    rest_ids = [idx for idx in range(base_prob.shape[0]) if idx not in (0, int(top1_action))]
    rest_mass = max(0.0, 1.0 - template_hold - template_top1)
    if rest_ids and rest_mass > 0.0:
        rest_base = np.asarray([base_prob[idx] for idx in rest_ids], dtype=np.float32)
        rest_sum = float(np.sum(rest_base))
        if rest_sum <= EPS:
            rest_probs = np.full((len(rest_ids),), 1.0 / float(len(rest_ids)), dtype=np.float32)
        else:
            rest_probs = rest_base / rest_sum
        for idx, prob in zip(rest_ids, rest_probs.tolist()):
            shaped[idx] = float(rest_mass) * float(prob)
    mixed = (1.0 - gamma_hold) * base_prob + gamma_hold * shaped
    mixed = mixed / (float(np.sum(mixed)) + EPS)
    return mixed.astype(np.float32)


def action_meta_from_dataset(meta):
    return {
        'names': list(meta['task640_action_names']),
        'yaw_deg': np.asarray(meta['task640_action_yaw_deg'], dtype=np.float32),
        'yaw_rad': np.asarray(meta['task640_action_yaw_rad'], dtype=np.float32),
        'is_hold': np.asarray(meta['task640_action_is_hold'], dtype=np.int64),
    }


def prev_yaw_candidates_from_meta(meta):
    return {
        'yaw_deg': np.asarray(meta['task640_prev_yaw_deg'], dtype=np.float32),
        'yaw_rad': np.asarray(meta['task640_prev_yaw_rad'], dtype=np.float32),
    }


def previous_yaw_index(prev_yaw_rad, prev_yaw_candidates_rad):
    prev_yaw_rad = float(prev_yaw_rad)
    diffs = np.asarray([abs(wrap_angle_rad(prev_yaw_rad - cand)) for cand in prev_yaw_candidates_rad], dtype=np.float32)
    return int(np.argmin(diffs))


def apply_absolute_action(action_id, prev_yaw_rad, action_meta, bin_step_deg, nb_bins):
    action_id = int(action_id)
    if int(action_meta['is_hold'][action_id]) == 1:
        yaw_rad = float(prev_yaw_rad)
    else:
        yaw_rad = float(action_meta['yaw_rad'][action_id])
    yaw_deg = float(np.rad2deg(yaw_rad))
    yaw_bin = yaw_deg_to_bin(yaw_deg, bin_step_deg, nb_bins)
    return yaw_rad, yaw_deg, yaw_bin


def yaw_bin_center_rad(bin_idx, meta):
    bin_idx = int(bin_idx)
    bin_step_deg = float(meta['bin_step_deg'])
    yaw_deg = -180.0 + (float(bin_idx) + 0.5) * bin_step_deg
    return float(np.deg2rad(yaw_deg))


def recent_slice(arr, seg_idx, length=3):
    seg_idx = int(seg_idx)
    start = max(0, seg_idx - int(length) + 1)
    return np.asarray(arr[start:seg_idx + 1], dtype=np.float32)


def angle_from_sincos_pair(pair):
    pair = np.asarray(pair, dtype=np.float32)
    return float(np.arctan2(float(pair[0]), float(pair[1]) + EPS))


def angle_features(delta_rad):
    delta_rad = wrap_angle_rad(delta_rad)
    return np.asarray([
        np.sin(delta_rad),
        np.cos(delta_rad),
        abs(delta_rad) / np.pi,
    ], dtype=np.float32)


def weighted_hist_support(hist, center_idx):
    hist = np.asarray(hist, dtype=np.float32)
    n = int(hist.shape[0])
    center_idx = int(center_idx) % max(n, 1)
    if n <= 0:
        return 0.0
    left = (center_idx - 1) % n
    right = (center_idx + 1) % n
    return float(hist[center_idx] + 0.5 * hist[left] + 0.5 * hist[right])


def hist_temporal_features(file_entry, seg_idx):
    hist_window = recent_slice(file_entry['dir_hist'], seg_idx, length=4)
    if hist_window.shape[0] <= 1:
        mean_abs_delta = np.zeros((hist_window.shape[-1],), dtype=np.float32)
    else:
        mean_abs_delta = np.mean(np.abs(np.diff(hist_window, axis=0)), axis=0).astype(np.float32)
    hist_var = np.var(hist_window, axis=0).astype(np.float32)
    return mean_abs_delta, hist_var


def trend_features(file_entry, seg_idx):
    obs = np.asarray(file_entry['obs'], dtype=np.float32)
    ambiguity = np.asarray(file_entry['ambiguity'], dtype=np.float32)
    l3_conf = np.asarray(file_entry['l3_conf'], dtype=np.float32)
    seg_energy = obs[:, 8]
    amb_window = recent_slice(ambiguity, seg_idx, length=4)
    conf_window = recent_slice(l3_conf, seg_idx, length=4)
    energy_window = recent_slice(seg_energy, seg_idx, length=4)

    def delta_and_trend(window):
        if window.shape[0] <= 1:
            return 0.0, 0.0
        delta = float(window[-1] - window[-2])
        trend = float(np.mean(np.diff(window)))
        return delta, trend

    amb_delta, amb_trend = delta_and_trend(amb_window)
    conf_delta, conf_trend = delta_and_trend(conf_window)
    energy_delta, energy_trend = delta_and_trend(energy_window)
    return np.asarray([
        amb_delta,
        amb_trend,
        conf_delta,
        conf_trend,
        energy_delta,
        energy_trend,
    ], dtype=np.float32)


def prev_yaw_alignment_features(file_entry, seg_idx, prev_idx, meta):
    dir_hist = np.asarray(file_entry['dir_hist'][seg_idx], dtype=np.float32)
    prev_yaw_rad = float(file_entry['task640_prev_yaw_rad'][prev_idx])
    prev_yaw_bin = int(file_entry['task640_prev_yaw_bin'][prev_idx])
    dom_angle = angle_from_sincos_pair(file_entry['dominant_doa'][seg_idx])
    peak_bin = int(np.argmax(dir_hist))
    peak_angle = yaw_bin_center_rad(peak_bin, meta)
    prev_support = weighted_hist_support(dir_hist, prev_yaw_bin)
    peak_support = weighted_hist_support(dir_hist, peak_bin)
    prev_seg_idx = max(int(seg_idx) - 1, 0)
    prev_hist = np.asarray(file_entry['dir_hist'][prev_seg_idx], dtype=np.float32)
    prev_support_prev = weighted_hist_support(prev_hist, prev_yaw_bin)
    dom_peak_gap = wrap_angle_rad(dom_angle - peak_angle)
    return np.concatenate([
        angle_features(dom_angle - prev_yaw_rad),
        angle_features(peak_angle - prev_yaw_rad),
        np.asarray([
            prev_support,
            prev_support - prev_support_prev,
            peak_support,
        ], dtype=np.float32),
        angle_features(dom_peak_gap),
    ], axis=0).astype(np.float32)


def iv_temporal_features(file_entry, seg_idx):
    dom = np.asarray(file_entry['dominant_doa'], dtype=np.float32)
    dom_window = recent_slice(dom, seg_idx, length=4)
    if dom_window.shape[0] <= 1:
        return np.zeros((5,), dtype=np.float32)
    ang = np.asarray([angle_from_sincos_pair(row) for row in dom_window], dtype=np.float32)
    diffs = np.asarray([wrap_angle_rad(float(ang[idx + 1] - ang[idx])) for idx in range(len(ang) - 1)], dtype=np.float32)
    current_diff = float(diffs[-1]) if diffs.size else 0.0
    prev_vec = dom_window[-2]
    curr_vec = dom_window[-1]
    cos_sim = float(np.dot(prev_vec, curr_vec) / (np.linalg.norm(prev_vec) * np.linalg.norm(curr_vec) + EPS))
    return np.asarray([
        current_diff,
        abs(current_diff) / np.pi,
        float(np.mean(np.abs(diffs))) / np.pi,
        float(np.var(diffs)) if diffs.size > 1 else 0.0,
        cos_sim,
    ], dtype=np.float32)


def build_context_vector(file_entry, seg_idx, prev_idx, meta, state_variant='task640_base', state_config=None):
    seg_idx = int(seg_idx)
    prev_idx = int(prev_idx)
    state_variant = str(state_variant or 'task640_base')
    obs = np.asarray(file_entry['obs'][seg_idx], dtype=np.float32)
    dir_hist = np.asarray(file_entry['dir_hist'][seg_idx], dtype=np.float32)
    dir_hist_delta = np.asarray(file_entry['task640_dir_hist_delta'][seg_idx], dtype=np.float32)
    iv_dir_change = np.asarray([file_entry['task640_iv_dir_change'][seg_idx]], dtype=np.float32)
    seg_energy_delta = np.asarray([file_entry['task640_seg_energy_delta'][seg_idx]], dtype=np.float32)
    curr_l3_conf = np.asarray([file_entry['l3_conf'][seg_idx]], dtype=np.float32)
    prev_seg_idx = max(seg_idx - 1, 0)
    prev_ambiguity = np.asarray([file_entry['ambiguity'][prev_seg_idx] if seg_idx > 0 else 0.0], dtype=np.float32)
    prev_l3_conf = np.asarray([file_entry['l3_conf'][prev_seg_idx] if seg_idx > 0 else 0.0], dtype=np.float32)
    prev_dom_doa = np.asarray(file_entry['dominant_doa'][prev_seg_idx] if seg_idx > 0 else np.zeros((2,), dtype=np.float32), dtype=np.float32)
    prev_yaw_rad = float(file_entry['task640_prev_yaw_rad'][prev_idx])
    prev_yaw_sincos = np.asarray([np.sin(prev_yaw_rad), np.cos(prev_yaw_rad)], dtype=np.float32)
    prev_yaw_onehot = np.zeros((len(file_entry['task640_prev_yaw_rad']),), dtype=np.float32)
    prev_yaw_onehot[prev_idx] = 1.0
    base_parts = [
        obs,
        dir_hist,
        dir_hist_delta,
        iv_dir_change,
        seg_energy_delta,
        curr_l3_conf,
        prev_ambiguity,
        prev_l3_conf,
        prev_dom_doa,
        prev_yaw_sincos,
        prev_yaw_onehot,
    ]

    extra_parts = []
    if state_variant == 'task641_histdelta':
        hist_abs_delta_mean, hist_var = hist_temporal_features(file_entry, seg_idx)
        extra_parts.extend([hist_abs_delta_mean, hist_var])
    elif state_variant == 'task641_alignonly':
        extra_parts.append(prev_yaw_alignment_features(file_entry, seg_idx, prev_idx, meta))
    elif state_variant == 'task641_fullstate':
        hist_abs_delta_mean, hist_var = hist_temporal_features(file_entry, seg_idx)
        extra_parts.extend([
            hist_abs_delta_mean,
            hist_var,
            prev_yaw_alignment_features(file_entry, seg_idx, prev_idx, meta),
            trend_features(file_entry, seg_idx),
            iv_temporal_features(file_entry, seg_idx),
        ])
    elif state_variant not in TASK640_BASE_STATE_VARIANTS:
        raise ValueError('unsupported state_variant: {}'.format(state_variant))

    return np.concatenate(base_parts + extra_parts, axis=0).astype(np.float32)


def context_feature_names(meta, state_variant='task640_base'):
    state_variant = str(state_variant or 'task640_base')
    obs_names = list(meta['obs_names'])
    dir_dim = int(meta['dir_hist_dim'])
    names = list(obs_names)
    names.extend(['dir_hist_{:02d}'.format(idx) for idx in range(dir_dim)])
    names.extend(['dir_hist_delta_{:02d}'.format(idx) for idx in range(dir_dim)])
    names.extend([
        'iv_dir_change',
        'seg_energy_delta',
        'curr_l3_conf',
        'prev_ambiguity',
        'prev_l3_conf',
        'prev_dom_doa_sin',
        'prev_dom_doa_cos',
        'prev_yaw_sin',
        'prev_yaw_cos',
    ])
    names.extend(['prev_yaw_onehot_{:02d}'.format(idx) for idx in range(len(meta['task640_prev_yaw_rad']))])
    if state_variant == 'task641_histdelta':
        names.extend(['hist_recent_abs_delta_mean_{:02d}'.format(idx) for idx in range(dir_dim)])
        names.extend(['hist_recent_var_{:02d}'.format(idx) for idx in range(dir_dim)])
    elif state_variant == 'task641_alignonly':
        names.extend([
            'dom_prev_yaw_sin', 'dom_prev_yaw_cos', 'dom_prev_yaw_abs',
            'peak_prev_yaw_sin', 'peak_prev_yaw_cos', 'peak_prev_yaw_abs',
            'prev_yaw_support', 'prev_yaw_support_delta', 'peak_support',
            'dom_peak_sin', 'dom_peak_cos', 'dom_peak_abs',
        ])
    elif state_variant == 'task641_fullstate':
        names.extend(['hist_recent_abs_delta_mean_{:02d}'.format(idx) for idx in range(dir_dim)])
        names.extend(['hist_recent_var_{:02d}'.format(idx) for idx in range(dir_dim)])
        names.extend([
            'dom_prev_yaw_sin', 'dom_prev_yaw_cos', 'dom_prev_yaw_abs',
            'peak_prev_yaw_sin', 'peak_prev_yaw_cos', 'peak_prev_yaw_abs',
            'prev_yaw_support', 'prev_yaw_support_delta', 'peak_support',
            'dom_peak_sin', 'dom_peak_cos', 'dom_peak_abs',
            'ambiguity_delta', 'ambiguity_trend_mean',
            'conf_delta', 'conf_trend_mean',
            'energy_delta_recent', 'energy_trend_mean',
            'iv_angle_delta', 'iv_angle_delta_abs', 'iv_angle_vel_mean_abs', 'iv_angle_vel_var', 'iv_prev_curr_cos',
        ])
    return names


class Task640FlatDataset(Dataset):
    def __init__(self, dataset_payload, split_name='train', utility_temperature=0.25, objective_name='base', objective_config=None, state_variant='task640_base', state_config=None):
        self.meta = dataset_payload['meta']
        self.files = dataset_payload['files']
        self.split_name = split_name
        self.utility_temperature = float(utility_temperature)
        self.objective_name = str(objective_name or 'base')
        self.objective_config = dict(objective_config or {})
        self.state_variant = str(state_variant or 'task640_base')
        self.state_config = dict(state_config or {})
        self.samples = []
        for file_id, file_entry in self.files.items():
            if file_entry['split'] != split_name:
                continue
            nb_segments = int(file_entry['task640_patch'].shape[0])
            nb_prev = int(file_entry['task640_prev_yaw_rad'].shape[0])
            for seg_idx in range(nb_segments):
                for prev_idx in range(nb_prev):
                    self.samples.append((file_id, seg_idx, prev_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        file_id, seg_idx, prev_idx = self.samples[index]
        file_entry = self.files[file_id]
        patch = np.asarray(file_entry['task640_patch'][seg_idx], dtype=np.float32)
        context = build_context_vector(
            file_entry,
            seg_idx,
            prev_idx,
            self.meta,
            state_variant=self.state_variant,
            state_config=self.state_config,
        )
        utility_raw = np.asarray(file_entry['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32)
        top1_action = int(file_entry['task640_teacher_top1_action'][seg_idx, prev_idx])
        top2_action = int(file_entry['task640_teacher_top2_action'][seg_idx, prev_idx])
        hold_near_best = int(file_entry['task640_hold_near_best'][seg_idx, prev_idx])
        top1_margin = float(file_entry['task640_teacher_top1_margin'][seg_idx, prev_idx])
        top1_hold_margin = float(file_entry['task640_teacher_top1_hold_margin'][seg_idx, prev_idx])
        ambiguity = float(file_entry['ambiguity'][seg_idx])
        prev_yaw_distance_bins = compute_prev_yaw_teacher_top1_distance_bins(file_entry, seg_idx, prev_idx, self.meta)
        hold_activation = int(task640_hold_activation_flag(
            top1_action=top1_action,
            hold_near_best=hold_near_best,
            top1_margin=top1_margin,
            top1_hold_margin=top1_hold_margin,
            ambiguity=ambiguity,
            prev_yaw_distance_bins=prev_yaw_distance_bins,
            objective_name=self.objective_name,
            objective_config=self.objective_config,
        ))
        target_prob = task640_target_from_utility(
            utility_raw=utility_raw,
            top1_action=top1_action,
            hold_near_best=hold_near_best,
            top1_margin=top1_margin,
            top1_hold_margin=top1_hold_margin,
            ambiguity=ambiguity,
            prev_yaw_distance_bins=prev_yaw_distance_bins,
            objective_name=self.objective_name,
            objective_config=self.objective_config,
            temperature=self.utility_temperature,
        )
        best_gain = float(file_entry['task640_best_gain'][seg_idx, prev_idx])
        return {
            'file_id': file_id,
            'seg_idx': int(seg_idx),
            'prev_idx': int(prev_idx),
            'patch': torch.from_numpy(patch),
            'context': torch.from_numpy(context),
            'target_prob': torch.from_numpy(target_prob),
            'target_top1': torch.tensor(top1_action, dtype=torch.long),
            'target_top2': torch.tensor(top2_action, dtype=torch.long),
            'hold_near_best': torch.tensor(hold_near_best, dtype=torch.float32),
            'teacher_top1_margin': torch.tensor(top1_margin, dtype=torch.float32),
            'teacher_top1_hold_margin': torch.tensor(top1_hold_margin, dtype=torch.float32),
            'teacher_best_gain': torch.tensor(best_gain, dtype=torch.float32),
            'ambiguity': torch.tensor(ambiguity, dtype=torch.float32),
            'teacher_prev_yaw_distance_bins': torch.tensor(prev_yaw_distance_bins, dtype=torch.float32),
            'hold_activation': torch.tensor(hold_activation, dtype=torch.float32),
            'utility_raw': torch.from_numpy(utility_raw),
        }


class PatchEncoder(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(7, 24, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(24, 32, kernel_size=5, padding=2)
        self.norm1 = nn.BatchNorm1d(24)
        self.norm2 = nn.BatchNorm1d(32)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(input_size=32 * 16, hidden_size=hidden_dim, num_layers=1, batch_first=True)

    def forward(self, patch):
        batch_size, frames, channels, mel_bins = patch.shape
        x = patch.reshape(batch_size * frames, channels, mel_bins)
        x = self.dropout(F.relu(self.norm1(self.conv1(x))))
        x = self.dropout(F.relu(self.norm2(self.conv2(x))))
        x = F.adaptive_avg_pool1d(x, 16)
        x = x.reshape(batch_size, frames, -1)
        _, hidden = self.gru(x)
        return hidden[-1]


class Task640Model(nn.Module):
    def __init__(self, context_dim, nb_actions, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.patch_encoder = PatchEncoder(hidden_dim=hidden_dim, dropout=dropout)
        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, nb_actions),
        )

    def forward(self, patch, context):
        patch_feat = self.patch_encoder(patch)
        context_feat = self.context_mlp(context)
        fused = torch.cat([patch_feat, context_feat], dim=-1)
        return self.head(fused)


@dataclass
class RolloutResult:
    file_id: str
    rows: list
    pred_action_ids: list
    target_action_ids: list
    pred_yaw_rad: list
    target_yaw_rad: list
    pred_yaw_bins: list
    target_yaw_bins: list
    pred_score_entropy: list
    pred_scores: list
    teacher_utility_raw: list
    teacher_top1_margin: list
    teacher_top1_hold_margin: list
    teacher_hold_near_best: list
    teacher_hold_activation: list
    teacher_top2_action_ids: list
    teacher_best_gain: list
    teacher_ambiguity: list
    teacher_prev_yaw_distance_bins: list


def rollout_file(model, file_id, file_entry, meta, device, switch_cost=0.0, objective_name='base', objective_config=None, state_variant='task640_base', state_config=None):
    model.eval()
    action_meta = action_meta_from_dataset(meta)
    prev_meta = prev_yaw_candidates_from_meta(meta)
    nb_bins = int(meta['nb_bins'])
    bin_step_deg = float(meta['bin_step_deg'])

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

    for seg_idx in range(int(file_entry['task640_patch'].shape[0])):
        prev_idx = previous_yaw_index(prev_yaw_rad, prev_meta['yaw_rad'])
        patch = torch.from_numpy(np.asarray(file_entry['task640_patch'][seg_idx], dtype=np.float32)).unsqueeze(0).to(device)
        context = torch.from_numpy(build_context_vector(
            file_entry,
            seg_idx,
            prev_idx,
            meta,
            state_variant=state_variant,
            state_config=state_config,
        )).unsqueeze(0).to(device)
        with torch.no_grad():
            score = model(patch, context)[0].detach().cpu().numpy().astype(np.float32)
        penalized = np.array(score, copy=True)
        for action_id in range(len(action_meta['names'])):
            if action_id != prev_action_id:
                penalized[action_id] -= float(switch_cost)
        action_id = int(np.argmax(penalized))
        yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(action_id, prev_yaw_rad, action_meta, bin_step_deg, nb_bins)
        target_action = int(file_entry['task640_teacher_top1_action'][seg_idx, prev_idx])
        teacher_top1_margin = float(file_entry['task640_teacher_top1_margin'][seg_idx, prev_idx])
        teacher_top1_hold_margin = float(file_entry['task640_teacher_top1_hold_margin'][seg_idx, prev_idx])
        teacher_hold_nb = int(file_entry['task640_hold_near_best'][seg_idx, prev_idx])
        teacher_ambiguity_now = float(file_entry['ambiguity'][seg_idx])
        teacher_prev_dist = compute_prev_yaw_teacher_top1_distance_bins(file_entry, seg_idx, prev_idx, meta)
        teacher_hold_activation_now = int(task640_hold_activation_flag(
            top1_action=target_action,
            hold_near_best=teacher_hold_nb,
            top1_margin=teacher_top1_margin,
            top1_hold_margin=teacher_top1_hold_margin,
            ambiguity=teacher_ambiguity_now,
            prev_yaw_distance_bins=teacher_prev_dist,
            objective_name=objective_name,
            objective_config=objective_config,
        ))
        target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
            target_action,
            float(file_entry['task640_prev_yaw_rad'][prev_idx]),
            action_meta,
            bin_step_deg,
            nb_bins,
        )
        prob = np.exp(score - float(np.max(score)))
        prob = prob / (float(np.sum(prob)) + EPS)
        entropy = float(-(prob * np.log2(prob + EPS)).sum())
        row = {
            'file_id': file_id,
            'segment_idx': int(file_entry['segment_idx'][seg_idx]),
            'start_label_frame': int(file_entry['start_label_frame'][seg_idx]),
            'start_time_s': float(file_entry['start_time_s'][seg_idx]),
            'duration_frames': int(file_entry['duration_frames'][seg_idx]),
            'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
            'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
            'chosen_action_id': int(action_id),
            'chosen_action': action_meta['names'][action_id],
            'target_action_id': int(target_action),
            'target_action': action_meta['names'][target_action],
            'yaw_rad': float(yaw_rad),
            'yaw_deg': float(yaw_deg),
            'yaw_bin': int(yaw_bin),
            'target_yaw_rad': float(target_yaw_ref),
            'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
            'target_yaw_bin': int(target_yaw_bin_ref),
            'top1_top2_margin': teacher_top1_margin,
            'top1_hold_margin': teacher_top1_hold_margin,
            'hold_near_best': teacher_hold_nb,
            'conditional_hold_activation': teacher_hold_activation_now,
            'pred_entropy': entropy,
        }
        for action_name, action_score in zip(action_meta['names'], score.tolist()):
            row['score_{}'.format(action_name)] = float(action_score)
        rows.append(row)
        pred_action_ids.append(action_id)
        target_action_ids.append(target_action)
        pred_yaw_rad.append(float(yaw_rad))
        target_yaw_rad.append(float(file_entry['teacher_yaw_rad'][seg_idx]))
        pred_yaw_bins.append(int(yaw_bin))
        target_yaw_bins.append(int(file_entry['teacher_yaw_bin'][seg_idx]))
        pred_entropy.append(entropy)
        pred_scores.append(np.asarray(score, dtype=np.float32))
        teacher_utility_raw.append(np.asarray(file_entry['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32))
        teacher_margin.append(teacher_top1_margin)
        teacher_hold_margin.append(teacher_top1_hold_margin)
        teacher_hold_near_best.append(teacher_hold_nb)
        teacher_hold_activation.append(teacher_hold_activation_now)
        teacher_top2_action_ids.append(int(file_entry['task640_teacher_top2_action'][seg_idx, prev_idx]))
        teacher_best_gain.append(float(file_entry['task640_best_gain'][seg_idx, prev_idx]))
        teacher_ambiguity.append(teacher_ambiguity_now)
        teacher_prev_yaw_distance_bins.append(teacher_prev_dist)
        prev_action_id = action_id
        prev_yaw_rad = float(yaw_rad)

    return RolloutResult(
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
    )


def export_rollouts(rollout_dir, rollout_results):
    ensure_dir(rollout_dir)
    for result in rollout_results:
        if not result.rows:
            continue
        path = os.path.join(rollout_dir, '{}.csv'.format(result.file_id))
        with open(path, 'w', encoding='utf-8', newline='') as fid:
            writer = csv.DictWriter(fid, fieldnames=list(result.rows[0].keys()))
            writer.writeheader()
            for row in result.rows:
                writer.writerow(row)


def compute_pairwise_ordering_accuracy(pred_scores, teacher_scores, pair_margin=1e-6):
    total = 0
    correct = 0
    nb_actions = int(len(pred_scores))
    for left in range(nb_actions):
        for right in range(left + 1, nb_actions):
            teacher_diff = float(teacher_scores[left] - teacher_scores[right])
            if abs(teacher_diff) <= float(pair_margin):
                continue
            pred_diff = float(pred_scores[left] - pred_scores[right])
            total += 1
            if teacher_diff > 0.0:
                correct += int(pred_diff > 0.0)
            else:
                correct += int(pred_diff < 0.0)
    return (float(correct) / float(total)) if total > 0 else None


def compute_hold_vs_bad_accuracy(pred_scores, teacher_scores, hold_bad_gap=0.02):
    hold_score_teacher = float(teacher_scores[0])
    hold_score_pred = float(pred_scores[0])
    total = 0
    correct = 0
    for action_id in range(1, len(teacher_scores)):
        if hold_score_teacher - float(teacher_scores[action_id]) >= float(hold_bad_gap):
            total += 1
            correct += int(hold_score_pred > float(pred_scores[action_id]))
    return (float(correct) / float(total)) if total > 0 else None


def mean_or_none(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarize_rollouts(rollout_results, meta, objective_name='base', objective_config=None, utility_temperature=0.25):
    nb_bins = int(meta['nb_bins'])
    action_names = list(meta['task640_action_names'])
    objective_name = str(objective_name or 'base')
    objective_config = dict(objective_config or {})
    all_pred_actions = []
    all_target_actions = []
    all_pred_bins = []
    all_target_bins = []
    all_pred_yaw = []
    all_target_yaw = []
    all_entropy = []
    all_teacher_margin = []
    all_teacher_hold_margin = []
    all_teacher_hold_flag = []
    all_teacher_hold_activation = []
    overall_pair_acc = []
    hold_pair_acc = []
    hold_vs_bad_acc = []
    best_vs_second_acc = []
    pred_top1_top2_margin = []
    pred_top1_hold_margin = []
    pred_hold_vs_best_nonhold_margin = []
    hold_raw_win = []
    hold_target_win = []
    hold_subset_pred_hold_score = []
    hold_subset_pred_best_score = []
    hold_subset_hold_chosen = []
    hold_subset_order_success = []
    conditional_hold_activation_chosen = []
    per_file = {}

    for result in rollout_results:
        pred_actions = np.asarray(result.pred_action_ids, dtype=np.int64)
        target_actions = np.asarray(result.target_action_ids, dtype=np.int64)
        pred_bins = np.asarray(result.pred_yaw_bins, dtype=np.int64)
        target_bins = np.asarray(result.target_yaw_bins, dtype=np.int64)
        pred_yaw = np.asarray(result.pred_yaw_rad, dtype=np.float32)
        target_yaw = np.asarray(result.target_yaw_rad, dtype=np.float32)
        yaw_err = np.abs(np.rad2deg(np.vectorize(wrap_angle_rad)(pred_yaw - target_yaw)))
        bin_err = circular_bin_error(pred_bins, target_bins, nb_bins)
        hist = np.bincount(pred_actions, minlength=len(action_names)).astype(np.float64)
        hist = hist / max(float(np.sum(hist)), 1.0)
        file_pair_acc = []
        file_hold_pair_acc = []
        file_hold_vs_bad_acc = []
        file_best_vs_second_acc = []
        file_pred_top1_top2_margin = []
        file_pred_top1_hold_margin = []
        file_pred_hold_vs_best_nonhold_margin = []
        file_hold_raw_win = []
        file_hold_target_win = []
        file_hold_subset_pred_hold_score = []
        file_hold_subset_pred_best_score = []
        file_hold_subset_hold_chosen = []
        file_hold_subset_order_success = []
        file_hold_activation = []
        file_hold_activation_chosen = []
        for step_idx, pred_score in enumerate(result.pred_scores):
            teacher_score = np.asarray(result.teacher_utility_raw[step_idx], dtype=np.float32)
            pair_acc = compute_pairwise_ordering_accuracy(pred_score, teacher_score)
            if pair_acc is not None:
                file_pair_acc.append(pair_acc)
            hold_bad = compute_hold_vs_bad_accuracy(pred_score, teacher_score)
            if hold_bad is not None:
                file_hold_vs_bad_acc.append(hold_bad)
            teacher_top1 = int(result.target_action_ids[step_idx])
            teacher_top2 = int(result.teacher_top2_action_ids[step_idx])
            file_best_vs_second_acc.append(float(pred_score[teacher_top1] > pred_score[teacher_top2]))
            sorted_scores = np.sort(np.asarray(pred_score, dtype=np.float32))
            if sorted_scores.size >= 2:
                file_pred_top1_top2_margin.append(float(sorted_scores[-1] - sorted_scores[-2]))
            best_nonhold = float(np.max(pred_score[1:])) if len(pred_score) > 1 else float(pred_score[0])
            top1_pred = float(np.max(pred_score))
            hold_pred = float(pred_score[0])
            target_prob = task640_target_from_utility(
                utility_raw=teacher_score,
                top1_action=teacher_top1,
                hold_near_best=int(result.teacher_hold_near_best[step_idx]),
                top1_margin=float(result.teacher_top1_margin[step_idx]),
                top1_hold_margin=float(result.teacher_top1_hold_margin[step_idx]),
                ambiguity=float(result.teacher_ambiguity[step_idx]),
                prev_yaw_distance_bins=float(result.teacher_prev_yaw_distance_bins[step_idx]),
                objective_name=objective_name,
                objective_config=objective_config,
                temperature=utility_temperature,
            )
            file_pred_top1_hold_margin.append(float(top1_pred - hold_pred))
            file_pred_hold_vs_best_nonhold_margin.append(float(hold_pred - best_nonhold))
            file_hold_raw_win.append(float(hold_pred >= best_nonhold))
            file_hold_target_win.append(float(target_prob[0] >= float(np.max(target_prob[1:]))))
            file_hold_activation.append(float(result.teacher_hold_activation[step_idx]))
            if int(result.teacher_hold_activation[step_idx]) == 1:
                file_hold_activation_chosen.append(float(result.pred_action_ids[step_idx] == 0))
            if int(result.teacher_hold_near_best[step_idx]) == 1:
                file_hold_subset_pred_hold_score.append(hold_pred)
                file_hold_subset_pred_best_score.append(float(pred_score[teacher_top1]))
                file_hold_subset_hold_chosen.append(float(result.pred_action_ids[step_idx] == 0))
                if pair_acc is not None:
                    file_hold_pair_acc.append(pair_acc)
                hold_bad_near = compute_hold_vs_bad_accuracy(pred_score, teacher_score)
                if hold_bad_near is not None:
                    file_hold_subset_order_success.append(hold_bad_near)
        per_file[result.file_id] = {
            'accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
            'action_accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
            'action_mae': float(np.mean(np.abs(pred_actions - target_actions))) if pred_actions.size else 0.0,
            'yaw_bin_mae': float(np.mean(bin_err)) if pred_bins.size else 0.0,
            'yaw_deg_mae': float(np.mean(yaw_err)) if pred_yaw.size else 0.0,
            'final_absolute_yaw_sequence_mae': float(np.mean(yaw_err)) if pred_yaw.size else 0.0,
            'final_absolute_yaw_bin_mae': float(np.mean(bin_err)) if pred_bins.size else 0.0,
            'switch_rate': compute_switch_rate(pred_actions),
            'hold_ratio': float(np.mean(pred_actions == 0)) if pred_actions.size else 0.0,
            'action_histogram': hist.tolist(),
            'pred_action_entropy_mean': float(np.mean(result.pred_score_entropy)) if result.pred_score_entropy else 0.0,
            'teacher_top1_margin_mean': float(np.mean(result.teacher_top1_margin)) if result.teacher_top1_margin else 0.0,
            'teacher_top1_hold_margin_mean': float(np.mean(result.teacher_top1_hold_margin)) if result.teacher_top1_hold_margin else 0.0,
            'teacher_hold_near_best_ratio': float(np.mean(result.teacher_hold_near_best)) if result.teacher_hold_near_best else 0.0,
            'conditional_hold_activation_ratio': float(np.mean(result.teacher_hold_activation)) if result.teacher_hold_activation else 0.0,
            'pairwise_ordering_accuracy': mean_or_none(file_pair_acc),
            'hold_near_best_pairwise_ordering_accuracy': mean_or_none(file_hold_pair_acc),
            'hold_vs_bad_ordering_accuracy': mean_or_none(file_hold_vs_bad_acc),
            'best_vs_second_ordering_accuracy': mean_or_none(file_best_vs_second_acc),
            'pred_top1_top2_margin_mean': mean_or_none(file_pred_top1_top2_margin),
            'pred_top1_hold_margin_mean': mean_or_none(file_pred_top1_hold_margin),
            'pred_hold_vs_best_nonhold_margin_mean': mean_or_none(file_pred_hold_vs_best_nonhold_margin),
            'hold_would_win_without_switch_cost_ratio': mean_or_none(file_hold_raw_win),
            'hold_would_win_after_target_shaping_ratio': mean_or_none(file_hold_target_win),
            'hold_near_best_pred_hold_score_mean': mean_or_none(file_hold_subset_pred_hold_score),
            'hold_near_best_pred_best_score_mean': mean_or_none(file_hold_subset_pred_best_score),
            'hold_near_best_hold_chosen_ratio': mean_or_none(file_hold_subset_hold_chosen),
            'hold_near_best_ordering_success_mean': mean_or_none(file_hold_subset_order_success),
            'conditional_hold_activation_hold_chosen_ratio': mean_or_none(file_hold_activation_chosen),
        }
        all_pred_actions.extend(pred_actions.tolist())
        all_target_actions.extend(target_actions.tolist())
        all_pred_bins.extend(pred_bins.tolist())
        all_target_bins.extend(target_bins.tolist())
        all_pred_yaw.extend(pred_yaw.tolist())
        all_target_yaw.extend(target_yaw.tolist())
        all_entropy.extend(result.pred_score_entropy)
        all_teacher_margin.extend(result.teacher_top1_margin)
        all_teacher_hold_margin.extend(result.teacher_top1_hold_margin)
        all_teacher_hold_flag.extend(result.teacher_hold_near_best)
        all_teacher_hold_activation.extend(result.teacher_hold_activation)
        overall_pair_acc.extend(file_pair_acc)
        hold_pair_acc.extend(file_hold_pair_acc)
        hold_vs_bad_acc.extend(file_hold_vs_bad_acc)
        best_vs_second_acc.extend(file_best_vs_second_acc)
        pred_top1_top2_margin.extend(file_pred_top1_top2_margin)
        pred_top1_hold_margin.extend(file_pred_top1_hold_margin)
        pred_hold_vs_best_nonhold_margin.extend(file_pred_hold_vs_best_nonhold_margin)
        hold_raw_win.extend(file_hold_raw_win)
        hold_target_win.extend(file_hold_target_win)
        hold_subset_pred_hold_score.extend(file_hold_subset_pred_hold_score)
        hold_subset_pred_best_score.extend(file_hold_subset_pred_best_score)
        hold_subset_hold_chosen.extend(file_hold_subset_hold_chosen)
        hold_subset_order_success.extend(file_hold_subset_order_success)
        conditional_hold_activation_chosen.extend(file_hold_activation_chosen)

    pred_actions = np.asarray(all_pred_actions, dtype=np.int64)
    target_actions = np.asarray(all_target_actions, dtype=np.int64)
    pred_bins = np.asarray(all_pred_bins, dtype=np.int64)
    target_bins = np.asarray(all_target_bins, dtype=np.int64)
    pred_yaw = np.asarray(all_pred_yaw, dtype=np.float32)
    target_yaw = np.asarray(all_target_yaw, dtype=np.float32)
    yaw_err = np.abs(np.rad2deg(np.vectorize(wrap_angle_rad)(pred_yaw - target_yaw)))
    bin_err = circular_bin_error(pred_bins, target_bins, nb_bins)
    hist = np.bincount(pred_actions, minlength=len(action_names)).astype(np.float64) if pred_actions.size else np.zeros((len(action_names),), dtype=np.float64)
    hist = hist / max(float(np.sum(hist)), 1.0)

    return {
        'accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
        'action_accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
        'action_mae': float(np.mean(np.abs(pred_actions - target_actions))) if pred_actions.size else 0.0,
        'yaw_bin_mae': float(np.mean(bin_err)) if pred_bins.size else 0.0,
        'yaw_deg_mae': float(np.mean(yaw_err)) if pred_yaw.size else 0.0,
        'final_absolute_yaw_sequence_mae': float(np.mean(yaw_err)) if pred_yaw.size else 0.0,
        'final_absolute_yaw_bin_mae': float(np.mean(bin_err)) if pred_bins.size else 0.0,
        'switch_rate': compute_switch_rate(pred_actions),
        'hold_ratio': float(np.mean(pred_actions == 0)) if pred_actions.size else 0.0,
        'action_histogram': hist.tolist(),
        'pred_action_entropy_mean': float(np.mean(all_entropy)) if all_entropy else 0.0,
        'teacher_top1_margin_mean': float(np.mean(all_teacher_margin)) if all_teacher_margin else 0.0,
        'teacher_top1_hold_margin_mean': float(np.mean(all_teacher_hold_margin)) if all_teacher_hold_margin else 0.0,
        'teacher_hold_near_best_ratio': float(np.mean(all_teacher_hold_flag)) if all_teacher_hold_flag else 0.0,
        'conditional_hold_activation_ratio': float(np.mean(all_teacher_hold_activation)) if all_teacher_hold_activation else 0.0,
        'pairwise_ordering_accuracy': mean_or_none(overall_pair_acc),
        'hold_near_best_pairwise_ordering_accuracy': mean_or_none(hold_pair_acc),
        'hold_vs_bad_ordering_accuracy': mean_or_none(hold_vs_bad_acc),
        'best_vs_second_ordering_accuracy': mean_or_none(best_vs_second_acc),
        'pred_top1_top2_margin_mean': mean_or_none(pred_top1_top2_margin),
        'pred_top1_hold_margin_mean': mean_or_none(pred_top1_hold_margin),
        'pred_hold_vs_best_nonhold_margin_mean': mean_or_none(pred_hold_vs_best_nonhold_margin),
        'hold_would_win_without_switch_cost_ratio': mean_or_none(hold_raw_win),
        'hold_would_win_after_target_shaping_ratio': mean_or_none(hold_target_win),
        'hold_near_best_pred_hold_score_mean': mean_or_none(hold_subset_pred_hold_score),
        'hold_near_best_pred_best_score_mean': mean_or_none(hold_subset_pred_best_score),
        'hold_near_best_hold_chosen_ratio': mean_or_none(hold_subset_hold_chosen),
        'hold_near_best_ordering_success_mean': mean_or_none(hold_subset_order_success),
        'conditional_hold_activation_hold_chosen_ratio': mean_or_none(conditional_hold_activation_chosen),
        'num_files': len(rollout_results),
        'num_segments': int(pred_actions.size),
        'per_file': per_file,
    }


def split_file_ids(dataset_payload, split_name='val', allowed_file_ids=None):
    allowed = None if not allowed_file_ids else set(allowed_file_ids)
    result = []
    for file_id, file_entry in dataset_payload['files'].items():
        if file_entry['split'] != split_name:
            continue
        if allowed is not None and file_id not in allowed:
            continue
        result.append(file_id)
    return sorted(result)


def save_markdown_summary(path, summary):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as fid:
        fid.write('# Task640 Summary\n\n')
        fid.write('- variant: `{}`\n'.format(summary.get('variant', 'task640')))
        fid.write('- experiment_purpose: `{}`\n'.format(summary.get('experiment_purpose', 'task640 utility distillation evaluation')))
        if summary.get('current_hypothesis'):
            fid.write('- current_hypothesis: `{}`\n'.format(summary['current_hypothesis']))
        fid.write('- teacher_task_id: `{}`\n'.format(summary['teacher_task_id']))
        fid.write('- dataset_path: `{}`\n'.format(summary['dataset_path']))
        fid.write('- checkpoint: `{}`\n'.format(summary['checkpoint']))
        fid.write('- subset_tag: `{}`\n'.format(summary['subset_tag']))
        fid.write('- action_set: `{}`\n'.format(', '.join(summary['action_set'])))
        if summary.get('state_variant'):
            fid.write('- state_variant: `{}`\n'.format(summary['state_variant']))
        fid.write('- state_description: `{}`\n'.format(summary['state_description']))
        if summary.get('state_feature_groups'):
            fid.write('- state_feature_groups: `{}`\n'.format(', '.join(summary['state_feature_groups'])))
        fid.write('- loss_description: `{}`\n'.format(summary['loss_description']))
        fid.write('- switch_cost: `{}`\n'.format(summary['switch_cost']))
        if summary.get('induced_seld'):
            fid.write('- induced_seld: `{:.6f}`\n'.format(summary['induced_seld']['SELD']))
        fid.write('- hold_ratio: `{:.6f}`\n'.format(summary['imitation_metrics']['hold_ratio']))
        fid.write('- switch_rate: `{:.6f}`\n'.format(summary['imitation_metrics']['switch_rate']))
        fid.write('- final_absolute_yaw_sequence_mae: `{:.6f}`\n'.format(summary['imitation_metrics']['final_absolute_yaw_sequence_mae']))
        fid.write('- pairwise_ordering_accuracy: `{}`\n'.format(summary['imitation_metrics'].get('pairwise_ordering_accuracy')))
        fid.write('- hold_near_best_pairwise_ordering_accuracy: `{}`\n'.format(summary['imitation_metrics'].get('hold_near_best_pairwise_ordering_accuracy')))
        fid.write('- hold_vs_bad_ordering_accuracy: `{}`\n'.format(summary['imitation_metrics'].get('hold_vs_bad_ordering_accuracy')))
        fid.write('- best_vs_second_ordering_accuracy: `{}`\n'.format(summary['imitation_metrics'].get('best_vs_second_ordering_accuracy')))
        fid.write('- pred_action_entropy_mean: `{:.6f}`\n'.format(summary['imitation_metrics'].get('pred_action_entropy_mean', 0.0)))
        fid.write('- pred_top1_top2_margin_mean: `{}`\n'.format(summary['imitation_metrics'].get('pred_top1_top2_margin_mean')))
        fid.write('- pred_top1_hold_margin_mean: `{}`\n'.format(summary['imitation_metrics'].get('pred_top1_hold_margin_mean')))
        fid.write('- hold_would_win_without_switch_cost_ratio: `{}`\n'.format(summary['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio')))
        fid.write('- hold_would_win_after_target_shaping_ratio: `{}`\n'.format(summary['imitation_metrics'].get('hold_would_win_after_target_shaping_ratio')))
        fid.write('- conditional_hold_activation_ratio: `{}`\n'.format(summary['imitation_metrics'].get('conditional_hold_activation_ratio')))
        fid.write('- conditional_hold_activation_hold_chosen_ratio: `{}`\n'.format(summary['imitation_metrics'].get('conditional_hold_activation_hold_chosen_ratio')))
        fid.write('- hold_near_best_hold_chosen_ratio: `{}`\n'.format(summary['imitation_metrics'].get('hold_near_best_hold_chosen_ratio')))
        fid.write('- hold_near_best_ordering_success_mean: `{}`\n'.format(summary['imitation_metrics'].get('hold_near_best_ordering_success_mean')))
        if summary.get('hold_selection_diagnosis'):
            fid.write('- hold_selection_diagnosis: `{}`\n'.format(summary['hold_selection_diagnosis']))
        fid.write('\n## Comparison Gaps\n')
        for key, value in summary.get('comparison_gaps', {}).items():
            fid.write('- `{}`: `{}`\n'.format(key, value))
        if summary.get('hold_near_best_subset'):
            fid.write('\n## Hold Near Best Subset\n')
            for key, value in summary['hold_near_best_subset'].items():
                fid.write('- `{}`: `{}`\n'.format(key, value))
        if summary.get('state_feature_notes'):
            fid.write('\n## State Feature Notes\n')
            for item in summary['state_feature_notes']:
                fid.write('- `{}`\n'.format(item))
        fid.write('\n## Interpretation\n')
        fid.write(summary.get('interpretation', ''))
        fid.write('\n')
