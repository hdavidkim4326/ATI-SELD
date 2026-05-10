import json
import math
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset


EPS = 1e-8
ABSOLUTE_ACTION_VARIANTS = ('task63a', 'task63b', 'task632', 'task634', 'task635')
DELTA_ACTION_VARIANTS = ('task633',)
UTILITY_ABSOLUTE_ACTION_VARIANTS = ('task636', 'task636v2', 'task639', 'task639v2', 'task639v3')
UTILITY_DELTA_ACTION_VARIANTS = ('task637', 'task638')
UTILITY_ACTION_VARIANTS = UTILITY_ABSOLUTE_ACTION_VARIANTS + UTILITY_DELTA_ACTION_VARIANTS


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sanitize_tag(tag):
    safe = []
    for ch in str(tag):
        if ch.isalnum() or ch in ('-', '_'):
            safe.append(ch)
        else:
            safe.append('_')
    return ''.join(safe).strip('_') or 'task63'


def split_from_file_id(file_id):
    if str(file_id).startswith('fold3_'):
        return 'train'
    if str(file_id).startswith('fold4_'):
        return 'val'
    return 'other'


def wrap_angle_rad(angle):
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def yaw_bin_centers_rad(bin_step_deg, nb_bins=None):
    step = float(bin_step_deg)
    if nb_bins is None:
        nb_bins = max(1, int(np.ceil(360.0 / step)))
    centers_deg = -180.0 + (np.arange(nb_bins, dtype=np.float32) + 0.5) * step
    return np.deg2rad(centers_deg.astype(np.float32))


def yaw_bin_to_rad(bin_idx, bin_step_deg, nb_bins):
    centers = yaw_bin_centers_rad(bin_step_deg, nb_bins)
    return centers[np.asarray(bin_idx, dtype=np.int64)]


def yaw_bin_to_sincos(bin_idx, bin_step_deg, nb_bins):
    yaw = yaw_bin_to_rad(bin_idx, bin_step_deg, nb_bins)
    return np.stack((np.sin(yaw), np.cos(yaw)), axis=-1).astype(np.float32)


def rad_to_sincos(yaw_rad):
    yaw_rad = np.asarray(yaw_rad, dtype=np.float32)
    return np.stack((np.sin(yaw_rad), np.cos(yaw_rad)), axis=-1).astype(np.float32)


def circular_bin_error(pred_bins, target_bins, nb_bins):
    pred_bins = np.asarray(pred_bins, dtype=np.int64)
    target_bins = np.asarray(target_bins, dtype=np.int64)
    diff = np.abs(pred_bins - target_bins)
    return np.minimum(diff, nb_bins - diff)


def compute_switch_rate(action_bins):
    action_bins = np.asarray(action_bins, dtype=np.int64)
    if action_bins.size <= 1:
        return 0.0
    return float(np.mean(action_bins[1:] != action_bins[:-1]))


def compute_action_metrics(pred_bins, target_bins, pred_yaw_rad, target_yaw_rad, nb_bins):
    pred_bins = np.asarray(pred_bins, dtype=np.int64)
    target_bins = np.asarray(target_bins, dtype=np.int64)
    pred_yaw_rad = np.asarray(pred_yaw_rad, dtype=np.float32)
    target_yaw_rad = np.asarray(target_yaw_rad, dtype=np.float32)

    if pred_bins.size == 0:
        return {
            'accuracy': 0.0,
            'yaw_bin_mae': 0.0,
            'yaw_deg_mae': 0.0,
            'switch_rate': 0.0,
        }

    bin_err = circular_bin_error(pred_bins, target_bins, nb_bins)
    yaw_err_deg = np.abs(np.rad2deg(np.vectorize(wrap_angle_rad)(pred_yaw_rad - target_yaw_rad)))
    return {
        'accuracy': float(np.mean(pred_bins == target_bins)),
        'yaw_bin_mae': float(np.mean(bin_err)),
        'yaw_deg_mae': float(np.mean(yaw_err_deg)),
        'switch_rate': compute_switch_rate(pred_bins),
    }


def utility_prefix(variant):
    if variant in ('task637', 'task638'):
        return 'task637'
    return 'task636'


def utility_is_delta_variant(variant):
    return variant in UTILITY_DELTA_ACTION_VARIANTS


def compute_binary_metrics(pred_labels, target_labels):
    pred_labels = np.asarray(pred_labels, dtype=np.int64).reshape(-1)
    target_labels = np.asarray(target_labels, dtype=np.int64).reshape(-1)
    if pred_labels.size == 0:
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'pred_positive_ratio': 0.0,
            'pred_negative_ratio': 0.0,
            'target_positive_ratio': 0.0,
        }

    tp = int(np.sum((pred_labels == 1) & (target_labels == 1)))
    fp = int(np.sum((pred_labels == 1) & (target_labels == 0)))
    fn = int(np.sum((pred_labels == 0) & (target_labels == 1)))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float((2.0 * precision * recall) / max(precision + recall, EPS))
    return {
        'accuracy': float(np.mean(pred_labels == target_labels)),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'pred_positive_ratio': float(np.mean(pred_labels)),
        'pred_negative_ratio': float(1.0 - np.mean(pred_labels)),
        'target_positive_ratio': float(np.mean(target_labels)),
    }


def save_json(path, payload):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as fid:
        json.dump(payload, fid, indent=2, ensure_ascii=False)


def load_policy_dataset(path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if 'meta' not in payload or 'files' not in payload:
        raise RuntimeError('Invalid task63 dataset payload: {}'.format(path))
    return payload


def obs_index(meta, name):
    return int(meta['obs_names'].index(name))


def uses_directional_histogram(variant):
    return variant in ('task632', 'task633', 'task634', 'task635', 'task636', 'task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3')


def is_delta_variant(variant):
    return variant in DELTA_ACTION_VARIANTS


def delta_action_values(meta):
    return np.asarray(meta.get('delta_action_values', [-2, -1, 0, 1, 2]), dtype=np.int64)


def action_space_size(meta, variant):
    if variant in UTILITY_ACTION_VARIANTS:
        prefix = utility_prefix(variant)
        return int(meta.get('{}_action_count'.format(prefix), 8))
    if is_delta_variant(variant):
        return int(delta_action_values(meta).shape[0])
    return int(meta['nb_bins'])


def state_feature_names(meta, variant='task63a'):
    feature_names = list(meta['obs_names'])
    if uses_directional_histogram(variant):
        feature_names.extend(['dir_hist_{:02d}'.format(idx) for idx in range(int(meta.get('dir_hist_dim', meta['nb_bins'])))])
    if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        feature_names.extend(['dir_hist_delta_{:02d}'.format(idx) for idx in range(int(meta.get('dir_hist_dim', meta['nb_bins'])))])
        feature_names.extend([
            'iv_dir_change',
            'seg_energy_delta',
        ])
    if variant in UTILITY_ACTION_VARIANTS:
        feature_names.extend(['prev_action_{:02d}'.format(idx) for idx in range(int(action_space_size(meta, variant)))])
    feature_names.extend([
        'prev_yaw_sin',
        'prev_yaw_cos',
        'prev_yaw_delta',
        'prev_ambiguity_ratio',
        'prev_dom_doa_sin',
        'prev_dom_doa_cos',
        'prev_l3_conf',
    ])
    return feature_names


def neutral_bin(meta):
    return int(meta.get('neutral_bin', meta['nb_bins'] // 2))


def utility_action_count(meta, variant):
    return int(action_space_size(meta, variant))


def utility_action_metadata(meta, variant):
    prefix = utility_prefix(variant)
    if prefix == 'task637':
        return {
            'names': list(meta.get('task637_action_names', ['hold', 'delta_m2', 'delta_m1', 'delta_p1', 'delta_p2'])),
            'delta_values': np.asarray(meta.get('task637_delta_values', [0, -2, -1, 1, 2]), dtype=np.int64),
            'yaw_deg': list(meta.get('task637_action_yaw_deg', [0.0, -20.0, -10.0, 10.0, 20.0])),
            'is_hold': np.asarray(meta.get('task637_action_is_hold', [1, 0, 0, 0, 0]), dtype=np.int64),
        }
    return {
        'names': list(meta.get('task636_action_names', ['hold', 'yaw_m90', 'yaw_m60', 'yaw_m30', 'yaw_0', 'yaw_p30', 'yaw_p60', 'yaw_p90'])),
        'yaw_deg': list(meta.get('task636_action_yaw_deg', [0.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0])),
        'yaw_rad': np.asarray(meta.get('task636_action_yaw_rad', [0.0, -np.pi/2, -np.pi/3, -np.pi/6, 0.0, np.pi/6, np.pi/3, np.pi/2]), dtype=np.float32),
        'is_hold': np.asarray(meta.get('task636_action_is_hold', [1, 0, 0, 0, 0, 0, 0, 0]), dtype=np.int64),
    }


def utility_switch_costs(meta, variant, prev_action_id=None):
    action_meta = utility_action_metadata(meta, variant)
    if variant == 'task638':
        delta_values = np.abs(np.asarray(action_meta['delta_values'], dtype=np.float32))
        scale = float(np.max(delta_values)) if delta_values.size else 1.0
        scale = max(scale, 1.0)
        return (delta_values / scale).astype(np.float32, copy=False)
    return np.asarray(
        [1.0 if action_id != int(prev_action_id) else 0.0 for action_id in range(len(action_meta['names']))],
        dtype=np.float32,
    )


def utility_apply_action(meta, variant, action_id, prev_yaw_rad, prev_bin=None):
    action_meta = utility_action_metadata(meta, variant)
    action_id = int(action_id)
    if int(action_meta['is_hold'][action_id]) == 1:
        yaw_rad = float(prev_yaw_rad)
    elif utility_is_delta_variant(variant):
        prev_bin = neutral_bin(meta) if prev_bin is None else int(prev_bin)
        delta_values = np.asarray(action_meta['delta_values'], dtype=np.int64)
        yaw_bin = int((prev_bin + int(delta_values[action_id])) % int(meta['nb_bins']))
        yaw_rad = float(yaw_bin_to_rad(yaw_bin, float(meta['bin_step_deg']), int(meta['nb_bins'])))
        return yaw_rad, yaw_bin
    else:
        yaw_rad = float(action_meta['yaw_rad'][action_id])
    yaw_deg = float(np.rad2deg(yaw_rad))
    yaw_wrapped = ((yaw_deg + 180.0) % 360.0) - 180.0
    step_deg = max(float(meta['bin_step_deg']), EPS)
    yaw_bin = int(np.floor((yaw_wrapped + 180.0) / step_deg))
    yaw_bin = min(max(yaw_bin, 0), int(meta['nb_bins']) - 1)
    return yaw_rad, yaw_bin


def build_policy_state(
    obs_t,
    prev_bin,
    prev_prev_bin,
    prev_ambiguity,
    prev_dom_doa,
    meta,
    prev_l3_conf=0.0,
    dir_hist=None,
    variant='task63a',
    prev_action_id=None,
    prev_yaw_rad_override=None,
    prev_prev_yaw_rad_override=None,
    prev_obs_t=None,
    prev_dir_hist=None,
):
    nb_bins = int(meta['nb_bins'])
    step_deg = float(meta['bin_step_deg'])
    if prev_yaw_rad_override is None:
        prev_yaw = float(yaw_bin_to_rad(prev_bin, step_deg, nb_bins))
    else:
        prev_yaw = float(prev_yaw_rad_override)
    if prev_prev_yaw_rad_override is None:
        prev_prev_yaw = float(yaw_bin_to_rad(prev_prev_bin, step_deg, nb_bins))
    else:
        prev_prev_yaw = float(prev_prev_yaw_rad_override)
    prev_delta = wrap_angle_rad(prev_yaw - prev_prev_yaw) / np.pi
    prev_dom_doa = np.asarray(prev_dom_doa, dtype=np.float32).reshape(-1)
    if prev_dom_doa.size != 2:
        prev_dom_doa = np.zeros((2,), dtype=np.float32)

    components = [np.asarray(obs_t, dtype=np.float32).reshape(-1)]
    if uses_directional_histogram(variant):
        if dir_hist is None:
            dir_hist = np.zeros((int(meta.get('dir_hist_dim', meta['nb_bins'])),), dtype=np.float32)
        components.append(np.asarray(dir_hist, dtype=np.float32).reshape(-1))
        if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
            prev_dir_hist = np.zeros_like(dir_hist) if prev_dir_hist is None else np.asarray(prev_dir_hist, dtype=np.float32).reshape(-1)
            components.append((np.asarray(dir_hist, dtype=np.float32).reshape(-1) - prev_dir_hist).astype(np.float32, copy=False))
            prev_obs_t = np.zeros_like(obs_t) if prev_obs_t is None else np.asarray(prev_obs_t, dtype=np.float32).reshape(-1)
            curr_obs = np.asarray(obs_t, dtype=np.float32).reshape(-1)
            dom_prev = np.asarray(prev_dom_doa, dtype=np.float32).reshape(-1)
            dom_curr = curr_obs[[obs_index(meta, 'dom_doa_sin'), obs_index(meta, 'dom_doa_cos')]]
            dot = float(np.clip(dom_prev[0] * dom_curr[0] + dom_prev[1] * dom_curr[1], -1.0, 1.0))
            cross = float(dom_prev[0] * dom_curr[1] - dom_prev[1] * dom_curr[0])
            iv_dir_change = float(np.arctan2(cross, dot) / np.pi)
            seg_energy_delta = float(curr_obs[obs_index(meta, 'seg_energy')] - prev_obs_t[obs_index(meta, 'seg_energy')])
            components.append(np.asarray([iv_dir_change, seg_energy_delta], dtype=np.float32))
    if variant in UTILITY_ACTION_VARIANTS:
        action_onehot = np.zeros((utility_action_count(meta, variant),), dtype=np.float32)
        prev_action_idx = 0 if prev_action_id is None else int(prev_action_id)
        prev_action_idx = min(max(prev_action_idx, 0), action_onehot.shape[0] - 1)
        action_onehot[prev_action_idx] = 1.0
        components.append(action_onehot)

    components.append(
        np.asarray([
            np.sin(prev_yaw),
            np.cos(prev_yaw),
            prev_delta,
            float(prev_ambiguity),
            prev_dom_doa[0],
            prev_dom_doa[1],
            float(prev_l3_conf),
        ], dtype=np.float32)
    )
    state = np.concatenate(components, axis=0)
    return state.astype(np.float32, copy=False)


def teacher_forced_states(file_entry, meta, variant='task63a'):
    obs = np.asarray(file_entry['obs'], dtype=np.float32)
    if variant in UTILITY_ACTION_VARIANTS:
        prefix = utility_prefix(variant)
        teacher_bins = np.asarray(file_entry['{}_teacher_top1_yaw_bin'.format(prefix)], dtype=np.int64)
        teacher_actions = np.asarray(file_entry['{}_teacher_top1_action'.format(prefix)], dtype=np.int64)
        teacher_yaw_rad = np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32)
    else:
        teacher_bins = np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64)
        teacher_actions = None
        teacher_yaw_rad = None
    ambiguity = np.asarray(file_entry['ambiguity'], dtype=np.float32)
    dominant = np.asarray(file_entry['dominant_doa'], dtype=np.float32)
    dir_hist = np.asarray(file_entry.get('dir_hist', np.zeros((obs.shape[0], int(meta.get('dir_hist_dim', meta['nb_bins']))), dtype=np.float32)), dtype=np.float32)
    l3_conf = np.asarray(file_entry.get('l3_conf', np.zeros((obs.shape[0],), dtype=np.float32)), dtype=np.float32)
    nb_steps = len(teacher_bins)

    hist_dim = dir_hist.shape[1] if (dir_hist.ndim == 2 and dir_hist.shape[0] == nb_steps) else int(meta.get('dir_hist_dim', 0))
    state_dim = obs.shape[1] + 7 + (hist_dim if uses_directional_histogram(variant) else 0)
    if variant in UTILITY_ACTION_VARIANTS:
        state_dim += utility_action_count(meta, variant)
    if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        state_dim += hist_dim + 2
    states = np.zeros((nb_steps, state_dim), dtype=np.float32)
    prev_bin = neutral_bin(meta)
    prev_prev_bin = prev_bin
    prev_action_id = 0
    prev_yaw_rad = 0.0
    prev_prev_yaw_rad = 0.0
    prev_ambiguity = 0.0
    prev_dom = np.zeros((2,), dtype=np.float32)
    prev_l3 = 0.0
    prev_obs = np.zeros((obs.shape[1],), dtype=np.float32)
    prev_dir_hist = np.zeros((hist_dim,), dtype=np.float32) if hist_dim > 0 else None
    for idx in range(nb_steps):
        states[idx] = build_policy_state(
            obs[idx],
            prev_bin,
            prev_prev_bin,
            prev_ambiguity,
            prev_dom,
            meta,
            prev_l3_conf=prev_l3,
            dir_hist=None if not uses_directional_histogram(variant) else dir_hist[idx],
            variant=variant,
            prev_action_id=prev_action_id,
            prev_yaw_rad_override=prev_yaw_rad if variant in UTILITY_ACTION_VARIANTS else None,
            prev_prev_yaw_rad_override=prev_prev_yaw_rad if variant in UTILITY_ACTION_VARIANTS else None,
            prev_obs_t=prev_obs if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            prev_dir_hist=prev_dir_hist if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
        )
        prev_prev_bin = prev_bin
        prev_bin = int(teacher_bins[idx])
        if variant in UTILITY_ACTION_VARIANTS:
            prev_prev_yaw_rad = prev_yaw_rad
            prev_yaw_rad = float(teacher_yaw_rad[idx])
            prev_action_id = int(teacher_actions[idx])
        prev_ambiguity = float(ambiguity[idx])
        prev_dom = dominant[idx]
        prev_l3 = float(l3_conf[idx]) if idx < l3_conf.shape[0] else 0.0
        prev_obs = obs[idx]
        prev_dir_hist = dir_hist[idx] if hist_dim > 0 else None
    return states


def shortest_bin_delta(curr_bin, prev_bin, nb_bins):
    raw_diff = int(curr_bin) - int(prev_bin)
    candidates = np.asarray([raw_diff, raw_diff + nb_bins, raw_diff - nb_bins], dtype=np.int64)
    return int(candidates[np.argmin(np.abs(candidates))])


def compute_action_targets(abs_bins, meta, variant):
    abs_bins = np.asarray(abs_bins, dtype=np.int64)
    if not is_delta_variant(variant):
        return abs_bins.copy()

    action_values = delta_action_values(meta)
    nb_bins = int(meta['nb_bins'])
    targets = np.zeros((abs_bins.shape[0],), dtype=np.int64)
    prev_bin = neutral_bin(meta)
    for idx, curr_bin in enumerate(abs_bins.tolist()):
        delta = shortest_bin_delta(curr_bin, prev_bin, nb_bins)
        targets[idx] = int(np.argmin(np.abs(action_values - delta)))
        prev_bin = curr_bin
    return targets


class Task63AWindowDataset(Dataset):
    def __init__(self, sequences, meta, context_len=4):
        self.samples = []
        self.context_len = int(context_len)
        state_dim = sequences[0]['states'].shape[1] if sequences else 0
        zero_state = np.zeros((state_dim,), dtype=np.float32)

        for seq in sequences:
            states = seq['states']
            targets_action = seq['target_action']
            targets_rad = seq['target_aux_rad']
            history = [zero_state.copy() for _ in range(max(0, self.context_len - 1))]
            for idx in range(states.shape[0]):
                context_states = history[-(self.context_len - 1):] + [states[idx]]
                context = np.concatenate(context_states, axis=0).astype(np.float32, copy=False)
                self.samples.append((
                    context,
                    int(targets_action[idx]),
                    rad_to_sincos([targets_rad[idx]])[0],
                ))
                history.append(states[idx])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        context, target_action, target_sincos = self.samples[idx]
        return (
            torch.from_numpy(context),
            torch.tensor(target_action, dtype=torch.long),
            torch.from_numpy(target_sincos.astype(np.float32)),
        )


class Task63SequenceDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        item = {
            'file_id': seq['file_id'],
            'states': torch.from_numpy(seq['states'].astype(np.float32)),
            'target_action': torch.from_numpy(seq['target_action'].astype(np.int64)),
            'target_sincos': torch.from_numpy(rad_to_sincos(seq['target_aux_rad'])),
            'target_aux_rad': torch.from_numpy(np.asarray(seq['target_aux_rad'], dtype=np.float32)),
            'length': int(seq['states'].shape[0]),
        }
        if 'target_keep_update' in seq:
            item['target_keep_update'] = torch.from_numpy(np.asarray(seq['target_keep_update'], dtype=np.float32))
        if 'target_yaw_bin' in seq:
            item['target_yaw_bin'] = torch.from_numpy(np.asarray(seq['target_yaw_bin'], dtype=np.int64))
        if 'utility_weight' in seq:
            item['utility_weight'] = torch.from_numpy(np.asarray(seq['utility_weight'], dtype=np.float32))
        if 'target_utility' in seq:
            item['target_utility'] = torch.from_numpy(np.asarray(seq['target_utility'], dtype=np.float32))
        if 'teacher_top2_margin' in seq:
            item['teacher_top2_margin'] = torch.from_numpy(np.asarray(seq['teacher_top2_margin'], dtype=np.float32))
        if 'teacher_action_entropy' in seq:
            item['teacher_action_entropy'] = torch.from_numpy(np.asarray(seq['teacher_action_entropy'], dtype=np.float32))
        if 'teacher_hold_vs_best_gain' in seq:
            item['teacher_hold_vs_best_gain'] = torch.from_numpy(np.asarray(seq['teacher_hold_vs_best_gain'], dtype=np.float32))
        return item


def collate_sequence_batch(batch):
    batch = sorted(batch, key=lambda x: x['length'], reverse=True)
    max_len = max(item['length'] for item in batch)
    feat_dim = batch[0]['states'].shape[1]
    batch_size = len(batch)

    states = torch.zeros((batch_size, max_len, feat_dim), dtype=torch.float32)
    target_action = torch.full((batch_size, max_len), fill_value=-1, dtype=torch.long)
    target_sincos = torch.zeros((batch_size, max_len, 2), dtype=torch.float32)
    target_aux_rad = torch.zeros((batch_size, max_len), dtype=torch.float32)
    target_keep_update = torch.zeros((batch_size, max_len), dtype=torch.float32)
    target_yaw_bin = torch.full((batch_size, max_len), fill_value=-1, dtype=torch.long)
    utility_weight = torch.ones((batch_size, max_len), dtype=torch.float32)
    target_utility = None
    teacher_top2_margin = torch.zeros((batch_size, max_len), dtype=torch.float32)
    teacher_action_entropy = torch.zeros((batch_size, max_len), dtype=torch.float32)
    teacher_hold_vs_best_gain = torch.zeros((batch_size, max_len), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    lengths = []
    file_ids = []
    for row, item in enumerate(batch):
        length = item['length']
        lengths.append(length)
        file_ids.append(item['file_id'])
        states[row, :length] = item['states']
        target_action[row, :length] = item['target_action']
        target_sincos[row, :length] = item['target_sincos']
        target_aux_rad[row, :length] = item['target_aux_rad']
        if 'target_keep_update' in item:
            target_keep_update[row, :length] = item['target_keep_update']
        if 'target_yaw_bin' in item:
            target_yaw_bin[row, :length] = item['target_yaw_bin']
        if 'utility_weight' in item:
            utility_weight[row, :length] = item['utility_weight']
        if 'target_utility' in item:
            if target_utility is None:
                target_utility = torch.zeros((batch_size, max_len, item['target_utility'].shape[-1]), dtype=torch.float32)
            target_utility[row, :length] = item['target_utility']
        if 'teacher_top2_margin' in item:
            teacher_top2_margin[row, :length] = item['teacher_top2_margin']
        if 'teacher_action_entropy' in item:
            teacher_action_entropy[row, :length] = item['teacher_action_entropy']
        if 'teacher_hold_vs_best_gain' in item:
            teacher_hold_vs_best_gain[row, :length] = item['teacher_hold_vs_best_gain']
        mask[row, :length] = True
    batch_dict = {
        'file_ids': file_ids,
        'states': states,
        'target_action': target_action,
        'target_sincos': target_sincos,
        'target_aux_rad': target_aux_rad,
        'target_keep_update': target_keep_update,
        'target_yaw_bin': target_yaw_bin,
        'utility_weight': utility_weight,
        'mask': mask,
        'lengths': lengths,
    }
    if target_utility is not None:
        batch_dict['target_utility'] = target_utility
        batch_dict['teacher_top2_margin'] = teacher_top2_margin
        batch_dict['teacher_action_entropy'] = teacher_action_entropy
        batch_dict['teacher_hold_vs_best_gain'] = teacher_hold_vs_best_gain
    return batch_dict


class Task63APolicy(nn.Module):
    def __init__(self, input_dim, nb_bins, hidden_dims=(512, 256, 128), dropout=0.1):
        super().__init__()
        layers = []
        prev_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, int(nb_bins))
        self.angle_head = nn.Linear(prev_dim, 2)

    def forward(self, x):
        hidden = self.backbone(x)
        logits = self.classifier(hidden)
        angle = self.angle_head(hidden)
        return logits, angle


class Task63BPolicy(nn.Module):
    def __init__(self, input_dim, nb_bins, hidden_dim=192, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(int(input_dim), int(hidden_dim))
        self.gru = nn.GRU(
            input_size=int(hidden_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.classifier = nn.Linear(int(hidden_dim), int(nb_bins))
        self.angle_head = nn.Linear(int(hidden_dim), 2)

    def forward(self, x, lengths=None):
        feat = F.gelu(self.input_proj(x))
        if lengths is not None:
            packed = pack_padded_sequence(feat, lengths, batch_first=True, enforce_sorted=True)
            packed_out, hidden = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, hidden = self.gru(feat)
        out = self.norm(out)
        logits = self.classifier(out)
        angle = self.angle_head(out)
        return logits, angle, hidden

    def step(self, state_t, hidden=None):
        if state_t.ndim == 1:
            state_t = state_t[None, None, :]
        elif state_t.ndim == 2:
            state_t = state_t[:, None, :]
        feat = F.gelu(self.input_proj(state_t))
        out, hidden = self.gru(feat, hidden)
        out = self.norm(out[:, -1, :])
        logits = self.classifier(out)
        angle = self.angle_head(out)
        return logits, angle, hidden


class Task63SeqPolicy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_layers=2, dropout=0.15):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=int(hidden_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.ffn = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.classifier = nn.Linear(int(hidden_dim), int(output_dim))
        self.angle_head = nn.Linear(int(hidden_dim), 2)

    def _post(self, out):
        out = self.norm(out)
        out = out + self.ffn(out)
        logits = self.classifier(out)
        angle = self.angle_head(out)
        return logits, angle

    def forward(self, x, lengths=None):
        feat = self.input_proj(x)
        if lengths is not None:
            packed = pack_padded_sequence(feat, lengths, batch_first=True, enforce_sorted=True)
            packed_out, hidden = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, hidden = self.gru(feat)
        logits, angle = self._post(out)
        return logits, angle, hidden

    def step(self, state_t, hidden=None):
        if state_t.ndim == 1:
            state_t = state_t[None, None, :]
        elif state_t.ndim == 2:
            state_t = state_t[:, None, :]
        feat = self.input_proj(state_t)
        out, hidden = self.gru(feat, hidden)
        logits, angle = self._post(out[:, -1, :])
        return logits, angle, hidden


class Task632Policy(Task63SeqPolicy):
    def __init__(self, input_dim, nb_bins, hidden_dim=256, num_layers=2, dropout=0.15):
        super().__init__(input_dim=input_dim, output_dim=nb_bins, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)


class Task633Policy(Task63SeqPolicy):
    def __init__(self, input_dim, nb_actions, hidden_dim=224, num_layers=2, dropout=0.15):
        super().__init__(input_dim=input_dim, output_dim=nb_actions, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)


class Task634Policy(nn.Module):
    def __init__(self, input_dim, nb_bins, hidden_dim=256, num_layers=1, dropout=0.15):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=int(hidden_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.shared = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.keep_head = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim) // 2),
            nn.GELU(),
            nn.Linear(int(hidden_dim) // 2, 1),
        )
        self.yaw_head = nn.Sequential(
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(nb_bins)),
        )
        self.angle_head = nn.Linear(int(hidden_dim), 2)

    def _encode(self, x, lengths=None, hidden=None):
        feat = self.input_proj(x)
        if hidden is None and lengths is not None:
            packed = pack_padded_sequence(feat, lengths, batch_first=True, enforce_sorted=True)
            packed_out, hidden = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, hidden = self.gru(feat, hidden)
        out = self.norm(out)
        out = self.shared(out)
        return out, hidden

    def forward(self, x, lengths=None):
        out, hidden = self._encode(x, lengths=lengths)
        keep_logits = self.keep_head(out).squeeze(-1)
        yaw_logits = self.yaw_head(out)
        angle = self.angle_head(out)
        return keep_logits, yaw_logits, angle, hidden

    def step(self, state_t, hidden=None):
        if state_t.ndim == 1:
            state_t = state_t[None, None, :]
        elif state_t.ndim == 2:
            state_t = state_t[:, None, :]
        out, hidden = self._encode(state_t, hidden=hidden)
        out = out[:, -1, :]
        keep_logits = self.keep_head(out).squeeze(-1)
        yaw_logits = self.yaw_head(out)
        angle = self.angle_head(out)
        return keep_logits, yaw_logits, angle, hidden


class Task636Policy(Task63SeqPolicy):
    def __init__(self, input_dim, nb_actions, hidden_dim=256, num_layers=1, dropout=0.15):
        super().__init__(input_dim=input_dim, output_dim=nb_actions, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)


@dataclass
class RolloutResult:
    file_id: str
    pred_action_ids: np.ndarray
    pred_bins: np.ndarray
    pred_yaw_rad: np.ndarray
    states: np.ndarray
    target_action_ids: np.ndarray
    teacher_bins: np.ndarray
    teacher_yaw_rad: np.ndarray
    pred_update_prob: np.ndarray = None
    pred_update_label: np.ndarray = None
    teacher_update_label: np.ndarray = None
    pred_action_scores: np.ndarray = None
    teacher_top2_margin: np.ndarray = None
    teacher_action_entropy: np.ndarray = None
    teacher_hold_vs_best_gain: np.ndarray = None


def rollout_policy_on_file(
    model,
    variant,
    file_id,
    file_entry,
    meta,
    context_len,
    device,
    keep_threshold=0.5,
    switch_cost=0.0,
    tau_hold=0.0,
    tau_margin=0.0,
    tau_amb=None,
    tau_hold_amb=0.0,
    score_temperature=1.0,
):
    model.eval()
    obs = np.asarray(file_entry['obs'], dtype=np.float32)
    if variant in UTILITY_ACTION_VARIANTS:
        prefix = utility_prefix(variant)
        teacher_bins = np.asarray(file_entry['{}_teacher_top1_yaw_bin'.format(prefix)], dtype=np.int64)
        teacher_yaw_rad = np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32)
        target_key = '{}_teacher_delta_action'.format(prefix) if utility_is_delta_variant(variant) and '{}_teacher_delta_action'.format(prefix) in file_entry else '{}_teacher_top1_action'.format(prefix)
        target_action_ids = np.asarray(file_entry[target_key], dtype=np.int64)
    else:
        teacher_bins = np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64)
        teacher_yaw_rad = np.asarray(file_entry['teacher_yaw_rad'], dtype=np.float32)
        target_action_ids = compute_action_targets(teacher_bins, meta, variant)
    if variant == 'task635':
        teacher_keep_update = np.asarray(
            file_entry.get('teacher_keep_update_task635', file_entry.get('teacher_keep_update', np.zeros_like(teacher_bins))),
            dtype=np.int64,
        )
    else:
        teacher_keep_update = np.asarray(file_entry.get('teacher_keep_update', np.zeros_like(teacher_bins)), dtype=np.int64)
    ambiguity = np.asarray(file_entry['ambiguity'], dtype=np.float32)
    dominant = np.asarray(file_entry['dominant_doa'], dtype=np.float32)
    dir_hist = np.asarray(file_entry.get('dir_hist', np.zeros((obs.shape[0], int(meta.get('dir_hist_dim', meta['nb_bins']))), dtype=np.float32)), dtype=np.float32)
    l3_conf = np.asarray(file_entry.get('l3_conf', np.zeros((obs.shape[0],), dtype=np.float32)), dtype=np.float32)

    nb_steps = len(teacher_bins)
    hist_dim = dir_hist.shape[1] if (dir_hist.ndim == 2 and dir_hist.shape[0] == nb_steps) else int(meta.get('dir_hist_dim', 0))
    state_dim = obs.shape[1] + 7 + (hist_dim if uses_directional_histogram(variant) else 0)
    if variant in UTILITY_ACTION_VARIANTS:
        state_dim += utility_action_count(meta, variant)
    if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3'):
        state_dim += hist_dim + 2
    states = np.zeros((nb_steps, state_dim), dtype=np.float32)
    pred_action_ids = np.zeros((nb_steps,), dtype=np.int64)
    pred_bins = np.zeros((nb_steps,), dtype=np.int64)
    pred_yaw_rad = np.zeros((nb_steps,), dtype=np.float32)
    pred_update_prob = np.zeros((nb_steps,), dtype=np.float32)
    pred_update_label = np.zeros((nb_steps,), dtype=np.int64)
    pred_action_scores = None if variant not in UTILITY_ACTION_VARIANTS else np.zeros((nb_steps, utility_action_count(meta, variant)), dtype=np.float32)

    prev_bin = neutral_bin(meta)
    prev_prev_bin = prev_bin
    prev_action_id = 0
    prev_yaw_rad = 0.0
    prev_prev_yaw_rad = 0.0
    prev_ambiguity = 0.0
    prev_dom = np.zeros((2,), dtype=np.float32)
    prev_l3 = 0.0
    prev_obs = np.zeros((obs.shape[1],), dtype=np.float32)
    prev_dir_hist = np.zeros((hist_dim,), dtype=np.float32) if hist_dim > 0 else None
    history_states = []
    hidden = None
    delta_values = delta_action_values(meta)
    nb_bins = int(meta['nb_bins'])

    with torch.no_grad():
        for idx in range(nb_steps):
            state = build_policy_state(
                obs[idx],
                prev_bin,
                prev_prev_bin,
                prev_ambiguity,
                prev_dom,
                meta,
                prev_l3_conf=prev_l3,
                dir_hist=None if not uses_directional_histogram(variant) else dir_hist[idx],
                variant=variant,
                prev_action_id=prev_action_id,
                prev_yaw_rad_override=prev_yaw_rad if variant in UTILITY_ACTION_VARIANTS else None,
                prev_prev_yaw_rad_override=prev_prev_yaw_rad if variant in UTILITY_ACTION_VARIANTS else None,
                prev_obs_t=prev_obs if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
                prev_dir_hist=prev_dir_hist if variant in ('task636v2', 'task637', 'task638', 'task639', 'task639v2', 'task639v3') else None,
            )
            states[idx] = state
            if variant == 'task63a':
                context_states = history_states[-(context_len - 1):] + [state]
                while len(context_states) < context_len:
                    context_states.insert(0, np.zeros_like(state))
                context = np.concatenate(context_states, axis=0).astype(np.float32, copy=False)
                logits, angle = model(torch.from_numpy(context).to(device).unsqueeze(0))
                logits = logits[0]
                angle = angle[0]
            elif variant in ('task634', 'task635'):
                keep_logits, yaw_logits, angle, hidden = model.step(torch.from_numpy(state).to(device).unsqueeze(0), hidden)
                update_prob = float(torch.sigmoid(keep_logits[0]).item())
                pred_update_prob[idx] = update_prob
                pred_update_label[idx] = 1 if update_prob >= float(keep_threshold) else 0
                pred_bin_candidate = int(torch.argmax(yaw_logits[0]).item())
                pred_action_ids[idx] = pred_bin_candidate
                pred_bin = pred_bin_candidate if pred_update_label[idx] == 1 else prev_bin
            elif variant in UTILITY_ACTION_VARIANTS:
                utility, angle, hidden = model.step(torch.from_numpy(state).to(device).unsqueeze(0), hidden)
                utility = utility[0]
                score = utility.clone()
                active_temperature = float(score_temperature) if score_temperature is not None else 1.0
                if abs(active_temperature - 1.0) > 1e-8:
                    score = score / max(active_temperature, EPS)
                if score.ndim == 1:
                    switch_mask = torch.tensor(
                        utility_switch_costs(meta, variant, prev_action_id=prev_action_id),
                        device=score.device,
                    )
                    score = score - float(switch_cost) * switch_mask
                pred_action = int(torch.argmax(score).item())
                action_meta = utility_action_metadata(meta, variant)
                hold_candidates = np.where(np.asarray(action_meta['is_hold'], dtype=np.int64) > 0)[0]
                hold_action_id = int(hold_candidates[0]) if hold_candidates.size else 0
                if (
                    float(tau_hold) > 0.0 or
                    float(tau_margin) > 0.0 or
                    (tau_amb is not None and float(tau_hold_amb) > 0.0)
                ) and score.ndim == 1 and score.numel() > 0:
                    sorted_idx = torch.argsort(score, descending=True)
                    best_idx = int(sorted_idx[0].item())
                    second_idx = int(sorted_idx[1].item()) if sorted_idx.numel() > 1 else best_idx
                    best_score = float(score[best_idx].item())
                    second_score = float(score[second_idx].item()) if sorted_idx.numel() > 1 else best_score
                    hold_score = float(score[hold_action_id].item())
                    nonhold_candidates = [
                        action_id for action_id in range(score.numel())
                        if action_id != hold_action_id
                    ]
                    if nonhold_candidates:
                        best_nonhold_idx = max(nonhold_candidates, key=lambda action_id: float(score[action_id].item()))
                        best_nonhold_score = float(score[best_nonhold_idx].item())
                    else:
                        best_nonhold_idx = hold_action_id
                        best_nonhold_score = hold_score
                    best_hold_margin = best_score - hold_score
                    best_nonhold_hold_margin = best_nonhold_score - hold_score
                    best_second_margin = best_score - second_score
                    amb_value = float(ambiguity[idx]) if idx < ambiguity.shape[0] else 0.0
                    ambiguity_hold = (
                        tau_amb is not None and
                        amb_value >= float(tau_amb) and
                        best_idx != hold_action_id and
                        best_nonhold_hold_margin <= float(tau_hold_amb)
                    )
                    if best_idx != hold_action_id and (
                        best_nonhold_hold_margin <= float(tau_hold) or
                        best_second_margin <= float(tau_margin) or
                        ambiguity_hold
                    ):
                        pred_action = hold_action_id
                pred_action_ids[idx] = pred_action
                pred_action_scores[idx] = score.detach().cpu().numpy().astype(np.float32, copy=False)
                pred_yaw_rad[idx], pred_bin = utility_apply_action(meta, variant, pred_action, prev_yaw_rad, prev_bin=prev_bin)
            else:
                logits, angle, hidden = model.step(torch.from_numpy(state).to(device).unsqueeze(0), hidden)
                logits = logits[0]
                angle = angle[0]
                pred_action = int(torch.argmax(logits).item())
                pred_action_ids[idx] = pred_action
                if is_delta_variant(variant):
                    pred_bin = int((prev_bin + int(delta_values[pred_action])) % nb_bins)
                else:
                    pred_bin = pred_action
            pred_bins[idx] = pred_bin
            if variant not in UTILITY_ACTION_VARIANTS:
                pred_yaw_rad[idx] = float(yaw_bin_to_rad(pred_bin, float(meta['bin_step_deg']), int(meta['nb_bins'])))

            history_states.append(state)
            prev_prev_bin = prev_bin
            prev_bin = pred_bin
            if variant in UTILITY_ACTION_VARIANTS:
                prev_prev_yaw_rad = prev_yaw_rad
                prev_yaw_rad = float(pred_yaw_rad[idx])
                prev_action_id = int(pred_action_ids[idx])
            prev_ambiguity = float(ambiguity[idx])
            prev_dom = dominant[idx]
            prev_l3 = float(l3_conf[idx]) if idx < l3_conf.shape[0] else 0.0
            prev_obs = obs[idx]
            prev_dir_hist = dir_hist[idx] if hist_dim > 0 else None

    result = RolloutResult(
        file_id=file_id,
        pred_action_ids=pred_action_ids,
        pred_bins=pred_bins,
        pred_yaw_rad=pred_yaw_rad,
        states=states,
        target_action_ids=target_action_ids,
        teacher_bins=teacher_bins,
        teacher_yaw_rad=teacher_yaw_rad,
        pred_update_prob=pred_update_prob if variant in ('task634', 'task635') else None,
        pred_update_label=pred_update_label if variant in ('task634', 'task635') else None,
        teacher_update_label=teacher_keep_update if variant in ('task634', 'task635') else None,
        pred_action_scores=pred_action_scores,
        teacher_top2_margin=np.asarray(file_entry.get('{}_teacher_top1_margin'.format(prefix), []), dtype=np.float32) if variant in UTILITY_ACTION_VARIANTS else None,
        teacher_action_entropy=np.asarray(file_entry.get('{}_action_entropy'.format(prefix), []), dtype=np.float32) if variant in UTILITY_ACTION_VARIANTS else None,
        teacher_hold_vs_best_gain=np.asarray(file_entry.get('{}_hold_vs_best_gain'.format(prefix), []), dtype=np.float32) if variant in UTILITY_ACTION_VARIANTS else None,
    )
    return result


def build_teacher_sequences(dataset_payload, split_name, variant='task63a'):
    meta = dataset_payload['meta']
    sequences = []
    for file_id, file_entry in dataset_payload['files'].items():
        if file_entry['split'] != split_name:
            continue
        states = teacher_forced_states(file_entry, meta, variant=variant)
        if variant in UTILITY_ACTION_VARIANTS:
            prefix = utility_prefix(variant)
            target_key = '{}_teacher_delta_action'.format(prefix) if utility_is_delta_variant(variant) and '{}_teacher_delta_action'.format(prefix) in file_entry else '{}_teacher_top1_action'.format(prefix)
            seq = {
                'file_id': file_id,
                'states': states,
                'target_action': np.asarray(file_entry[target_key], dtype=np.int64),
                'target_aux_rad': np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32),
                'teacher_abs_bin': np.asarray(file_entry['{}_teacher_top1_yaw_bin'.format(prefix)], dtype=np.int64),
                'teacher_abs_rad': np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32),
                'target_utility': np.asarray(file_entry['{}_action_utilities'.format(prefix)], dtype=np.float32),
                'target_utility_raw': np.asarray(file_entry['{}_action_utilities_raw'.format(prefix)], dtype=np.float32),
                'teacher_top2_margin': np.asarray(file_entry['{}_teacher_top1_margin'.format(prefix)], dtype=np.float32),
                'teacher_action_entropy': np.asarray(file_entry['{}_action_entropy'.format(prefix)], dtype=np.float32),
                'teacher_hold_vs_best_gain': np.asarray(file_entry['{}_hold_vs_best_gain'.format(prefix)], dtype=np.float32),
            }
            sequences.append(seq)
            continue
        seq = {
            'file_id': file_id,
            'states': states,
            'target_action': compute_action_targets(file_entry['teacher_yaw_bin'], meta, variant),
            'target_aux_rad': np.asarray(file_entry['teacher_yaw_rad'], dtype=np.float32),
            'teacher_abs_bin': np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64),
            'teacher_abs_rad': np.asarray(file_entry['teacher_yaw_rad'], dtype=np.float32),
        }
        if variant in ('task634', 'task635'):
            keep_key = 'teacher_keep_update_task635' if variant == 'task635' else 'teacher_keep_update'
            utility_key = 'teacher_utility_weight_task635' if variant == 'task635' else 'teacher_utility_weight'
            seq['target_keep_update'] = np.asarray(file_entry[keep_key], dtype=np.float32)
            seq['target_yaw_bin'] = np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64)
            seq['utility_weight'] = np.asarray(file_entry[utility_key], dtype=np.float32)
        sequences.append(seq)
    return sequences


def build_rollout_sequences(
    model,
    variant,
    dataset_payload,
    split_name,
    context_len,
    device,
    keep_threshold=0.5,
    switch_cost=0.0,
    tau_hold=0.0,
    tau_margin=0.0,
    tau_amb=None,
    tau_hold_amb=0.0,
    score_temperature=1.0,
):
    meta = dataset_payload['meta']
    sequences = []
    rollout_results = []
    for file_id, file_entry in dataset_payload['files'].items():
        if file_entry['split'] != split_name:
            continue
        rollout = rollout_policy_on_file(
            model,
            variant,
            file_id,
            file_entry,
            meta,
            context_len,
            device,
            keep_threshold=keep_threshold,
            switch_cost=switch_cost,
            tau_hold=tau_hold,
            tau_margin=tau_margin,
            tau_amb=tau_amb,
            tau_hold_amb=tau_hold_amb,
            score_temperature=score_temperature,
        )
        if variant in UTILITY_ACTION_VARIANTS:
            prefix = utility_prefix(variant)
            target_key = '{}_teacher_delta_action'.format(prefix) if utility_is_delta_variant(variant) and '{}_teacher_delta_action'.format(prefix) in file_entry else '{}_teacher_top1_action'.format(prefix)
            seq = {
                'file_id': file_id,
                'states': rollout.states,
                'target_action': np.asarray(file_entry[target_key], dtype=np.int64),
                'target_aux_rad': np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32),
                'teacher_abs_bin': np.asarray(file_entry['{}_teacher_top1_yaw_bin'.format(prefix)], dtype=np.int64),
                'teacher_abs_rad': np.asarray(file_entry['{}_teacher_top1_yaw_rad'.format(prefix)], dtype=np.float32),
                'target_utility': np.asarray(file_entry['{}_action_utilities'.format(prefix)], dtype=np.float32),
                'target_utility_raw': np.asarray(file_entry['{}_action_utilities_raw'.format(prefix)], dtype=np.float32),
                'teacher_top2_margin': np.asarray(file_entry['{}_teacher_top1_margin'.format(prefix)], dtype=np.float32),
                'teacher_action_entropy': np.asarray(file_entry['{}_action_entropy'.format(prefix)], dtype=np.float32),
                'teacher_hold_vs_best_gain': np.asarray(file_entry['{}_hold_vs_best_gain'.format(prefix)], dtype=np.float32),
            }
            sequences.append(seq)
            rollout_results.append(rollout)
            continue
        seq = {
            'file_id': file_id,
            'states': rollout.states,
            'target_action': rollout.target_action_ids,
            'target_aux_rad': rollout.teacher_yaw_rad,
            'teacher_abs_bin': rollout.teacher_bins,
            'teacher_abs_rad': rollout.teacher_yaw_rad,
        }
        if variant in ('task634', 'task635'):
            keep_key = 'teacher_keep_update_task635' if variant == 'task635' else 'teacher_keep_update'
            utility_key = 'teacher_utility_weight_task635' if variant == 'task635' else 'teacher_utility_weight'
            seq['target_keep_update'] = np.asarray(file_entry[keep_key], dtype=np.float32)
            seq['target_yaw_bin'] = np.asarray(file_entry['teacher_yaw_bin'], dtype=np.int64)
            seq['utility_weight'] = np.asarray(file_entry[utility_key], dtype=np.float32)
        sequences.append(seq)
        rollout_results.append(rollout)
    return sequences, rollout_results


def summarize_rollout_metrics(rollout_results, meta, variant='task63a'):
    if variant in UTILITY_ACTION_VARIANTS:
        all_pred_actions = []
        all_target_actions = []
        all_pred_bins = []
        all_teacher_bins = []
        all_pred_yaw = []
        all_teacher_yaw = []
        all_pred_scores = []
        all_teacher_margins = []
        all_teacher_entropies = []
        all_teacher_hold_gain = []
        switch_rates = []
        per_file = {}
        action_count = action_space_size(meta, variant)
        action_hist = np.zeros((action_count,), dtype=np.int64)
        target_hist = np.zeros((action_count,), dtype=np.int64)

        for rollout in rollout_results:
            yaw_metrics = compute_action_metrics(
                rollout.pred_bins,
                rollout.teacher_bins,
                rollout.pred_yaw_rad,
                rollout.teacher_yaw_rad,
                int(meta['nb_bins']),
            )
            pred_actions = np.asarray(rollout.pred_action_ids, dtype=np.int64)
            target_actions = np.asarray(rollout.target_action_ids, dtype=np.int64)
            pred_scores = np.asarray(rollout.pred_action_scores, dtype=np.float32) if rollout.pred_action_scores is not None else np.zeros((pred_actions.shape[0], action_space_size(meta, variant)), dtype=np.float32)
            pred_margin = np.zeros((pred_scores.shape[0],), dtype=np.float32)
            pred_entropy = np.zeros((pred_scores.shape[0],), dtype=np.float32)
            if pred_scores.size:
                for idx in range(pred_scores.shape[0]):
                    score = pred_scores[idx] - np.max(pred_scores[idx])
                    prob = np.exp(score)
                    prob = prob / (np.sum(prob) + EPS)
                    sorted_score = np.sort(pred_scores[idx])[::-1]
                    pred_margin[idx] = float(sorted_score[0] - sorted_score[1]) if sorted_score.shape[0] > 1 else 0.0
                    pred_entropy[idx] = float(-(prob * np.log2(prob + EPS)).sum())

            metrics = {
                'accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
                'action_accuracy': float(np.mean(pred_actions == target_actions)) if pred_actions.size else 0.0,
                'action_mae': float(np.mean(
                    np.abs(pred_actions - target_actions)
                    if not utility_is_delta_variant(variant)
                    else np.abs(
                        utility_action_metadata(meta, variant)['delta_values'][pred_actions]
                        - utility_action_metadata(meta, variant)['delta_values'][target_actions]
                    )
                )) if pred_actions.size else 0.0,
                'yaw_bin_mae': yaw_metrics['yaw_bin_mae'],
                'yaw_deg_mae': yaw_metrics['yaw_deg_mae'],
                'final_absolute_yaw_sequence_mae': yaw_metrics['yaw_deg_mae'],
                'final_absolute_yaw_bin_mae': yaw_metrics['yaw_bin_mae'],
                'switch_rate': yaw_metrics['switch_rate'],
                'hold_ratio': float(np.mean(pred_actions == 0)) if pred_actions.size else 0.0,
                'yaw_drift_mean_deg': float(np.mean(np.abs(np.rad2deg(np.vectorize(wrap_angle_rad)(rollout.pred_yaw_rad))))) if rollout.pred_yaw_rad.size else 0.0,
                'top1_top2_margin_mean': float(np.mean(pred_margin)) if pred_margin.size else 0.0,
                'top1_top2_margin_min': float(np.min(pred_margin)) if pred_margin.size else 0.0,
                'top1_top2_margin_max': float(np.max(pred_margin)) if pred_margin.size else 0.0,
                'pred_action_entropy_mean': float(np.mean(pred_entropy)) if pred_entropy.size else 0.0,
                'teacher_top1_margin_mean': float(np.mean(rollout.teacher_top2_margin)) if rollout.teacher_top2_margin is not None and rollout.teacher_top2_margin.size else 0.0,
                'teacher_action_entropy_mean': float(np.mean(rollout.teacher_action_entropy)) if rollout.teacher_action_entropy is not None and rollout.teacher_action_entropy.size else 0.0,
                'teacher_hold_vs_best_gain_mean': float(np.mean(rollout.teacher_hold_vs_best_gain)) if rollout.teacher_hold_vs_best_gain is not None and rollout.teacher_hold_vs_best_gain.size else 0.0,
            }
            per_file[rollout.file_id] = metrics
            all_pred_actions.append(pred_actions)
            all_target_actions.append(target_actions)
            all_pred_bins.append(rollout.pred_bins)
            all_teacher_bins.append(rollout.teacher_bins)
            all_pred_yaw.append(rollout.pred_yaw_rad)
            all_teacher_yaw.append(rollout.teacher_yaw_rad)
            all_pred_scores.append(pred_scores)
            if rollout.teacher_top2_margin is not None and rollout.teacher_top2_margin.size:
                all_teacher_margins.append(np.asarray(rollout.teacher_top2_margin, dtype=np.float32))
            if rollout.teacher_action_entropy is not None and rollout.teacher_action_entropy.size:
                all_teacher_entropies.append(np.asarray(rollout.teacher_action_entropy, dtype=np.float32))
            if rollout.teacher_hold_vs_best_gain is not None and rollout.teacher_hold_vs_best_gain.size:
                all_teacher_hold_gain.append(np.asarray(rollout.teacher_hold_vs_best_gain, dtype=np.float32))
            switch_rates.append(metrics['switch_rate'])
            np.add.at(action_hist, pred_actions, 1)
            np.add.at(target_hist, target_actions, 1)

        if not all_pred_actions:
            return {
                'accuracy': 0.0,
                'action_accuracy': 0.0,
                'action_mae': 0.0,
                'yaw_bin_mae': 0.0,
                'yaw_deg_mae': 0.0,
                'final_absolute_yaw_sequence_mae': 0.0,
                'final_absolute_yaw_bin_mae': 0.0,
                'switch_rate': 0.0,
                'top1_top2_margin_mean': 0.0,
                'pred_action_entropy_mean': 0.0,
                'teacher_top1_margin_mean': 0.0,
                'teacher_action_entropy_mean': 0.0,
                'teacher_hold_vs_best_gain_mean': 0.0,
                'num_files': 0,
                'num_segments': 0,
                'per_file': {},
            }

        flat_yaw = compute_action_metrics(
            np.concatenate(all_pred_bins, axis=0),
            np.concatenate(all_teacher_bins, axis=0),
            np.concatenate(all_pred_yaw, axis=0),
            np.concatenate(all_teacher_yaw, axis=0),
            int(meta['nb_bins']),
        )
        flat_pred_actions = np.concatenate(all_pred_actions, axis=0)
        flat_target_actions = np.concatenate(all_target_actions, axis=0)
        flat_pred_scores = np.concatenate(all_pred_scores, axis=0) if all_pred_scores else np.zeros((0, action_space_size(meta, variant)), dtype=np.float32)
        flat_margin = []
        flat_entropy = []
        for row in flat_pred_scores:
            score = row - np.max(row)
            prob = np.exp(score)
            prob = prob / (np.sum(prob) + EPS)
            sorted_score = np.sort(row)[::-1]
            flat_margin.append(float(sorted_score[0] - sorted_score[1]) if sorted_score.shape[0] > 1 else 0.0)
            flat_entropy.append(float(-(prob * np.log2(prob + EPS)).sum()))

        teacher_margin = np.concatenate(all_teacher_margins, axis=0) if all_teacher_margins else np.zeros((0,), dtype=np.float32)
        teacher_entropy = np.concatenate(all_teacher_entropies, axis=0) if all_teacher_entropies else np.zeros((0,), dtype=np.float32)
        teacher_hold_gain = np.concatenate(all_teacher_hold_gain, axis=0) if all_teacher_hold_gain else np.zeros((0,), dtype=np.float32)
        if utility_is_delta_variant(variant):
            delta_values = np.asarray(utility_action_metadata(meta, variant)['delta_values'], dtype=np.int64)
            flat_action_err = np.abs(delta_values[flat_pred_actions] - delta_values[flat_target_actions])
        else:
            flat_action_err = np.abs(flat_pred_actions - flat_target_actions)
        pred_hold_ratio = float(np.mean(flat_pred_actions == 0)) if flat_pred_actions.size else 0.0
        yaw_drift_deg = float(np.mean(np.abs(np.rad2deg(np.vectorize(wrap_angle_rad)(np.concatenate(all_pred_yaw, axis=0)))))) if all_pred_yaw else 0.0

        return {
            'accuracy': float(np.mean(flat_pred_actions == flat_target_actions)),
            'action_accuracy': float(np.mean(flat_pred_actions == flat_target_actions)),
            'action_mae': float(np.mean(flat_action_err)) if flat_action_err.size else 0.0,
            'yaw_bin_mae': flat_yaw['yaw_bin_mae'],
            'yaw_deg_mae': flat_yaw['yaw_deg_mae'],
            'final_absolute_yaw_sequence_mae': flat_yaw['yaw_deg_mae'],
            'final_absolute_yaw_bin_mae': flat_yaw['yaw_bin_mae'],
            'switch_rate': float(np.mean(switch_rates)) if switch_rates else 0.0,
            'hold_ratio': pred_hold_ratio,
            'action_histogram': (action_hist / max(int(np.sum(action_hist)), 1)).astype(np.float32).tolist(),
            'target_action_histogram': (target_hist / max(int(np.sum(target_hist)), 1)).astype(np.float32).tolist(),
            'yaw_drift_mean_deg': yaw_drift_deg,
            'top1_top2_margin_mean': float(np.mean(flat_margin)) if flat_margin else 0.0,
            'top1_top2_margin_min': float(np.min(flat_margin)) if flat_margin else 0.0,
            'top1_top2_margin_max': float(np.max(flat_margin)) if flat_margin else 0.0,
            'pred_action_entropy_mean': float(np.mean(flat_entropy)) if flat_entropy else 0.0,
            'teacher_top1_margin_mean': float(np.mean(teacher_margin)) if teacher_margin.size else 0.0,
            'teacher_action_entropy_mean': float(np.mean(teacher_entropy)) if teacher_entropy.size else 0.0,
            'teacher_hold_vs_best_gain_mean': float(np.mean(teacher_hold_gain)) if teacher_hold_gain.size else 0.0,
            'num_files': len(all_pred_actions),
            'num_segments': int(sum(arr.shape[0] for arr in all_pred_actions)),
            'per_file': per_file,
        }

    if variant in ('task634', 'task635'):
        all_pred_bins = []
        all_teacher_bins = []
        all_pred_yaw = []
        all_teacher_yaw = []
        all_pred_update = []
        all_teacher_update = []
        per_file = {}
        switch_rates = []

        for rollout in rollout_results:
            full_metrics = compute_action_metrics(
                rollout.pred_bins,
                rollout.teacher_bins,
                rollout.pred_yaw_rad,
                rollout.teacher_yaw_rad,
                int(meta['nb_bins']),
            )
            teacher_update = np.asarray(rollout.teacher_update_label, dtype=np.int64)
            pred_update = np.asarray(rollout.pred_update_label, dtype=np.int64)
            keep_metrics = compute_binary_metrics(pred_update, teacher_update)
            update_mask = teacher_update == 1
            if np.any(update_mask):
                update_yaw_metrics = compute_action_metrics(
                    rollout.pred_bins[update_mask],
                    rollout.teacher_bins[update_mask],
                    rollout.pred_yaw_rad[update_mask],
                    rollout.teacher_yaw_rad[update_mask],
                    int(meta['nb_bins']),
                )
            else:
                update_yaw_metrics = {
                    'accuracy': 0.0,
                    'yaw_bin_mae': 0.0,
                    'yaw_deg_mae': 0.0,
                    'switch_rate': 0.0,
                }
            metrics = {
                'accuracy': full_metrics['accuracy'],
                'yaw_bin_mae': full_metrics['yaw_bin_mae'],
                'yaw_deg_mae': full_metrics['yaw_deg_mae'],
                'final_absolute_yaw_sequence_mae': full_metrics['yaw_deg_mae'],
                'final_absolute_yaw_bin_mae': full_metrics['yaw_bin_mae'],
                'switch_rate': full_metrics['switch_rate'],
                'keep_update_accuracy': keep_metrics['accuracy'],
                'update_precision': keep_metrics['precision'],
                'update_recall': keep_metrics['recall'],
                'update_f1': keep_metrics['f1'],
                'yaw_accuracy_update_only': update_yaw_metrics['accuracy'],
                'yaw_bin_mae_update_only': update_yaw_metrics['yaw_bin_mae'],
                'yaw_deg_mae_update_only': update_yaw_metrics['yaw_deg_mae'],
                'teacher_update_ratio': keep_metrics['target_positive_ratio'],
                'predicted_update_ratio': keep_metrics['pred_positive_ratio'],
                'predicted_keep_ratio': keep_metrics['pred_negative_ratio'],
                'update_ratio_gap': float(keep_metrics['pred_positive_ratio'] - keep_metrics['target_positive_ratio']),
                'update_ratio_gap_abs': float(abs(keep_metrics['pred_positive_ratio'] - keep_metrics['target_positive_ratio'])),
                'action_accuracy': full_metrics['accuracy'],
                'action_mae': full_metrics['yaw_bin_mae'],
            }
            per_file[rollout.file_id] = metrics
            all_pred_bins.append(rollout.pred_bins)
            all_teacher_bins.append(rollout.teacher_bins)
            all_pred_yaw.append(rollout.pred_yaw_rad)
            all_teacher_yaw.append(rollout.teacher_yaw_rad)
            all_pred_update.append(pred_update)
            all_teacher_update.append(teacher_update)
            switch_rates.append(metrics['switch_rate'])

        if not all_pred_bins:
            return {
                'accuracy': 0.0,
                'yaw_bin_mae': 0.0,
                'yaw_deg_mae': 0.0,
                'final_absolute_yaw_sequence_mae': 0.0,
                'final_absolute_yaw_bin_mae': 0.0,
                'switch_rate': 0.0,
                'keep_update_accuracy': 0.0,
                'update_precision': 0.0,
                'update_recall': 0.0,
                'update_f1': 0.0,
                'yaw_accuracy_update_only': 0.0,
                'yaw_bin_mae_update_only': 0.0,
                'yaw_deg_mae_update_only': 0.0,
                'teacher_update_ratio': 0.0,
                'predicted_update_ratio': 0.0,
                'predicted_keep_ratio': 0.0,
                'update_ratio_gap': 0.0,
                'update_ratio_gap_abs': 0.0,
                'num_files': 0,
                'num_segments': 0,
                'per_file': {},
            }

        flat_full = compute_action_metrics(
            np.concatenate(all_pred_bins, axis=0),
            np.concatenate(all_teacher_bins, axis=0),
            np.concatenate(all_pred_yaw, axis=0),
            np.concatenate(all_teacher_yaw, axis=0),
            int(meta['nb_bins']),
        )
        flat_keep = compute_binary_metrics(
            np.concatenate(all_pred_update, axis=0),
            np.concatenate(all_teacher_update, axis=0),
        )
        flat_update_mask = np.concatenate(all_teacher_update, axis=0) == 1
        if np.any(flat_update_mask):
            flat_update = compute_action_metrics(
                np.concatenate(all_pred_bins, axis=0)[flat_update_mask],
                np.concatenate(all_teacher_bins, axis=0)[flat_update_mask],
                np.concatenate(all_pred_yaw, axis=0)[flat_update_mask],
                np.concatenate(all_teacher_yaw, axis=0)[flat_update_mask],
                int(meta['nb_bins']),
            )
        else:
            flat_update = {
                'accuracy': 0.0,
                'yaw_bin_mae': 0.0,
                'yaw_deg_mae': 0.0,
                'switch_rate': 0.0,
            }

        return {
            'accuracy': flat_full['accuracy'],
            'yaw_bin_mae': flat_full['yaw_bin_mae'],
            'yaw_deg_mae': flat_full['yaw_deg_mae'],
            'final_absolute_yaw_sequence_mae': flat_full['yaw_deg_mae'],
            'final_absolute_yaw_bin_mae': flat_full['yaw_bin_mae'],
            'switch_rate': float(np.mean(switch_rates)) if switch_rates else 0.0,
            'keep_update_accuracy': flat_keep['accuracy'],
            'update_precision': flat_keep['precision'],
            'update_recall': flat_keep['recall'],
            'update_f1': flat_keep['f1'],
            'yaw_accuracy_update_only': flat_update['accuracy'],
            'yaw_bin_mae_update_only': flat_update['yaw_bin_mae'],
            'yaw_deg_mae_update_only': flat_update['yaw_deg_mae'],
            'teacher_update_ratio': flat_keep['target_positive_ratio'],
            'predicted_update_ratio': flat_keep['pred_positive_ratio'],
            'predicted_keep_ratio': flat_keep['pred_negative_ratio'],
            'update_ratio_gap': float(flat_keep['pred_positive_ratio'] - flat_keep['target_positive_ratio']),
            'update_ratio_gap_abs': float(abs(flat_keep['pred_positive_ratio'] - flat_keep['target_positive_ratio'])),
            'action_accuracy': flat_full['accuracy'],
            'action_mae': flat_full['yaw_bin_mae'],
            'num_files': len(all_pred_bins),
            'num_segments': int(sum(arr.shape[0] for arr in all_pred_bins)),
            'per_file': per_file,
        }

    nb_bins = int(meta['nb_bins'])
    delta_values = delta_action_values(meta)
    all_pred_actions = []
    all_target_actions = []
    all_pred_bins = []
    all_teacher_bins = []
    all_pred_yaw = []
    all_teacher_yaw = []
    switch_rates = []
    per_file = {}
    for rollout in rollout_results:
        yaw_metrics = compute_action_metrics(
            rollout.pred_bins,
            rollout.teacher_bins,
            rollout.pred_yaw_rad,
            rollout.teacher_yaw_rad,
            nb_bins,
        )
        if is_delta_variant(variant):
            action_err = np.abs(delta_values[np.asarray(rollout.pred_action_ids, dtype=np.int64)] - delta_values[np.asarray(rollout.target_action_ids, dtype=np.int64)])
        else:
            action_err = circular_bin_error(rollout.pred_action_ids, rollout.target_action_ids, action_space_size(meta, variant))
        metrics = dict(yaw_metrics)
        metrics['action_accuracy'] = float(np.mean(np.asarray(rollout.pred_action_ids) == np.asarray(rollout.target_action_ids)))
        metrics['action_mae'] = float(np.mean(action_err)) if np.size(action_err) else 0.0
        metrics['accuracy'] = metrics['action_accuracy']
        per_file[rollout.file_id] = metrics
        all_pred_actions.append(np.asarray(rollout.pred_action_ids, dtype=np.int64))
        all_target_actions.append(np.asarray(rollout.target_action_ids, dtype=np.int64))
        all_pred_bins.append(rollout.pred_bins)
        all_teacher_bins.append(rollout.teacher_bins)
        all_pred_yaw.append(rollout.pred_yaw_rad)
        all_teacher_yaw.append(rollout.teacher_yaw_rad)
        switch_rates.append(metrics['switch_rate'])

    if not all_pred_bins:
        return {
            'accuracy': 0.0,
            'yaw_bin_mae': 0.0,
            'yaw_deg_mae': 0.0,
            'switch_rate': 0.0,
            'num_files': 0,
            'num_segments': 0,
            'per_file': {},
        }

    flat_metrics = compute_action_metrics(
        np.concatenate(all_pred_bins, axis=0),
        np.concatenate(all_teacher_bins, axis=0),
        np.concatenate(all_pred_yaw, axis=0),
        np.concatenate(all_teacher_yaw, axis=0),
        nb_bins,
    )
    if is_delta_variant(variant):
        flat_action_err = np.abs(delta_values[np.concatenate(all_pred_actions, axis=0)] - delta_values[np.concatenate(all_target_actions, axis=0)])
    else:
        flat_action_err = circular_bin_error(
            np.concatenate(all_pred_actions, axis=0),
            np.concatenate(all_target_actions, axis=0),
            action_space_size(meta, variant),
        )
    flat_metrics['action_accuracy'] = float(np.mean(np.concatenate(all_pred_actions, axis=0) == np.concatenate(all_target_actions, axis=0)))
    flat_metrics['action_mae'] = float(np.mean(flat_action_err)) if np.size(flat_action_err) else 0.0
    flat_metrics['accuracy'] = flat_metrics['action_accuracy']
    flat_metrics['switch_rate'] = float(np.mean(switch_rates)) if switch_rates else 0.0
    flat_metrics['num_files'] = len(all_pred_bins)
    flat_metrics['num_segments'] = int(sum(arr.shape[0] for arr in all_pred_bins))
    flat_metrics['per_file'] = per_file
    return flat_metrics


def export_rollout_actions(output_dir, rollout_results, meta):
    ensure_dir(output_dir)
    update_frames = int(meta['update_frames'])
    label_hop_len_s = float(meta['label_hop_len_s'])
    nb_bins = int(meta['nb_bins'])
    bin_step_deg = float(meta['bin_step_deg'])
    step_deg = max(bin_step_deg, EPS)

    for rollout in rollout_results:
        csv_path = os.path.join(output_dir, '{}.csv'.format(rollout.file_id))
        with open(csv_path, 'w') as fid:
            fid.write(
                'file_id,segment_idx,start_label_frame,start_time_s,duration_frames,'
                'yaw_rad,yaw_deg,yaw_bin,oracle_mode,oracle_update_frames,oracle_slew_deg_per_sec\n'
            )
            for idx, pred_bin in enumerate(rollout.pred_bins.tolist()):
                if hasattr(rollout, 'pred_yaw_rad') and np.size(rollout.pred_yaw_rad) > idx:
                    yaw_rad = float(rollout.pred_yaw_rad[idx])
                else:
                    yaw_rad = float(yaw_bin_to_rad(pred_bin, bin_step_deg, nb_bins))
                yaw_deg = float(np.rad2deg(yaw_rad))
                yaw_wrapped = ((yaw_deg + 180.0) % 360.0) - 180.0
                yaw_bin = int(np.floor((yaw_wrapped + 180.0) / step_deg))
                yaw_bin = min(max(yaw_bin, 0), nb_bins - 1)
                fid.write(
                    '{},{},{},{:.3f},{},{:.6f},{:.3f},{},{},{},{}\n'.format(
                        rollout.file_id,
                        idx,
                        idx * update_frames,
                        idx * update_frames * label_hop_len_s,
                        update_frames,
                        yaw_rad,
                        yaw_deg,
                        yaw_bin,
                        'policy',
                        update_frames,
                        0.0,
                    )
                )
        if rollout.pred_action_scores is not None:
            np.savez_compressed(
                os.path.join(output_dir, '{}_utility_trace.npz'.format(rollout.file_id)),
                pred_action_ids=np.asarray(rollout.pred_action_ids, dtype=np.int64),
                pred_bins=np.asarray(rollout.pred_bins, dtype=np.int64),
                pred_yaw_rad=np.asarray(rollout.pred_yaw_rad, dtype=np.float32),
                target_action_ids=np.asarray(rollout.target_action_ids, dtype=np.int64),
                teacher_bins=np.asarray(rollout.teacher_bins, dtype=np.int64),
                teacher_yaw_rad=np.asarray(rollout.teacher_yaw_rad, dtype=np.float32),
                pred_action_scores=np.asarray(rollout.pred_action_scores, dtype=np.float32),
            )


def build_class_weights(sequences, nb_bins):
    counts = np.zeros((nb_bins,), dtype=np.float64)
    for seq in sequences:
        bins = np.asarray(seq['target_action'], dtype=np.int64)
        uniq, cnt = np.unique(bins, return_counts=True)
        counts[uniq] += cnt
    counts = np.maximum(counts, 1.0)
    weights = np.sum(counts) / (counts * nb_bins)
    weights = weights / np.mean(weights)
    return torch.tensor(weights.astype(np.float32))


def build_task634_yaw_class_weights(sequences, nb_bins):
    counts = np.zeros((nb_bins,), dtype=np.float64)
    for seq in sequences:
        if 'target_keep_update' not in seq or 'target_yaw_bin' not in seq:
            continue
        update_mask = np.asarray(seq['target_keep_update'], dtype=np.float32) > 0.5
        yaw_bins = np.asarray(seq['target_yaw_bin'], dtype=np.int64)
        if not np.any(update_mask):
            continue
        uniq, cnt = np.unique(yaw_bins[update_mask], return_counts=True)
        counts[uniq] += cnt
    counts = np.maximum(counts, 1.0)
    weights = np.sum(counts) / (counts * max(int(nb_bins), 1))
    weights = weights / np.mean(weights)
    return torch.tensor(weights.astype(np.float32))


def build_task634_keep_pos_weight(sequences):
    positives = 0.0
    negatives = 0.0
    for seq in sequences:
        keep_update = np.asarray(seq.get('target_keep_update', []), dtype=np.float32)
        positives += float(np.sum(keep_update > 0.5))
        negatives += float(np.sum(keep_update <= 0.5))
    return float(max(negatives, 1.0) / max(positives, 1.0))
