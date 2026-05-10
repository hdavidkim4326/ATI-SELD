#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import parameters
from eval_task640 import build_gaps, compare_refs, pick_device
from task63_policy import ensure_dir, sanitize_tag
from task640_model import RolloutResult, action_meta_from_dataset, apply_absolute_action, summarize_rollouts
from task642_pipeline import standardize
from task650_pipeline import evaluate_rollout_bundle
from task700_pipeline import default_paths, softmax_np

EPS = 1e-8
ACTION_COUNT = 8
GATE_KEEP = 0
GATE_OVERRIDE = 1
GATE_IGNORE = -1
FAMILY_LEFT = 0
FAMILY_CENTER = 1
FAMILY_RIGHT = 2
FAMILY_IGNORE = -1
FAMILY_NAMES = ['left', 'center', 'right']
FULL_FAMILY_ACTIONS = {
    FAMILY_LEFT: (1, 2, 3),
    FAMILY_CENTER: (0, 4),
    FAMILY_RIGHT: (5, 6, 7),
}
INFERENCE_FAMILY_ACTIONS = {
    FAMILY_LEFT: (2, 3),
    FAMILY_CENTER: (0, 4),
    FAMILY_RIGHT: (5, 6),
}
VARIANT_CONFIGS = {
    'task703B_h1_h128_gm0p02_cm0p01': {
        'horizon': 1,
        'hidden_dim': 128,
        'gate_pos_margin': 0.02,
        'keep_margin': 0.005,
        'chooser_margin': 0.01,
        'eval_positive_margin': 0.01,
    },
    'task703B_h1_h256_gm0p02_cm0p01': {
        'horizon': 1,
        'hidden_dim': 256,
        'gate_pos_margin': 0.02,
        'keep_margin': 0.005,
        'chooser_margin': 0.01,
        'eval_positive_margin': 0.01,
    },
    'task703B_h1_h128_gm0p03_cm0p02': {
        'horizon': 1,
        'hidden_dim': 128,
        'gate_pos_margin': 0.03,
        'keep_margin': 0.005,
        'chooser_margin': 0.02,
        'eval_positive_margin': 0.01,
    },
}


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


@dataclass
class GateChooserArtifacts:
    gate_model: nn.Module
    chooser_model: nn.Module
    feature_mean: np.ndarray
    feature_std: np.ndarray
    gate_train_summary: dict
    gate_val_summary: dict
    chooser_train_summary: dict
    chooser_val_summary: dict
    history: list
    gate_class_weights: np.ndarray
    chooser_class_weights: np.ndarray


class SmallMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
        )

    def forward(self, x):
        return self.net(x)


class DenseDataset(torch.utils.data.Dataset):
    def __init__(self, features, labels, extra=None):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.extra = extra or {}

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, idx):
        return {
            'feature': torch.from_numpy(self.features[idx]),
            'label': torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


def split_file_ids(payload, split_name):
    if split_name == 'all':
        return list(payload['files'].keys())
    ids = list(payload.get(f'{split_name}_file_ids', []))
    if ids:
        return ids
    if split_name in ('val', 'eval', 'smallval'):
        return list(payload['files'].keys())
    return []


def load_refs(split_name, teacher_task_id):
    defaults = default_paths('smallval' if split_name == 'smallval' else 'smoke', teacher_task_id)
    subset = 'smallval8' if split_name == 'smallval' else 'smoke'
    refs = compare_refs(
        subset,
        task634_ref=defaults['task634_ref'],
        task635_ref=defaults['task635_ref'],
        task636_ref=defaults['task636_ref'],
        task639v3_ref=defaults['task639v3_ref'],
        task640v3_ref=defaults['task640v3_ref'],
        task640v2_ref=defaults['task640v2_ref'],
    )
    task702_ref = os.path.join(os.getcwd(), 'policy_eval', 'task702_cls_h1_h256_selectorA', 'smallval' if split_name == 'smallval' else 'smoke', 'summary.json')
    if os.path.isfile(task702_ref):
        refs['task702_best'] = json.load(open(task702_ref, 'r', encoding='utf-8'))['induced_seld']['SELD']
    return refs


def family_scores_from_adv(adv_row):
    adv_row = np.asarray(adv_row, dtype=np.float32)
    return np.asarray([
        float(np.max(adv_row[list(FULL_FAMILY_ACTIONS[FAMILY_LEFT])])),
        float(np.max(adv_row[list(FULL_FAMILY_ACTIONS[FAMILY_CENTER])])),
        float(np.max(adv_row[list(FULL_FAMILY_ACTIONS[FAMILY_RIGHT])])),
    ], dtype=np.float32)


def build_gate_and_chooser_tables(adv_table, gate_pos_margin, keep_margin, chooser_margin):
    adv = np.asarray(adv_table, dtype=np.float32)
    flat = adv.reshape(-1, ACTION_COUNT)
    best_action = np.argmax(flat, axis=1).astype(np.int64)
    best_adv = flat[np.arange(flat.shape[0]), best_action].astype(np.float32)
    fam = np.stack([family_scores_from_adv(row) for row in flat], axis=0)
    best_family = np.argmax(fam, axis=1).astype(np.int64)
    second_family = np.partition(fam, -2, axis=1)[:, -2]
    family_margin = (fam[np.arange(fam.shape[0]), best_family] - second_family).astype(np.float32)
    gate = np.full(best_adv.shape, GATE_IGNORE, dtype=np.int8)
    gate[best_adv <= float(keep_margin)] = GATE_KEEP
    gate[best_adv >= float(gate_pos_margin)] = GATE_OVERRIDE
    chooser = np.full(best_adv.shape, FAMILY_IGNORE, dtype=np.int8)
    chooser[(gate == GATE_OVERRIDE) & (family_margin >= float(chooser_margin))] = best_family[(gate == GATE_OVERRIDE) & (family_margin >= float(chooser_margin))]
    return {
        'best_action': best_action.reshape(adv.shape[:-1]),
        'best_advantage': best_adv.reshape(adv.shape[:-1]),
        'family_scores': fam.reshape(*adv.shape[:-1], 3),
        'best_family': best_family.reshape(adv.shape[:-1]),
        'family_margin': family_margin.reshape(adv.shape[:-1]),
        'gate_label': gate.reshape(adv.shape[:-1]),
        'chooser_label': chooser.reshape(adv.shape[:-1]),
    }


def pool_family_action_features(action_features):
    action_features = np.asarray(action_features, dtype=np.float32)
    pooled = []
    for family_id in range(3):
        pooled.append(np.max(action_features[list(FULL_FAMILY_ACTIONS[family_id])], axis=0))
    return np.concatenate(pooled, axis=0).astype(np.float32)


def family_prob_stats(base_prob):
    base_prob = np.asarray(base_prob, dtype=np.float32)
    stats = []
    for family_id in range(3):
        vals = base_prob[list(FULL_FAMILY_ACTIONS[family_id])]
        stats.append(float(np.max(vals)))
        stats.append(float(np.mean(vals)))
    return np.asarray(stats, dtype=np.float32)


def make_state_features(state_feature, action_features, base_action, base_prob):
    state_feature = np.asarray(state_feature, dtype=np.float32)
    base_prob = np.asarray(base_prob, dtype=np.float32)
    base_onehot = np.eye(ACTION_COUNT, dtype=np.float32)[int(base_action)]
    family_feat = pool_family_action_features(action_features)
    fam_prob = family_prob_stats(base_prob)
    return np.concatenate([state_feature, family_feat, base_prob, base_onehot, fam_prob], axis=0).astype(np.float32)


class GateDataset(DenseDataset):
    def __init__(self, target_payload, split_name, horizon):
        features = []
        labels = []
        file_ids = split_file_ids(target_payload, split_name)
        for file_id in file_ids:
            target_file = target_payload['files'][file_id]
            raw_file = target_payload['files_raw'][file_id]
            state = np.asarray(target_file['state_features'], dtype=np.float32)
            action = np.asarray(target_file['action_features'], dtype=np.float32)
            gate = np.asarray(target_file['gate_label_tables'][int(horizon)], dtype=np.int8)
            base_action = np.asarray(target_file['base_action_table'], dtype=np.int64)
            score = np.asarray(raw_file['score_table'], dtype=np.float32)
            mask = gate.reshape(-1) != GATE_IGNORE
            if not np.any(mask):
                continue
            state_flat = state.reshape(-1, state.shape[-1])
            action_flat = action.reshape(-1, ACTION_COUNT, action.shape[-1])
            gate_flat = gate.reshape(-1)
            base_flat = base_action.reshape(-1)
            score_flat = np.repeat(score.reshape(-1, ACTION_COUNT), state.shape[2], axis=0)
            for idx in np.where(mask)[0].tolist():
                features.append(make_state_features(state_flat[idx], action_flat[idx], int(base_flat[idx]), softmax_np(score_flat[idx])))
                labels.append(int(gate_flat[idx]))
        super().__init__(features if features else np.zeros((0,1), dtype=np.float32), labels if labels else np.zeros((0,), dtype=np.int64))


class ChooserDataset(DenseDataset):
    def __init__(self, target_payload, split_name, horizon):
        features = []
        labels = []
        file_ids = split_file_ids(target_payload, split_name)
        for file_id in file_ids:
            target_file = target_payload['files'][file_id]
            raw_file = target_payload['files_raw'][file_id]
            state = np.asarray(target_file['state_features'], dtype=np.float32)
            action = np.asarray(target_file['action_features'], dtype=np.float32)
            chooser = np.asarray(target_file['chooser_label_tables'][int(horizon)], dtype=np.int8)
            base_action = np.asarray(target_file['base_action_table'], dtype=np.int64)
            score = np.asarray(raw_file['score_table'], dtype=np.float32)
            mask = chooser.reshape(-1) != FAMILY_IGNORE
            if not np.any(mask):
                continue
            state_flat = state.reshape(-1, state.shape[-1])
            action_flat = action.reshape(-1, ACTION_COUNT, action.shape[-1])
            chooser_flat = chooser.reshape(-1)
            base_flat = base_action.reshape(-1)
            score_flat = np.repeat(score.reshape(-1, ACTION_COUNT), state.shape[2], axis=0)
            for idx in np.where(mask)[0].tolist():
                features.append(make_state_features(state_flat[idx], action_flat[idx], int(base_flat[idx]), softmax_np(score_flat[idx])))
                labels.append(int(chooser_flat[idx]))
        super().__init__(features if features else np.zeros((0,1), dtype=np.float32), labels if labels else np.zeros((0,), dtype=np.int64))


def evaluate_model(model, dataset, device, num_classes, class_weights=None, batch_size=1024):
    if len(dataset) == 0:
        return {'loss': 0.0, 'accuracy': 0.0}
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(int(batch_size), len(dataset)), shuffle=False)
    probs_all = []
    labels_all = []
    losses = []
    weight_tensor = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    with torch.no_grad():
        for batch in loader:
            feat = batch['feature'].to(device)
            label = batch['label'].to(device)
            logits = model(feat)
            loss = F.cross_entropy(logits, label, weight=weight_tensor)
            losses.append(float(loss.item()))
            probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
            labels_all.append(label.cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    pred = np.argmax(probs, axis=1)
    summary = {
        'loss': float(np.mean(losses)) if losses else 0.0,
        'accuracy': float(np.mean(pred == labels)) if labels.size else 0.0,
        'predicted_positive_rate': float(np.mean(pred == GATE_OVERRIDE)) if num_classes == 2 and labels.size else 0.0,
        'true_positive_rate': float(np.mean(labels == GATE_OVERRIDE)) if num_classes == 2 and labels.size else 0.0,
    }
    if num_classes == 2:
        tp = int(np.sum((pred == GATE_OVERRIDE) & (labels == GATE_OVERRIDE)))
        fp = int(np.sum((pred == GATE_OVERRIDE) & (labels != GATE_OVERRIDE)))
        fn = int(np.sum((pred != GATE_OVERRIDE) & (labels == GATE_OVERRIDE)))
        precision = float(tp) / float(max(tp + fp, 1))
        recall = float(tp) / float(max(tp + fn, 1))
        summary.update({
            'override_precision': precision,
            'override_recall': recall,
            'override_f1': 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall),
        })
    else:
        per_family = []
        for family_id, family_name in enumerate(FAMILY_NAMES):
            mask = labels == family_id
            per_family.append({
                'family_id': family_id,
                'family': family_name,
                'accuracy': float(np.mean(pred[mask] == labels[mask])) if np.any(mask) else 0.0,
                'support': int(np.sum(mask)),
            })
        summary['per_family_rows'] = per_family
    return summary


def train_models(target_payload, variant_cfg, batch_size, max_epochs, lr, weight_decay, device):
    horizon = int(variant_cfg['horizon'])
    gate_train = GateDataset(target_payload, 'train', horizon)
    gate_val = GateDataset(target_payload, 'val', horizon)
    chooser_train = ChooserDataset(target_payload, 'train', horizon)
    chooser_val = ChooserDataset(target_payload, 'val', horizon)
    if len(gate_train) == 0 or len(gate_val) == 0 or len(chooser_train) == 0 or len(chooser_val) == 0:
        raise RuntimeError('empty train/val dataset for task703 gate or chooser')
    gate_train_std, gate_val_std, feat_mean, feat_std = standardize(gate_train.features, gate_val.features)
    gate_train.features = gate_train_std
    gate_val.features = gate_val_std
    chooser_train.features = ((chooser_train.features - feat_mean) / feat_std).astype(np.float32)
    chooser_val.features = ((chooser_val.features - feat_mean) / feat_std).astype(np.float32)

    gate_counts = np.bincount(gate_train.labels, minlength=2).astype(np.float32)
    chooser_counts = np.bincount(chooser_train.labels, minlength=3).astype(np.float32)
    gate_weights = gate_counts.sum() / np.clip(gate_counts, 1.0, None)
    chooser_weights = chooser_counts.sum() / np.clip(chooser_counts, 1.0, None)
    gate_weights = gate_weights / max(float(np.mean(gate_weights)), EPS)
    chooser_weights = chooser_weights / max(float(np.mean(chooser_weights)), EPS)

    gate_model = SmallMLP(gate_train.features.shape[1], int(variant_cfg['hidden_dim']), 2).to(device)
    chooser_model = SmallMLP(chooser_train.features.shape[1], int(variant_cfg['hidden_dim']), 3).to(device)
    gate_opt = torch.optim.Adam(gate_model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    chooser_opt = torch.optim.Adam(chooser_model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    gate_w = torch.tensor(gate_weights, dtype=torch.float32, device=device)
    chooser_w = torch.tensor(chooser_weights, dtype=torch.float32, device=device)
    gate_loader = torch.utils.data.DataLoader(gate_train, batch_size=min(int(batch_size), len(gate_train)), shuffle=True)
    chooser_loader = torch.utils.data.DataLoader(chooser_train, batch_size=min(int(batch_size), len(chooser_train)), shuffle=True)

    best = None
    best_gate_state = None
    best_chooser_state = None
    history = []
    for epoch in range(1, int(max_epochs) + 1):
        gate_model.train()
        gate_losses = []
        for batch in gate_loader:
            feat = batch['feature'].to(device)
            label = batch['label'].to(device)
            gate_opt.zero_grad()
            logits = gate_model(feat)
            loss = F.cross_entropy(logits, label, weight=gate_w)
            loss.backward()
            gate_opt.step()
            gate_losses.append(float(loss.item()))
        chooser_model.train()
        chooser_losses = []
        for batch in chooser_loader:
            feat = batch['feature'].to(device)
            label = batch['label'].to(device)
            chooser_opt.zero_grad()
            logits = chooser_model(feat)
            loss = F.cross_entropy(logits, label, weight=chooser_w)
            loss.backward()
            chooser_opt.step()
            chooser_losses.append(float(loss.item()))
        gate_train_eval = evaluate_model(gate_model, gate_train, device, 2, gate_weights, batch_size=batch_size)
        gate_val_eval = evaluate_model(gate_model, gate_val, device, 2, gate_weights, batch_size=batch_size)
        chooser_train_eval = evaluate_model(chooser_model, chooser_train, device, 3, chooser_weights, batch_size=batch_size)
        chooser_val_eval = evaluate_model(chooser_model, chooser_val, device, 3, chooser_weights, batch_size=batch_size)
        score = float(gate_val_eval['override_f1'] + 0.35 * chooser_val_eval['accuracy'] - 0.10 * gate_val_eval['predicted_positive_rate'])
        row = {
            'epoch': int(epoch),
            'gate_train_loss': float(np.mean(gate_losses)) if gate_losses else 0.0,
            'chooser_train_loss': float(np.mean(chooser_losses)) if chooser_losses else 0.0,
            'gate_val_f1': gate_val_eval['override_f1'],
            'gate_val_precision': gate_val_eval['override_precision'],
            'gate_val_recall': gate_val_eval['override_recall'],
            'gate_val_predicted_positive_rate': gate_val_eval['predicted_positive_rate'],
            'chooser_val_accuracy': chooser_val_eval['accuracy'],
            'score': score,
        }
        history.append(row)
        if best is None or score > best['score']:
            best = {
                'score': score,
                'gate_train_eval': gate_train_eval,
                'gate_val_eval': gate_val_eval,
                'chooser_train_eval': chooser_train_eval,
                'chooser_val_eval': chooser_val_eval,
            }
            best_gate_state = {k: v.detach().cpu() for k, v in gate_model.state_dict().items()}
            best_chooser_state = {k: v.detach().cpu() for k, v in chooser_model.state_dict().items()}
    gate_model.load_state_dict(best_gate_state)
    chooser_model.load_state_dict(best_chooser_state)
    return GateChooserArtifacts(
        gate_model=gate_model,
        chooser_model=chooser_model,
        feature_mean=feat_mean,
        feature_std=feat_std,
        gate_train_summary=best['gate_train_eval'],
        gate_val_summary=best['gate_val_eval'],
        chooser_train_summary=best['chooser_train_eval'],
        chooser_val_summary=best['chooser_val_eval'],
        history=history,
        gate_class_weights=gate_weights.astype(np.float32),
        chooser_class_weights=chooser_weights.astype(np.float32),
    )


def selector_choose_action(base_action, base_prob, gate_pred, chooser_pred):
    base_action = int(base_action)
    if int(gate_pred) == GATE_KEEP:
        return base_action, 'gate_keep'
    family_id = int(chooser_pred)
    candidates = list(INFERENCE_FAMILY_ACTIONS[family_id])
    cand_scores = np.asarray(base_prob[candidates], dtype=np.float32)
    if base_action in candidates:
        cand_scores[candidates.index(base_action)] += 1e-4
    chosen_action = int(candidates[int(np.argmax(cand_scores))])
    if chosen_action == base_action:
        return chosen_action, 'gate_on_base_in_family'
    return chosen_action, 'override_family'


def evaluate_rollout_bundle_local(
    rollout_results,
    rollout_dir,
    induced_output_dir,
    teacher_task_id,
    evaluator_job_id,
    subset_file_ids=None,
    subset_tag='all',
    oracle_suffix_tag='',
    force_rebuild=False,
):
    cache_root = os.path.join(os.getcwd(), 'results_l2', 'task703_eval_cache', sanitize_tag(subset_tag))
    feat_label_dir = os.path.join(cache_root, 'seld_feat_label')
    dcase_output_dir = os.path.join(cache_root, 'results_audio')
    ensure_dir(feat_label_dir)
    ensure_dir(dcase_output_dir)
    original_get_params = parameters.get_params
    import cls_feature_class

    base_params = dict(original_get_params(str(teacher_task_id)))
    original_feat_cls = cls_feature_class.FeatureClass(base_params, is_eval=False)
    original_wts = original_feat_cls.get_normalized_wts_file()
    local_params = dict(base_params)
    local_params['feat_label_dir'] = feat_label_dir
    local_feat_cls = cls_feature_class.FeatureClass(local_params, is_eval=False)
    local_wts = local_feat_cls.get_normalized_wts_file()
    if os.path.isfile(original_wts) and not os.path.isfile(local_wts):
        ensure_dir(os.path.dirname(local_wts))
        shutil.copy2(original_wts, local_wts)

    def patched_get_params(task_id, *args, **kwargs):
        param = dict(original_get_params(task_id, *args, **kwargs))
        param['feat_label_dir'] = feat_label_dir
        param['dcase_output_dir'] = dcase_output_dir
        return param

    parameters.get_params = patched_get_params
    try:
        return evaluate_rollout_bundle(
            rollout_results=rollout_results,
            rollout_dir=rollout_dir,
            induced_output_dir=induced_output_dir,
            teacher_task_id=teacher_task_id,
            evaluator_job_id=evaluator_job_id,
            subset_file_ids=subset_file_ids,
            subset_tag=subset_tag,
            oracle_suffix_tag=oracle_suffix_tag,
            force_rebuild=force_rebuild,
        )
    finally:
        parameters.get_params = original_get_params


def rollout_with_gate_chooser(target_payload, gate_model, chooser_model, feat_mean, feat_std, variant_cfg, split_name, teacher_task_id, evaluator_job_id, planner_best_seld, output_root):
    device = next(gate_model.parameters()).device
    refs = load_refs(split_name, teacher_task_id)
    meta = target_payload['meta']
    action_names = list(target_payload['action_space'])
    action_meta = action_meta_from_dataset(meta)
    file_ids = list(target_payload['files'].keys())
    results = []
    file_rows = []
    selector_rows = []
    override_rates = []
    action_hist = []
    horizon = int(variant_cfg['horizon'])
    eval_margin = float(variant_cfg['eval_positive_margin'])
    for file_id in file_ids:
        target_file = target_payload['files'][file_id]
        raw_file = target_payload['files_raw'][file_id]
        nb_segments = int(np.asarray(raw_file['score_table']).shape[0])
        prev_idx = int(target_file['initial_prev_idx'])
        prev_action_id = 0
        prev_yaw_rad = 0.0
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
        rows = []
        file_proxy = 0.0
        file_override = 0
        file_hist = np.zeros((ACTION_COUNT,), dtype=np.int64)
        file_override_good = []
        for seg_idx in range(nb_segments):
            score = np.asarray(raw_file['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(score)
            base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
            planner_adv = np.asarray(target_file['advantage_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            planner_action = int(target_file['greedy_action_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            best_family = int(target_file['best_family_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            gate_true = int(target_file['gate_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            chooser_true = int(target_file['chooser_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            state_feature = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            action_features = np.asarray(target_file['action_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            feat = make_state_features(state_feature, action_features, base_action, base_prob)
            feat = ((feat - feat_mean) / feat_std).astype(np.float32)
            with torch.no_grad():
                gate_prob = torch.softmax(gate_model(torch.from_numpy(feat).unsqueeze(0).to(device)), dim=-1).cpu().numpy()[0]
                chooser_prob = torch.softmax(chooser_model(torch.from_numpy(feat).unsqueeze(0).to(device)), dim=-1).cpu().numpy()[0]
            gate_pred = int(np.argmax(gate_prob))
            chooser_pred = int(np.argmax(chooser_prob))
            chosen_action, reason = selector_choose_action(base_action, base_prob, gate_pred, chooser_pred)
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(chosen_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])
            target_action = int(raw_file['task640_teacher_top1_action'][seg_idx, prev_idx])
            target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
                target_action,
                float(raw_file['task640_prev_yaw_rad'][prev_idx]),
                action_meta,
                meta['bin_step_deg'],
                meta['nb_bins'],
            )
            proxy_reward = float(target_file['ati_reward_table'][seg_idx, prev_idx, prev_action_id, chosen_action])
            chosen_adv = float(planner_adv[chosen_action])
            false_override = int(chosen_action != base_action and chosen_adv < eval_margin)
            override_good = int(chosen_action != base_action and chosen_adv >= eval_margin)
            file_override_good.append(override_good if chosen_action != base_action else None)
            file_proxy += proxy_reward
            file_override += int(chosen_action != base_action)
            file_hist[chosen_action] += 1
            entropy = float(-(base_prob * np.log2(base_prob + EPS)).sum())
            rows.append({
                'file_id': file_id,
                'segment_idx': int(raw_file['segment_idx'][seg_idx]),
                'start_label_frame': int(raw_file['start_label_frame'][seg_idx]),
                'start_time_s': float(raw_file['start_time_s'][seg_idx]),
                'duration_frames': int(raw_file['duration_frames'][seg_idx]),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(raw_file['task640_prev_yaw_bin'][prev_idx]),
                'base_action_id': int(base_action),
                'base_action': action_names[base_action],
                'chosen_action_id': int(chosen_action),
                'chosen_action': action_names[chosen_action],
                'gate_pred': int(gate_pred),
                'gate_true': int(gate_true),
                'chooser_pred_family': FAMILY_NAMES[chooser_pred],
                'chooser_true_family': FAMILY_NAMES[chooser_true] if chooser_true >= 0 else 'ignore',
                'planner_action': action_names[planner_action],
                'planner_best_family': FAMILY_NAMES[best_family],
                'chosen_action_advantage': chosen_adv,
                'false_override': false_override,
                'override_improves': override_good,
                'selection_reason': reason,
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(target_yaw_ref),
                'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
                'target_yaw_bin': int(target_yaw_bin_ref),
                'proxy_reward': float(proxy_reward),
                'top1_top2_margin': float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]),
                'top1_hold_margin': float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
                'hold_near_best': int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]),
                'pred_entropy': float(entropy),
            })
            selector_rows.append({
                'split': split_name,
                'file_id': file_id,
                'segment_idx': int(raw_file['segment_idx'][seg_idx]),
                'variant': '',
                'base_action': action_names[base_action],
                'planner_action': action_names[planner_action],
                'chosen_action': action_names[chosen_action],
                'gate_pred_override': int(gate_pred == GATE_OVERRIDE),
                'gate_true_override': int(gate_true == GATE_OVERRIDE),
                'chooser_pred_family': FAMILY_NAMES[chooser_pred],
                'chooser_true_family': FAMILY_NAMES[chooser_true] if chooser_true >= 0 else 'ignore',
                'planner_best_family': FAMILY_NAMES[best_family],
                'override': int(chosen_action != base_action),
                'false_override': false_override,
                'override_improves': override_good,
                'selection_reason': reason,
            })
            pred_action_ids.append(int(chosen_action))
            target_action_ids.append(int(target_action))
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(raw_file['teacher_yaw_rad'][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(raw_file['teacher_yaw_bin'][seg_idx]))
            pred_entropy.append(float(entropy))
            pred_scores.append(np.asarray(score, dtype=np.float32))
            teacher_utility_raw.append(np.asarray(raw_file['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32))
            teacher_margin.append(float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]))
            teacher_hold_margin.append(float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]))
            teacher_hold_near_best.append(int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]))
            teacher_hold_activation.append(0)
            teacher_top2_action_ids.append(int(raw_file['task640_teacher_top2_action'][seg_idx, prev_idx]))
            teacher_best_gain.append(float(raw_file['task640_best_gain'][seg_idx, prev_idx]))
            teacher_ambiguity.append(float(raw_file['ambiguity'][seg_idx]))
            teacher_prev_yaw_distance_bins.append(float(min(
                abs(int(raw_file['task640_prev_yaw_bin'][prev_idx]) - int(raw_file['teacher_yaw_bin'][seg_idx])),
                int(meta['nb_bins']) - abs(int(raw_file['task640_prev_yaw_bin'][prev_idx]) - int(raw_file['teacher_yaw_bin'][seg_idx])),
            )))
            prev_idx = int(target_file['next_prev_idx'][prev_idx, chosen_action])
            prev_action_id = int(target_file['next_prev_action'][chosen_action])
            prev_yaw_rad = float(yaw_rad)
        result = RolloutResult(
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
        results.append(result)
        override_rates.append(float(file_override) / float(max(nb_segments, 1)))
        action_hist.append(file_hist.astype(np.float32) / float(max(np.sum(file_hist), 1)))
        valid_good = [x for x in file_override_good if x is not None]
        file_rows.append({
            'split': split_name,
            'file_id': file_id,
            'proxy_return': float(file_proxy),
            'hold_ratio': float(np.mean(np.asarray(pred_action_ids) == 0)) if pred_action_ids else 0.0,
            'switch_rate': float(np.mean(np.asarray(pred_action_ids)[1:] != np.asarray(pred_action_ids)[:-1])) if len(pred_action_ids) > 1 else 0.0,
            'override_rate': float(file_override) / float(max(nb_segments, 1)),
            'dominant_action': action_names[int(np.argmax(file_hist))],
            'override_improvement_rate': float(np.mean(valid_good)) if valid_good else 0.0,
        })
    induced_output_dir = os.path.join(output_root, 'induced')
    rollout_dir = os.path.join(output_root, 'rollouts')
    induced = evaluate_rollout_bundle_local(
        results,
        rollout_dir,
        induced_output_dir,
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=target_payload['subset_tag'],
        oracle_suffix_tag=f'task703_{split_name}',
        force_rebuild=True,
    )
    imitation = summarize_rollouts(results, meta)
    comparison = build_gaps(induced, refs)
    full_hist = np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * ACTION_COUNT
    override_rows = [row for row in selector_rows if row['override']]
    gate_valid_rows = [row for row in selector_rows if row['gate_true_override'] in (0, 1)]
    chooser_valid_rows = [row for row in selector_rows if row['gate_pred_override'] == 1 and row['chooser_true_family'] != 'ignore']
    subset_rows = []
    subset_key_map = {}
    for row in selector_rows:
        key = (row['base_action'], row['chooser_pred_family'], row['selection_reason'])
        if key not in subset_key_map:
            subset_key_map[key] = []
        subset_key_map[key].append(row)
    for (base_action, chooser_family, reason), rows_group in subset_key_map.items():
        subset_rows.append({
            'split': split_name,
            'base_action': base_action,
            'chooser_pred_family': chooser_family,
            'selection_reason': reason,
            'count': int(len(rows_group)),
            'override_rate': float(np.mean([r['override'] for r in rows_group])),
            'override_improvement_rate': float(np.mean([r['override_improves'] for r in rows_group if r['override']])) if any(r['override'] for r in rows_group) else 0.0,
            'false_override_rate': float(np.mean([r['false_override'] for r in rows_group if r['override']])) if any(r['override'] for r in rows_group) else 0.0,
        })
    summary = {
        'split': split_name,
        'variant': '',
        'induced_seld': induced,
        'imitation_metrics': imitation,
        'full_action_histogram': full_hist,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'comparison_gaps': comparison,
        'gap_to_task700_best_planner': float(induced['SELD']) - float(planner_best_seld),
        'gap_to_task702_best': float(induced['SELD']) - float(refs.get('task702_best', np.nan)),
        'planner_recovery_ratio': 0.0 if comparison.get('task640v2') is None else (
            float(comparison['task640v2'] - induced['SELD']) / max(float(comparison['task640v2'] - planner_best_seld), EPS)
        ),
        'gate_override_rate': float(np.mean([row['gate_pred_override'] for row in selector_rows])) if selector_rows else 0.0,
        'gate_precision': float(np.mean([row['gate_true_override'] for row in gate_valid_rows if row['gate_pred_override'] == 1])) if any(row['gate_pred_override'] == 1 for row in gate_valid_rows) else 0.0,
        'gate_recall': float(np.mean([row['gate_pred_override'] for row in gate_valid_rows if row['gate_true_override'] == 1])) if any(row['gate_true_override'] == 1 for row in gate_valid_rows) else 0.0,
        'chooser_accuracy_on_override_subset': float(np.mean([row['chooser_pred_family'] == row['chooser_true_family'] for row in chooser_valid_rows])) if chooser_valid_rows else 0.0,
        'override_improvement_rate': float(np.mean([row['override_improves'] for row in override_rows])) if override_rows else 0.0,
        'selector_false_override_rate': float(np.mean([row['false_override'] for row in override_rows])) if override_rows else 0.0,
        'planner_family_match_rate': float(np.mean([row['chooser_pred_family'] == row['planner_best_family'] for row in selector_rows if row['gate_pred_override'] == 1])) if any(row['gate_pred_override'] == 1 for row in selector_rows) else 0.0,
        'selector_rows': selector_rows,
        'file_rows': file_rows,
        'subset_rows': subset_rows,
    }
    return summary


def aggregate_target_rows(target_payload, horizons):
    target_rows = []
    coverage_rows = []
    for horizon in horizons:
        for split_name in ['train', 'val', 'all']:
            file_ids = split_file_ids(target_payload, split_name)
            if not file_ids:
                continue
            gate_vals = []
            chooser_vals = []
            best_adv_vals = []
            family_margin_vals = []
            for file_id in file_ids:
                fp = target_payload['files'][file_id]
                gate = np.asarray(fp['gate_label_tables'][int(horizon)], dtype=np.int8).reshape(-1)
                chooser = np.asarray(fp['chooser_label_tables'][int(horizon)], dtype=np.int8).reshape(-1)
                best_adv = np.asarray(fp['best_advantage_tables'][int(horizon)], dtype=np.float32).reshape(-1)
                fam_margin = np.asarray(fp['family_margin_tables'][int(horizon)], dtype=np.float32).reshape(-1)
                gate_vals.append(gate)
                chooser_vals.append(chooser)
                best_adv_vals.append(best_adv)
                family_margin_vals.append(fam_margin)
            gate_vec = np.concatenate(gate_vals, axis=0)
            chooser_vec = np.concatenate(chooser_vals, axis=0)
            best_adv = np.concatenate(best_adv_vals, axis=0)
            fam_margin = np.concatenate(family_margin_vals, axis=0)
            target_rows.append({
                'subset': target_payload['subset_tag'],
                'split': split_name,
                'horizon': int(horizon),
                'row_type': 'gate',
                'label': 'keep',
                'count': int(np.sum(gate_vec == GATE_KEEP)),
                'ratio': float(np.mean(gate_vec == GATE_KEEP)),
            })
            target_rows.append({
                'subset': target_payload['subset_tag'],
                'split': split_name,
                'horizon': int(horizon),
                'row_type': 'gate',
                'label': 'override',
                'count': int(np.sum(gate_vec == GATE_OVERRIDE)),
                'ratio': float(np.mean(gate_vec == GATE_OVERRIDE)),
            })
            target_rows.append({
                'subset': target_payload['subset_tag'],
                'split': split_name,
                'horizon': int(horizon),
                'row_type': 'gate',
                'label': 'ignore',
                'count': int(np.sum(gate_vec == GATE_IGNORE)),
                'ratio': float(np.mean(gate_vec == GATE_IGNORE)),
            })
            chooser_valid = chooser_vec[chooser_vec != FAMILY_IGNORE]
            total_valid = max(int(chooser_valid.shape[0]), 1)
            for family_id, family_name in enumerate(FAMILY_NAMES):
                target_rows.append({
                    'subset': target_payload['subset_tag'],
                    'split': split_name,
                    'horizon': int(horizon),
                    'row_type': 'chooser',
                    'label': family_name,
                    'count': int(np.sum(chooser_valid == family_id)),
                    'ratio': float(np.sum(chooser_valid == family_id)) / float(total_valid),
                })
            coverage_rows.append({
                'subset': target_payload['subset_tag'],
                'split': split_name,
                'horizon': int(horizon),
                'num_states': int(gate_vec.shape[0]),
                'gate_override_ratio': float(np.mean(gate_vec == GATE_OVERRIDE)),
                'gate_keep_ratio': float(np.mean(gate_vec == GATE_KEEP)),
                'gate_ignore_ratio': float(np.mean(gate_vec == GATE_IGNORE)),
                'chooser_usable_ratio': float(np.mean(chooser_vec != FAMILY_IGNORE)),
                'best_advantage_mean': float(np.mean(best_adv)) if best_adv.size else 0.0,
                'best_advantage_median': float(np.median(best_adv)) if best_adv.size else 0.0,
                'family_margin_mean': float(np.mean(fam_margin)) if fam_margin.size else 0.0,
            })
    return target_rows, coverage_rows


def cmd_build_targets(args):
    source = torch.load(args.task700_target_path, map_location='cpu', weights_only=False)
    horizons = tuple(int(x.strip()) for x in str(args.horizons).split(',') if x.strip())
    ensure_dir(os.path.dirname(args.output_path))
    payload = {
        **source,
        'task': 'task703',
        'purpose': 'explicit gate + coarse family chooser on top of task700 A_H',
        'gate_pos_margin': float(args.gate_pos_margin),
        'keep_margin': float(args.keep_margin),
        'chooser_margin': float(args.chooser_margin),
        'horizons': horizons,
        'files': {},
    }
    for file_id, file_payload in source['files'].items():
        gate_tables = {}
        chooser_tables = {}
        best_adv_tables = {}
        best_family_tables = {}
        family_margin_tables = {}
        family_score_tables = {}
        best_action_tables = {}
        for horizon in horizons:
            built = build_gate_and_chooser_tables(
                file_payload['advantage_tables'][int(horizon)],
                gate_pos_margin=float(args.gate_pos_margin),
                keep_margin=float(args.keep_margin),
                chooser_margin=float(args.chooser_margin),
            )
            gate_tables[int(horizon)] = built['gate_label']
            chooser_tables[int(horizon)] = built['chooser_label']
            best_adv_tables[int(horizon)] = built['best_advantage']
            best_family_tables[int(horizon)] = built['best_family']
            family_margin_tables[int(horizon)] = built['family_margin']
            family_score_tables[int(horizon)] = built['family_scores']
            best_action_tables[int(horizon)] = built['best_action']
        payload['files'][file_id] = {
            **file_payload,
            'gate_label_tables': gate_tables,
            'chooser_label_tables': chooser_tables,
            'best_advantage_tables': best_adv_tables,
            'best_family_tables': best_family_tables,
            'family_margin_tables': family_margin_tables,
            'family_score_tables': family_score_tables,
            'best_action_tables': best_action_tables,
        }
    target_rows, coverage_rows = aggregate_target_rows(payload, horizons)
    summary = {
        'task': 'task703',
        'subset_tag': payload['subset_tag'],
        'gate_pos_margin': float(args.gate_pos_margin),
        'keep_margin': float(args.keep_margin),
        'chooser_margin': float(args.chooser_margin),
        'horizons': horizons,
        'target_rows': target_rows,
        'coverage_rows': coverage_rows,
    }
    torch.save(payload, args.output_path)
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task703 Targets\n\n')
        f.write('- target: `gate(base keep vs override) + chooser(left/center/right)`\n')
        f.write(f'- gate_pos_margin: `{float(args.gate_pos_margin):.4f}`\n')
        f.write(f'- keep_margin: `{float(args.keep_margin):.4f}`\n')
        f.write(f'- chooser_margin: `{float(args.chooser_margin):.4f}`\n')
    with open(args.target_stats_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(target_rows[0].keys()) if target_rows else ['subset'])
        writer.writeheader(); writer.writerows(target_rows)
    with open(args.coverage_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()) if coverage_rows else ['subset'])
        writer.writeheader(); writer.writerows(coverage_rows)
    print(json.dumps({'output_path': args.output_path, 'subset_tag': payload['subset_tag']}, indent=2))


def save_split_summary(path_root, summary):
    ensure_dir(path_root)
    with open(os.path.join(path_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(os.path.join(path_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {summary["variant"]} {summary["split"]}\n\n')
        f.write(f'- induced_seld: `{summary["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- gap_to_task640v2: `{summary["comparison_gaps"].get("gap_to_task640v2_SELD")}`\n')
        f.write(f'- gap_to_task702_best: `{summary.get("gap_to_task702_best")}`\n')
        f.write(f'- gate_precision: `{summary["gate_precision"]:.6f}`\n')
        f.write(f'- override_improvement_rate: `{summary["override_improvement_rate"]:.6f}`\n')
        f.write(f'- selector_false_override_rate: `{summary["selector_false_override_rate"]:.6f}`\n')


def cmd_train_eval(args):
    variant_cfg = dict(VARIANT_CONFIGS[args.variant])
    target_payload = torch.load(args.smoke_target_path, map_location='cpu', weights_only=False)
    device = pick_device(args.device)
    artifacts = train_models(
        target_payload=target_payload,
        variant_cfg=variant_cfg,
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        device=device,
    )
    ensure_dir(os.path.dirname(args.checkpoint_path))
    torch.save({
        'variant': args.variant,
        'variant_cfg': variant_cfg,
        'feature_mean': artifacts.feature_mean,
        'feature_std': artifacts.feature_std,
        'gate_model_state': artifacts.gate_model.state_dict(),
        'chooser_model_state': artifacts.chooser_model.state_dict(),
        'input_dim': int(artifacts.feature_mean.shape[-1]),
        'gate_train_summary': artifacts.gate_train_summary,
        'gate_val_summary': artifacts.gate_val_summary,
        'chooser_train_summary': artifacts.chooser_train_summary,
        'chooser_val_summary': artifacts.chooser_val_summary,
        'history': artifacts.history,
    }, args.checkpoint_path)
    smoke_planner_summary = json.load(open(args.smoke_planner_summary_json, 'r', encoding='utf-8'))
    smoke_summary = rollout_with_gate_chooser(
        target_payload=target_payload,
        gate_model=artifacts.gate_model.to(device),
        chooser_model=artifacts.chooser_model.to(device),
        feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
        feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
        variant_cfg=variant_cfg,
        split_name='smoke',
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        planner_best_seld=float(smoke_planner_summary['best_planner']['induced_seld']),
        output_root=os.path.join(args.eval_root, 'smoke_artifacts'),
    )
    smoke_summary['variant'] = args.variant
    smoke_summary['gate_train_eval'] = artifacts.gate_train_summary
    smoke_summary['gate_val_eval'] = artifacts.gate_val_summary
    smoke_summary['chooser_train_eval'] = artifacts.chooser_train_summary
    smoke_summary['chooser_val_eval'] = artifacts.chooser_val_summary
    save_split_summary(os.path.join(args.eval_root, 'smoke'), smoke_summary)
    result = {
        'task': 'task703',
        'variant': args.variant,
        'variant_cfg': variant_cfg,
        'checkpoint_path': args.checkpoint_path,
        'smoke_summary': smoke_summary,
        'gate_train_eval': artifacts.gate_train_summary,
        'gate_val_eval': artifacts.gate_val_summary,
        'chooser_train_eval': artifacts.chooser_train_summary,
        'chooser_val_eval': artifacts.chooser_val_summary,
        'history': artifacts.history,
    }
    if args.smallval_target_path and os.path.isfile(args.smallval_target_path) and args.smallval_planner_summary_json and os.path.isfile(args.smallval_planner_summary_json):
        smallval_payload = torch.load(args.smallval_target_path, map_location='cpu', weights_only=False)
        smallval_planner_summary = json.load(open(args.smallval_planner_summary_json, 'r', encoding='utf-8'))
        smallval_summary = rollout_with_gate_chooser(
            target_payload=smallval_payload,
            gate_model=artifacts.gate_model.to(device),
            chooser_model=artifacts.chooser_model.to(device),
            feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
            feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
            variant_cfg=variant_cfg,
            split_name='smallval',
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            planner_best_seld=float(smallval_planner_summary['best_planner']['induced_seld']),
            output_root=os.path.join(args.eval_root, 'smallval_artifacts'),
        )
        smallval_summary['variant'] = args.variant
        save_split_summary(os.path.join(args.eval_root, 'smallval'), smallval_summary)
        result['smallval_summary'] = smallval_summary
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(result), f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write(f'# {args.variant}\n\n')
        f.write(f'- smoke_seld: `{result["smoke_summary"]["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- smoke_gate_precision: `{result["smoke_summary"]["gate_precision"]:.6f}`\n')
        f.write(f'- smoke_override_improvement_rate: `{result["smoke_summary"]["override_improvement_rate"]:.6f}`\n')
        if 'smallval_summary' in result:
            f.write(f'- smallval_seld: `{result["smallval_summary"]["induced_seld"]["SELD"]:.6f}`\n')
    print(json.dumps({
        'variant': args.variant,
        'smoke_seld': float(result['smoke_summary']['induced_seld']['SELD']),
        'smoke_gap_to_task640v2': float(result['smoke_summary']['comparison_gaps'].get('gap_to_task640v2_SELD')),
        'smoke_gap_to_task702_best': float(result['smoke_summary']['gap_to_task702_best']),
        'smoke_gate_precision': float(result['smoke_summary']['gate_precision']),
        'smoke_override_improvement_rate': float(result['smoke_summary']['override_improvement_rate']),
        'smoke_selector_false_override_rate': float(result['smoke_summary']['selector_false_override_rate']),
        'smallval_seld': float(result['smallval_summary']['induced_seld']['SELD']) if 'smallval_summary' in result else None,
    }, indent=2))


def cmd_package(args):
    target_summaries = []
    for path in [args.smoke_target_summary_json, args.smallval_target_summary_json]:
        if path and os.path.isfile(path):
            target_summaries.append(json.load(open(path, 'r', encoding='utf-8')))
    target_rows = []
    coverage_rows = []
    for summary in target_summaries:
        target_rows.extend(summary.get('target_rows', []))
        coverage_rows.extend(summary.get('coverage_rows', []))
    comparison_rows = []
    selector_rows = []
    file_rows = []
    subset_rows = []
    for variant in args.variants.split(','):
        variant = variant.strip()
        if not variant:
            continue
        path = os.path.join(args.model_root, variant, 'summary.json')
        if not os.path.isfile(path):
            continue
        data = json.load(open(path, 'r', encoding='utf-8'))
        for split_key in ['smoke_summary', 'smallval_summary']:
            if split_key not in data:
                continue
            sm = data[split_key]
            split_name = 'smallval' if split_key == 'smallval_summary' else 'smoke'
            comparison_rows.append({
                'split': split_name,
                'variant': variant,
                'horizon': int(data['variant_cfg']['horizon']),
                'hidden_dim': int(data['variant_cfg']['hidden_dim']),
                'induced_seld': float(sm['induced_seld']['SELD']),
                'hold_ratio': float(sm['imitation_metrics']['hold_ratio']),
                'switch_rate': float(sm['imitation_metrics']['switch_rate']),
                'override_rate': float(sm['override_rate']),
                'gap_to_task640v2': sm['comparison_gaps'].get('gap_to_task640v2_SELD'),
                'gap_to_task702_best': float(sm['gap_to_task702_best']),
                'gap_to_lag_prev_teacher': sm['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
                'gap_to_task700_best_planner': float(sm['gap_to_task700_best_planner']),
                'planner_recovery_ratio': float(sm['planner_recovery_ratio']),
                'gate_precision': float(sm['gate_precision']),
                'gate_recall': float(sm['gate_recall']),
                'chooser_accuracy_on_override_subset': float(sm['chooser_accuracy_on_override_subset']),
                'override_improvement_rate': float(sm['override_improvement_rate']),
                'selector_false_override_rate': float(sm['selector_false_override_rate']),
                'planner_family_match_rate': float(sm['planner_family_match_rate']),
            })
            selector_rows.extend([{**row, 'variant': variant} for row in sm.get('selector_rows', [])])
            file_rows.extend([{**row, 'variant': variant} for row in sm.get('file_rows', [])])
            subset_rows.extend([{**row, 'variant': variant} for row in sm.get('subset_rows', [])])
    ensure_dir(args.output_root)
    for name, rows in [
        ('comparison.csv', comparison_rows),
        ('target_stats.csv', target_rows),
        ('coverage.csv', coverage_rows),
        ('selector_metrics.csv', selector_rows),
        ('file_level_leaderboard.csv', file_rows),
        ('subset_breakdown.csv', subset_rows),
    ]:
        with open(os.path.join(args.output_root, name), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
            writer.writeheader(); writer.writerows(rows)
    smoke_rows = [r for r in comparison_rows if r['split'] == 'smoke']
    smallval_rows = [r for r in comparison_rows if r['split'] == 'smallval']
    best_smoke = min(smoke_rows, key=lambda r: r['induced_seld']) if smoke_rows else None
    best_smallval = min(smallval_rows, key=lambda r: r['induced_seld']) if smallval_rows else None
    success = bool(best_smoke and best_smallval and float(best_smallval['gap_to_task640v2']) < 0.0)
    package = {
        'task': 'task703',
        'purpose': 'A_H simplification into explicit gate + coarse family chooser for conservative correction',
        'best_smoke_variant': best_smoke['variant'] if best_smoke else None,
        'best_smallval_variant': best_smallval['variant'] if best_smallval else None,
        'success': success,
        'verdict': 'success' if success else 'task703 did not beat task702/task640 robustly',
    }
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(package), f, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('# Task703 Package\n\n')
        f.write(f'- verdict: `{package["verdict"]}`\n')
        if best_smoke:
            f.write(f'- best_smoke_variant: `{best_smoke["variant"]}`\n')
            f.write(f'- best_smoke_seld: `{best_smoke["induced_seld"]:.6f}`\n')
        if best_smallval:
            f.write(f'- best_smallval_variant: `{best_smallval["variant"]}`\n')
            f.write(f'- best_smallval_seld: `{best_smallval["induced_seld"]:.6f}`\n')
    print(json.dumps(to_jsonable(package), indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task703 gate + chooser conservative correction')
    sub = parser.add_subparsers(dest='command', required=True)

    build_targets = sub.add_parser('build-targets')
    build_targets.add_argument('--task700-target-path', required=True)
    build_targets.add_argument('--output-path', required=True)
    build_targets.add_argument('--gate-pos-margin', type=float, default=0.02)
    build_targets.add_argument('--keep-margin', type=float, default=0.005)
    build_targets.add_argument('--chooser-margin', type=float, default=0.01)
    build_targets.add_argument('--horizons', default='1')
    build_targets.add_argument('--summary-json', required=True)
    build_targets.add_argument('--summary-md', required=True)
    build_targets.add_argument('--target-stats-csv', required=True)
    build_targets.add_argument('--coverage-csv', required=True)
    build_targets.set_defaults(func=cmd_build_targets)

    train_eval = sub.add_parser('train-eval')
    train_eval.add_argument('--teacher-task-id', default='612')
    train_eval.add_argument('--variant', required=True, choices=sorted(VARIANT_CONFIGS.keys()))
    train_eval.add_argument('--device', default='auto')
    train_eval.add_argument('--batch-size', type=int, default=512)
    train_eval.add_argument('--max-epochs', type=int, default=6)
    train_eval.add_argument('--lr', type=float, default=1e-3)
    train_eval.add_argument('--weight-decay', type=float, default=1e-4)
    train_eval.add_argument('--evaluator-job-id', default='oracle612')
    train_eval.add_argument('--smoke-target-path', required=True)
    train_eval.add_argument('--smallval-target-path', default='')
    train_eval.add_argument('--smoke-planner-summary-json', required=True)
    train_eval.add_argument('--smallval-planner-summary-json', default='')
    train_eval.add_argument('--checkpoint-path', required=True)
    train_eval.add_argument('--eval-root', required=True)
    train_eval.add_argument('--summary-json', required=True)
    train_eval.add_argument('--summary-md', required=True)
    train_eval.set_defaults(func=cmd_train_eval)

    package = sub.add_parser('package')
    package.add_argument('--output-root', required=True)
    package.add_argument('--model-root', required=True)
    package.add_argument('--variants', required=True)
    package.add_argument('--smoke-target-summary-json', required=True)
    package.add_argument('--smallval-target-summary-json', default='')
    package.set_defaults(func=cmd_package)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
