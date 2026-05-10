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
from task640_model import RolloutResult, action_meta_from_dataset, apply_absolute_action, summarize_rollouts
from task642_pipeline import standardize
from task650_pipeline import evaluate_rollout_bundle
from task700_pipeline import default_paths, softmax_np

EPS = 1e-8
CLASS_BAD = 0
CLASS_NEUTRAL = 1
CLASS_GOOD = 2
CLASS_NAMES = ['bad', 'neutral', 'good']
ACTION_COUNT = 8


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
class TrainArtifacts:
    model: nn.Module
    feature_mean: np.ndarray
    feature_std: np.ndarray
    train_summary: dict
    val_summary: dict
    history: list
    class_weights: np.ndarray


class ActionValueClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, x):
        return self.net(x)


class PairClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, target_payload, split_name, horizon):
        self.features = []
        self.labels = []
        self.state_count = 0
        self.base_actions = []
        self.planner_actions = []
        self.label_matrix = []
        self.adv_matrix = []
        self.file_ids = []
        self.action_ids = []
        file_ids = list(target_payload.get(f'{split_name}_file_ids', []))
        if not file_ids:
            if split_name in ('all', 'smallval', 'eval'):
                file_ids = list(target_payload['files'].keys())
            elif split_name == 'val' and not target_payload.get('val_file_ids'):
                file_ids = list(target_payload['files'].keys())
        self.file_id_list = file_ids
        for file_id in file_ids:
            file_payload = target_payload['files'][file_id]
            state = np.asarray(file_payload['state_features'], dtype=np.float32)
            action = np.asarray(file_payload['action_features'], dtype=np.float32)
            labels = np.asarray(file_payload['class_label_tables'][int(horizon)], dtype=np.int64)
            adv = np.asarray(file_payload['advantage_tables'][int(horizon)], dtype=np.float32)
            base_action = np.asarray(file_payload['base_action_table'], dtype=np.int64)
            planner_action = np.asarray(file_payload['greedy_action_tables'][int(horizon)], dtype=np.int64)
            n_states = int(np.prod(state.shape[:-1]))
            state_flat = state.reshape(n_states, state.shape[-1])
            action_flat = action.reshape(n_states, ACTION_COUNT, action.shape[-1])
            label_flat = labels.reshape(n_states, ACTION_COUNT)
            adv_flat = adv.reshape(n_states, ACTION_COUNT)
            base_flat = base_action.reshape(n_states)
            planner_flat = planner_action.reshape(n_states)
            base_onehot = np.eye(ACTION_COUNT, dtype=np.float32)[base_flat]
            feat = np.concatenate([
                np.repeat(state_flat[:, None, :], ACTION_COUNT, axis=1),
                action_flat,
                np.repeat(base_onehot[:, None, :], ACTION_COUNT, axis=1),
            ], axis=-1).reshape(n_states * ACTION_COUNT, -1)
            self.features.append(feat.astype(np.float32))
            self.labels.append(label_flat.reshape(-1).astype(np.int64))
            self.label_matrix.append(label_flat.astype(np.int64))
            self.adv_matrix.append(adv_flat.astype(np.float32))
            self.base_actions.append(base_flat.astype(np.int64))
            self.planner_actions.append(planner_flat.astype(np.int64))
            self.file_ids.extend([file_id] * n_states)
            self.action_ids.append(np.tile(np.arange(ACTION_COUNT, dtype=np.int64), n_states))
            self.state_count += n_states
        self.features = np.concatenate(self.features, axis=0) if self.features else np.zeros((0, 1), dtype=np.float32)
        self.labels = np.concatenate(self.labels, axis=0) if self.labels else np.zeros((0,), dtype=np.int64)
        self.label_matrix = np.concatenate(self.label_matrix, axis=0) if self.label_matrix else np.zeros((0, ACTION_COUNT), dtype=np.int64)
        self.adv_matrix = np.concatenate(self.adv_matrix, axis=0) if self.adv_matrix else np.zeros((0, ACTION_COUNT), dtype=np.float32)
        self.base_actions = np.concatenate(self.base_actions, axis=0) if self.base_actions else np.zeros((0,), dtype=np.int64)
        self.planner_actions = np.concatenate(self.planner_actions, axis=0) if self.planner_actions else np.zeros((0,), dtype=np.int64)
        self.action_ids = np.concatenate(self.action_ids, axis=0) if self.action_ids else np.zeros((0,), dtype=np.int64)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, idx):
        return {
            'feature': torch.from_numpy(self.features[idx]),
            'label': torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


def parse_horizons(text):
    return tuple(int(x.strip()) for x in str(text).split(',') if x.strip())


def discretize_advantages(adv_table, tau_pos, tau_neg):
    adv = np.asarray(adv_table, dtype=np.float32)
    labels = np.full(adv.shape, CLASS_NEUTRAL, dtype=np.int8)
    labels[adv >= float(tau_pos)] = CLASS_GOOD
    labels[adv <= -float(tau_neg)] = CLASS_BAD
    return labels


def split_file_ids(payload, split_name):
    if split_name == 'all':
        return list(payload['files'].keys())
    ids = list(payload.get(f'{split_name}_file_ids', []))
    if ids:
        return ids
    if split_name in ('val', 'eval', 'smallval'):
        return list(payload['files'].keys())
    return []


def aggregate_target_rows(target_payload, horizons):
    class_rows = []
    coverage_rows = []
    splits = ['train', 'val', 'all']
    action_names = list(target_payload['action_space'])
    for horizon in horizons:
        for split_name in splits:
            file_ids = split_file_ids(target_payload, split_name)
            if not file_ids:
                continue
            labels = []
            base_classes = []
            good_counts = []
            for file_id in file_ids:
                file_payload = target_payload['files'][file_id]
                label_table = np.asarray(file_payload['class_label_tables'][int(horizon)], dtype=np.int64)
                base_action = np.asarray(file_payload['base_action_table'], dtype=np.int64)
                labels.append(label_table.reshape(-1, ACTION_COUNT))
                label_flat = label_table.reshape(-1, ACTION_COUNT)
                base_flat = base_action.reshape(-1)
                base_classes.append(label_flat[np.arange(label_flat.shape[0]), base_flat])
                good_counts.append((label_flat == CLASS_GOOD).sum(axis=1))
            label_mat = np.concatenate(labels, axis=0)
            base_cls = np.concatenate(base_classes, axis=0)
            good_count_vec = np.concatenate(good_counts, axis=0)
            for action_id, action_name in enumerate(action_names):
                action_labels = label_mat[:, action_id]
                total = max(int(action_labels.shape[0]), 1)
                for cls_idx, cls_name in enumerate(CLASS_NAMES):
                    count = int(np.sum(action_labels == cls_idx))
                    class_rows.append({
                        'subset': target_payload['subset_tag'],
                        'split': split_name,
                        'horizon': int(horizon),
                        'row_type': 'pair',
                        'action': action_name,
                        'class': cls_name,
                        'count': count,
                        'ratio': float(count) / float(total),
                    })
            base_total = max(int(base_cls.shape[0]), 1)
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                count = int(np.sum(base_cls == cls_idx))
                class_rows.append({
                    'subset': target_payload['subset_tag'],
                    'split': split_name,
                    'horizon': int(horizon),
                    'row_type': 'base_action',
                    'action': 'base_action',
                    'class': cls_name,
                    'count': count,
                    'ratio': float(count) / float(base_total),
                })
            coverage_rows.append({
                'subset': target_payload['subset_tag'],
                'split': split_name,
                'horizon': int(horizon),
                'num_states': int(label_mat.shape[0]),
                'mean_good_actions_per_state': float(np.mean(good_count_vec)) if good_count_vec.size else 0.0,
                'zero_good_rate': float(np.mean(good_count_vec == 0)) if good_count_vec.size else 0.0,
                'one_or_more_good_rate': float(np.mean(good_count_vec >= 1)) if good_count_vec.size else 0.0,
                'two_or_more_good_rate': float(np.mean(good_count_vec >= 2)) if good_count_vec.size else 0.0,
                'base_good_rate': float(np.mean(base_cls == CLASS_GOOD)) if base_cls.size else 0.0,
                'base_bad_rate': float(np.mean(base_cls == CLASS_BAD)) if base_cls.size else 0.0,
            })
    return class_rows, coverage_rows


def load_refs(split_name, teacher_task_id):
    defaults = default_paths('smallval' if split_name == 'smallval' else 'smoke', teacher_task_id)
    subset = 'smallval8' if split_name == 'smallval' else 'smoke'
    return compare_refs(
        subset,
        task634_ref=defaults['task634_ref'],
        task635_ref=defaults['task635_ref'],
        task636_ref=defaults['task636_ref'],
        task639v3_ref=defaults['task639v3_ref'],
        task640v3_ref=defaults['task640v3_ref'],
        task640v2_ref=defaults['task640v2_ref'],
    )


def compute_basic_clf_metrics(label_mat, pred_mat, good_prob_mat, planner_actions, base_actions):
    label_flat = label_mat.reshape(-1)
    pred_flat = pred_mat.reshape(-1)
    good_true = (label_flat == CLASS_GOOD)
    good_pred = (pred_flat == CLASS_GOOD)
    tp = int(np.sum(good_true & good_pred))
    fp = int(np.sum((~good_true) & good_pred))
    fn = int(np.sum(good_true & (~good_pred)))
    precision = float(tp) / float(max(tp + fp, 1))
    recall = float(tp) / float(max(tp + fn, 1))
    good_f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    planner_contained = []
    top_good_hit = []
    good_counts = []
    base_true = label_mat[np.arange(label_mat.shape[0]), base_actions]
    base_pred = pred_mat[np.arange(pred_mat.shape[0]), base_actions]
    for idx in range(label_mat.shape[0]):
        good_actions = np.where(pred_mat[idx] == CLASS_GOOD)[0]
        good_counts.append(int(good_actions.size))
        planner_contained.append(int(int(planner_actions[idx]) in set(good_actions.tolist())))
        if good_actions.size == 0:
            top_good_hit.append(0)
        else:
            best_idx = int(good_actions[np.argmax(good_prob_mat[idx, good_actions])])
            top_good_hit.append(int(best_idx == int(planner_actions[idx])))
    return {
        'accuracy': float(np.mean(pred_flat == label_flat)) if label_flat.size else 0.0,
        'good_precision': precision,
        'good_recall': recall,
        'good_f1': good_f1,
        'planner_best_in_good_set_rate': float(np.mean(planner_contained)) if planner_contained else 0.0,
        'top_good_hit_rate': float(np.mean(top_good_hit)) if top_good_hit else 0.0,
        'mean_good_actions_per_state': float(np.mean(good_counts)) if good_counts else 0.0,
        'nonempty_good_set_rate': float(np.mean(np.asarray(good_counts) > 0)) if good_counts else 0.0,
        'base_true_good_pred_good_rate': float(np.mean((base_true == CLASS_GOOD) & (base_pred == CLASS_GOOD))) if base_true.size else 0.0,
        'base_true_bad_pred_good_rate': float(np.mean((base_true == CLASS_BAD) & (base_pred == CLASS_GOOD))) if base_true.size else 0.0,
        'base_true_good_pred_bad_rate': float(np.mean((base_true == CLASS_GOOD) & (base_pred == CLASS_BAD))) if base_true.size else 0.0,
    }


def evaluate_classifier_model(model, dataset, device, class_weights, batch_size=512):
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(int(batch_size), max(len(dataset), 1)), shuffle=False)
    model.eval()
    all_logits = []
    losses = []
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    with torch.no_grad():
        for batch in loader:
            feat = batch['feature'].to(device)
            label = batch['label'].to(device)
            logits = model(feat)
            loss = F.cross_entropy(logits, label, weight=weight_tensor)
            losses.append(float(loss.item()))
            all_logits.append(logits.cpu().numpy())
    logits = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 3), dtype=np.float32)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), EPS, None)
    pred = np.argmax(probs, axis=1).astype(np.int64)
    label_mat = dataset.label_matrix
    pred_mat = pred.reshape(-1, ACTION_COUNT) if pred.size else np.zeros((0, ACTION_COUNT), dtype=np.int64)
    good_prob_mat = probs[:, CLASS_GOOD].reshape(-1, ACTION_COUNT) if probs.size else np.zeros((0, ACTION_COUNT), dtype=np.float32)
    metrics = compute_basic_clf_metrics(label_mat, pred_mat, good_prob_mat, dataset.planner_actions, dataset.base_actions)
    per_action_rows = []
    for action_id in range(ACTION_COUNT):
        mask = dataset.action_ids == action_id
        if not np.any(mask):
            continue
        per_action_rows.append({
            'action_id': int(action_id),
            'action': dataset.action_id_to_name[action_id] if hasattr(dataset, 'action_id_to_name') else str(action_id),
            'accuracy': float(np.mean(pred[mask] == dataset.labels[mask])),
            'good_precision': float(np.mean((pred[mask] == CLASS_GOOD) & (dataset.labels[mask] == CLASS_GOOD))) / max(float(np.mean(pred[mask] == CLASS_GOOD)), EPS),
            'good_recall': float(np.mean((pred[mask] == CLASS_GOOD) & (dataset.labels[mask] == CLASS_GOOD))) / max(float(np.mean(dataset.labels[mask] == CLASS_GOOD)), EPS),
        })
    return {
        'loss': float(np.mean(losses)) if losses else 0.0,
        **metrics,
        'per_action_rows': per_action_rows,
    }


def train_classifier(target_payload, horizon, hidden_dim, batch_size, max_epochs, lr, weight_decay, device):
    train_ds = PairClassificationDataset(target_payload, 'train', horizon)
    val_ds = PairClassificationDataset(target_payload, 'val', horizon)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError('empty train/val dataset for task702')
    train_ds.action_id_to_name = list(target_payload['action_space'])
    val_ds.action_id_to_name = list(target_payload['action_space'])
    train_std, val_std, feat_mean, feat_std = standardize(train_ds.features, val_ds.features)
    train_ds.features = train_std
    val_ds.features = val_std
    train_counts = np.bincount(train_ds.labels, minlength=3).astype(np.float32)
    class_weights = (train_counts.sum() / np.clip(train_counts, 1.0, None))
    class_weights = class_weights / max(float(np.mean(class_weights)), EPS)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=min(int(batch_size), len(train_ds)), shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=min(int(batch_size), len(val_ds)), shuffle=False)
    model = ActionValueClassifier(train_ds.features.shape[1], int(hidden_dim)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    best = None
    best_state = None
    history = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        losses = []
        for batch in train_loader:
            feat = batch['feature'].to(device)
            label = batch['label'].to(device)
            opt.zero_grad()
            logits = model(feat)
            loss = F.cross_entropy(logits, label, weight=weight_tensor)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_eval = evaluate_classifier_model(model, train_ds, device, class_weights, batch_size=batch_size)
        val_eval = evaluate_classifier_model(model, val_ds, device, class_weights, batch_size=batch_size)
        score = float(val_eval['good_f1'] + 0.25 * val_eval['planner_best_in_good_set_rate'] - 0.05 * val_eval['mean_good_actions_per_state'])
        row = {'epoch': int(epoch), 'train_loss': float(np.mean(losses)) if losses else 0.0, 'val_score': score, 'train_good_f1': train_eval['good_f1'], 'val_good_f1': val_eval['good_f1'], 'val_planner_best_in_good_set_rate': val_eval['planner_best_in_good_set_rate']}
        history.append(row)
        if best is None or score > best['score']:
            best = {'score': score, 'train_eval': train_eval, 'val_eval': val_eval}
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return TrainArtifacts(
        model=model,
        feature_mean=feat_mean,
        feature_std=feat_std,
        train_summary=best['train_eval'],
        val_summary=best['val_eval'],
        history=history,
        class_weights=class_weights.astype(np.float32),
    )


def make_pair_features(state_feature, action_features, base_action, feat_mean, feat_std):
    state_feature = np.asarray(state_feature, dtype=np.float32)
    action_features = np.asarray(action_features, dtype=np.float32)
    base_onehot = np.eye(ACTION_COUNT, dtype=np.float32)[int(base_action)]
    feat = np.concatenate([
        np.repeat(state_feature[None, :], ACTION_COUNT, axis=0),
        action_features,
        np.repeat(base_onehot[None, :], ACTION_COUNT, axis=0),
    ], axis=1).astype(np.float32)
    return ((feat - feat_mean) / feat_std).astype(np.float32)


def selector_choose_action(selector_name, base_action, base_prob, planner_adv, pred_class, good_prob):
    base_action = int(base_action)
    if int(pred_class[base_action]) == CLASS_GOOD:
        return base_action, 'base_good'
    good_actions = np.where(pred_class == CLASS_GOOD)[0]
    if good_actions.size == 0:
        return base_action, 'no_good'
    if selector_name == 'selectorA':
        score = planner_adv[good_actions] + 1e-4 * base_prob[good_actions]
    elif selector_name == 'selectorB':
        score = np.maximum(planner_adv[good_actions], 0.0) + 0.5 * base_prob[good_actions]
    else:
        raise ValueError(f'unknown selector: {selector_name}')
    best_local = int(good_actions[np.argmax(score)])
    return best_local, 'override_good'


def rollout_with_selector(target_payload, model, feat_mean, feat_std, horizon, selector_name, split_name, teacher_task_id, evaluator_job_id, planner_best_seld, output_root):
    device = next(model.parameters()).device
    refs = load_refs(split_name, teacher_task_id)
    meta = target_payload['meta']
    action_names = list(target_payload['action_space'])
    action_meta = action_meta_from_dataset(meta)
    file_ids = list(target_payload['files'].keys())
    results = []
    override_rates = []
    action_hist = []
    file_rows = []
    selector_rows = []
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
        confusion_good = []
        file_proxy = 0.0
        file_override = 0
        file_hist = np.zeros((ACTION_COUNT,), dtype=np.int64)
        for seg_idx in range(nb_segments):
            score = np.asarray(raw_file['score_table'][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(score)
            base_action = int(target_file['base_action_table'][seg_idx, prev_idx, prev_action_id])
            planner_adv = np.asarray(target_file['advantage_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            planner_action = int(target_file['greedy_action_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id])
            true_class = np.asarray(target_file['class_label_tables'][int(horizon)][seg_idx, prev_idx, prev_action_id], dtype=np.int64)
            state_feature = np.asarray(target_file['state_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            action_features = np.asarray(target_file['action_features'][seg_idx, prev_idx, prev_action_id], dtype=np.float32)
            pair_feat = make_pair_features(state_feature, action_features, base_action, feat_mean, feat_std)
            with torch.no_grad():
                logits = model(torch.from_numpy(pair_feat).to(device)).cpu().numpy()
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = prob / np.clip(prob.sum(axis=1, keepdims=True), EPS, None)
            pred_class = np.argmax(prob, axis=1).astype(np.int64)
            good_prob = prob[:, CLASS_GOOD]
            chosen_action, reason = selector_choose_action(selector_name, base_action, base_prob, planner_adv, pred_class, good_prob)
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
                'target_action_id': int(target_action),
                'target_action': action_names[target_action],
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(target_yaw_ref),
                'target_yaw_deg': float(np.rad2deg(target_yaw_ref)),
                'target_yaw_bin': int(target_yaw_bin_ref),
                'proxy_reward': float(proxy_reward),
                'selector_variant': selector_name,
                'horizon': int(horizon),
                'top1_top2_margin': float(raw_file['task640_teacher_top1_margin'][seg_idx, prev_idx]),
                'top1_hold_margin': float(raw_file['task640_teacher_top1_hold_margin'][seg_idx, prev_idx]),
                'hold_near_best': int(raw_file['task640_hold_near_best'][seg_idx, prev_idx]),
                'conditional_hold_activation': 0,
                'pred_entropy': float(entropy),
            })
            selector_rows.append({
                'split': split_name,
                'file_id': file_id,
                'segment_idx': int(raw_file['segment_idx'][seg_idx]),
                'selector': selector_name,
                'horizon': int(horizon),
                'base_action': action_names[base_action],
                'planner_action': action_names[planner_action],
                'chosen_action': action_names[chosen_action],
                'planner_best_in_good_set': int(pred_class[planner_action] == CLASS_GOOD),
                'good_set_size': int(np.sum(pred_class == CLASS_GOOD)),
                'false_override': int(chosen_action != base_action and true_class[chosen_action] != CLASS_GOOD),
                'override': int(chosen_action != base_action),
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
        file_sel = [r for r in selector_rows if r['file_id'] == file_id]
        file_rows.append({
            'split': split_name,
            'selector': selector_name,
            'horizon': int(horizon),
            'file_id': file_id,
            'proxy_return': float(file_proxy),
            'hold_ratio': float(np.mean(np.asarray(pred_action_ids) == 0)) if pred_action_ids else 0.0,
            'switch_rate': float(np.mean(np.asarray(pred_action_ids)[1:] != np.asarray(pred_action_ids)[:-1])) if len(pred_action_ids) > 1 else 0.0,
            'override_rate': float(file_override) / float(max(nb_segments, 1)),
            'dominant_action': action_names[int(np.argmax(file_hist))],
            'planner_good_coverage': float(np.mean([row['planner_best_in_good_set'] for row in file_sel])) if file_sel else 0.0,
            'selector_false_override_rate': float(np.mean([row['false_override'] for row in file_sel if row['override']])) if any(row['override'] for row in file_sel) else 0.0,
        })
    induced_output_dir = os.path.join(output_root, 'induced')
    rollout_dir = os.path.join(output_root, 'rollouts')
    induced = evaluate_rollout_bundle(
        results,
        rollout_dir,
        induced_output_dir,
        teacher_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        subset_file_ids=file_ids,
        subset_tag=target_payload['subset_tag'],
        oracle_suffix_tag=f'task702_{selector_name}_{split_name}',
        force_rebuild=True,
    )
    imitation = summarize_rollouts(results, meta)
    comparison = build_gaps(induced, refs)
    full_hist = np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * ACTION_COUNT
    planner_cover = float(np.mean([row['planner_best_in_good_set'] for row in selector_rows])) if selector_rows else 0.0
    false_override = float(np.mean([row['false_override'] for row in selector_rows if row['override']])) if any(row['override'] for row in selector_rows) else 0.0
    summary = {
        'split': split_name,
        'selector': selector_name,
        'horizon': int(horizon),
        'induced_seld': induced,
        'imitation_metrics': imitation,
        'full_action_histogram': full_hist,
        'override_rate': float(np.mean(override_rates)) if override_rates else 0.0,
        'comparison_gaps': comparison,
        'gap_to_task700_best_planner': float(induced['SELD']) - float(planner_best_seld),
        'planner_recovery_ratio': 0.0 if comparison.get('task640v2') is None else (
            float(comparison['task640v2'] - induced['SELD']) / max(float(comparison['task640v2'] - planner_best_seld), EPS)
        ),
        'planner_good_coverage': planner_cover,
        'selector_false_override_rate': false_override,
        'selector_rows': selector_rows,
        'file_rows': file_rows,
    }
    return summary


def cmd_build_targets(args):
    source = torch.load(args.task700_target_path, map_location='cpu', weights_only=False)
    horizons = parse_horizons(args.horizons)
    ensure_dir(os.path.dirname(args.output_path))
    payload = {
        **source,
        'task': 'task702',
        'purpose': '3-class action-value discretization on top of task700 full-action advantages',
        'tau_pos': float(args.tau_pos),
        'tau_neg': float(args.tau_neg),
        'horizons': horizons,
        'target_discretization': 'good if A_H>=tau_pos, neutral if -tau_neg<A_H<tau_pos, bad if A_H<=-tau_neg',
        'files': {},
    }
    for file_id, file_payload in source['files'].items():
        class_tables = {}
        for horizon in horizons:
            class_tables[int(horizon)] = discretize_advantages(file_payload['advantage_tables'][int(horizon)], float(args.tau_pos), float(args.tau_neg))
        payload['files'][file_id] = {**file_payload, 'class_label_tables': class_tables}
    class_rows, coverage_rows = aggregate_target_rows(payload, horizons)
    summary = {
        'task': 'task702',
        'subset_tag': payload['subset_tag'],
        'tau_pos': float(args.tau_pos),
        'tau_neg': float(args.tau_neg),
        'horizons': horizons,
        'target_discretization': payload['target_discretization'],
        'class_distribution_rows': class_rows,
        'good_set_coverage_rows': coverage_rows,
    }
    torch.save(payload, args.output_path)
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write('# Task702 Targets\n\n')
        f.write(f'- subset_tag: `{payload["subset_tag"]}`\n')
        f.write(f'- tau_pos: `{float(args.tau_pos):.4f}`\n')
        f.write(f'- tau_neg: `{float(args.tau_neg):.4f}`\n')
        f.write(f'- horizons: `{", ".join(str(h) for h in horizons)}`\n')
        f.write(f'- rule: `{payload["target_discretization"]}`\n')
    with open(args.class_distribution_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()) if class_rows else ['subset'])
        writer.writeheader()
        writer.writerows(class_rows)
    with open(args.coverage_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()) if coverage_rows else ['subset'])
        writer.writeheader()
        writer.writerows(coverage_rows)
    print(json.dumps(to_jsonable({'output_path': args.output_path, 'subset_tag': payload['subset_tag'], 'tau_pos': float(args.tau_pos), 'tau_neg': float(args.tau_neg)}), indent=2))


def selector_from_variant(variant_name):
    return 'selectorB' if variant_name.endswith('selectorB') else 'selectorA'


def horizon_from_variant(variant_name):
    return 3 if variant_name.startswith('cls_h3_') else 1


def hidden_dim_from_variant(variant_name):
    return 256 if '_h256_' in variant_name else 128


def cmd_train_eval(args):
    target_payload = torch.load(args.smoke_target_path, map_location='cpu', weights_only=False)
    device = pick_device(args.device)
    horizon = horizon_from_variant(args.variant)
    hidden_dim = hidden_dim_from_variant(args.variant)
    selector_name = selector_from_variant(args.variant)
    artifacts = train_classifier(
        target_payload=target_payload,
        horizon=horizon,
        hidden_dim=hidden_dim,
        batch_size=int(args.batch_size),
        max_epochs=int(args.max_epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        device=device,
    )
    ensure_dir(os.path.dirname(args.checkpoint_path))
    torch.save({
        'model_state': artifacts.model.state_dict(),
        'feature_mean': artifacts.feature_mean,
        'feature_std': artifacts.feature_std,
        'input_dim': int(artifacts.feature_mean.shape[-1]),
        'hidden_dim': int(hidden_dim),
        'horizon': int(horizon),
        'selector_name': selector_name,
        'variant': args.variant,
        'class_weights': artifacts.class_weights,
        'train_summary': artifacts.train_summary,
        'val_summary': artifacts.val_summary,
        'history': artifacts.history,
    }, args.checkpoint_path)
    smoke_all = PairClassificationDataset(target_payload, 'all', horizon)
    smoke_all.action_id_to_name = list(target_payload['action_space'])
    smoke_all.features = ((smoke_all.features - artifacts.feature_mean) / artifacts.feature_std).astype(np.float32)
    smoke_eval = evaluate_classifier_model(artifacts.model.to(device), smoke_all, device, artifacts.class_weights, batch_size=args.batch_size)
    smoke_planner_summary = json.load(open(args.smoke_planner_summary_json, 'r', encoding='utf-8'))
    smoke_selector = rollout_with_selector(
        target_payload=target_payload,
        model=artifacts.model.to(device),
        feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
        feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
        horizon=horizon,
        selector_name=selector_name,
        split_name='smoke',
        teacher_task_id=args.teacher_task_id,
        evaluator_job_id=args.evaluator_job_id,
        planner_best_seld=float(smoke_planner_summary['best_planner']['induced_seld']),
        output_root=os.path.join(args.eval_root, 'smoke_artifacts'),
    )
    smoke_selector['classifier_eval'] = smoke_eval
    smoke_selector['train_eval'] = artifacts.train_summary
    smoke_selector['val_eval'] = artifacts.val_summary
    smoke_selector['variant'] = args.variant
    smoke_selector['hidden_dim'] = int(hidden_dim)
    save_split_summary(os.path.join(args.eval_root, 'smoke'), smoke_selector)
    result = {
        'variant': args.variant,
        'selector': selector_name,
        'horizon': int(horizon),
        'hidden_dim': int(hidden_dim),
        'checkpoint_path': args.checkpoint_path,
        'smoke_summary': smoke_selector,
        'train_eval': artifacts.train_summary,
        'val_eval': artifacts.val_summary,
    }
    if args.smallval_target_path and os.path.isfile(args.smallval_target_path) and args.smallval_planner_summary_json and os.path.isfile(args.smallval_planner_summary_json):
        smallval_payload = torch.load(args.smallval_target_path, map_location='cpu', weights_only=False)
        smallval_all = PairClassificationDataset(smallval_payload, 'all', horizon)
        smallval_all.action_id_to_name = list(smallval_payload['action_space'])
        smallval_all.features = ((smallval_all.features - artifacts.feature_mean) / artifacts.feature_std).astype(np.float32)
        smallval_eval = evaluate_classifier_model(artifacts.model.to(device), smallval_all, device, artifacts.class_weights, batch_size=args.batch_size)
        smallval_planner_summary = json.load(open(args.smallval_planner_summary_json, 'r', encoding='utf-8'))
        smallval_selector = rollout_with_selector(
            target_payload=smallval_payload,
            model=artifacts.model.to(device),
            feat_mean=np.asarray(artifacts.feature_mean, dtype=np.float32),
            feat_std=np.asarray(artifacts.feature_std, dtype=np.float32),
            horizon=horizon,
            selector_name=selector_name,
            split_name='smallval',
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            planner_best_seld=float(smallval_planner_summary['best_planner']['induced_seld']),
            output_root=os.path.join(args.eval_root, 'smallval_artifacts'),
        )
        smallval_selector['classifier_eval'] = smallval_eval
        smallval_selector['variant'] = args.variant
        smallval_selector['hidden_dim'] = int(hidden_dim)
        save_split_summary(os.path.join(args.eval_root, 'smallval'), smallval_selector)
        result['smallval_summary'] = smallval_selector
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(result), f, indent=2)
    with open(args.summary_md, 'w', encoding='utf-8') as f:
        f.write(f'# {args.variant}\n\n')
        f.write(f'- smoke_seld: `{result["smoke_summary"]["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- smoke_good_precision: `{result["smoke_summary"]["classifier_eval"]["good_precision"]:.6f}`\n')
        f.write(f'- smoke_planner_good_coverage: `{result["smoke_summary"]["planner_good_coverage"]:.6f}`\n')
        if 'smallval_summary' in result:
            f.write(f'- smallval_seld: `{result["smallval_summary"]["induced_seld"]["SELD"]:.6f}`\n')
    print(json.dumps({
        'variant': args.variant,
        'selector': selector_name,
        'horizon': int(horizon),
        'hidden_dim': int(hidden_dim),
        'smoke_seld': float(result['smoke_summary']['induced_seld']['SELD']),
        'smoke_gap_to_task640v2': float(result['smoke_summary']['comparison_gaps'].get('gap_to_task640v2_SELD')),
        'smoke_planner_good_coverage': float(result['smoke_summary']['planner_good_coverage']),
        'smoke_selector_false_override_rate': float(result['smoke_summary']['selector_false_override_rate']),
        'smoke_good_precision': float(result['smoke_summary']['classifier_eval']['good_precision']),
        'smoke_good_recall': float(result['smoke_summary']['classifier_eval']['good_recall']),
        'smallval_seld': float(result['smallval_summary']['induced_seld']['SELD']) if 'smallval_summary' in result else None,
    }, indent=2))


def save_split_summary(path_root, summary):
    ensure_dir(path_root)
    with open(os.path.join(path_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(summary), f, indent=2)
    with open(os.path.join(path_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {summary["variant"]} {summary["split"]}\n\n')
        f.write(f'- induced_seld: `{summary["induced_seld"]["SELD"]:.6f}`\n')
        f.write(f'- gap_to_task640v2: `{summary["comparison_gaps"].get("gap_to_task640v2_SELD")}`\n')
        f.write(f'- gap_to_lag_prev_teacher: `{summary["comparison_gaps"].get("gap_to_lag_prev_teacher_SELD")}`\n')
        f.write(f'- planner_good_coverage: `{summary["planner_good_coverage"]:.6f}`\n')
        f.write(f'- selector_false_override_rate: `{summary["selector_false_override_rate"]:.6f}`\n')


def cmd_package(args):
    target_summaries = []
    for path in [args.smoke_target_summary_json, args.smallval_target_summary_json]:
        if path and os.path.isfile(path):
            target_summaries.append(json.load(open(path, 'r', encoding='utf-8')))
    class_rows = []
    coverage_rows = []
    for summary in target_summaries:
        class_rows.extend(summary.get('class_distribution_rows', []))
        coverage_rows.extend(summary.get('good_set_coverage_rows', []))
    comparison_rows = []
    selector_rows = []
    file_rows = []
    variant_summaries = []
    for variant in args.variants.split(','):
        variant = variant.strip()
        if not variant:
            continue
        path = os.path.join(args.classifier_root, variant, 'summary.json')
        if not os.path.isfile(path):
            continue
        data = json.load(open(path, 'r', encoding='utf-8'))
        variant_summaries.append(data)
        for split_key in ['smoke_summary', 'smallval_summary']:
            if split_key not in data:
                continue
            split_name = 'smallval' if split_key == 'smallval_summary' else 'smoke'
            sm = data[split_key]
            comparison_rows.append({
                'split': split_name,
                'variant': variant,
                'selector': data['selector'],
                'horizon': int(data['horizon']),
                'hidden_dim': int(data['hidden_dim']),
                'induced_seld': float(sm['induced_seld']['SELD']),
                'hold_ratio': float(sm['imitation_metrics']['hold_ratio']),
                'switch_rate': float(sm['imitation_metrics']['switch_rate']),
                'final_absolute_yaw_mae': float(sm['imitation_metrics']['final_absolute_yaw_sequence_mae']),
                'override_rate': float(sm['override_rate']),
                'gap_to_task640v2': sm['comparison_gaps'].get('gap_to_task640v2_SELD'),
                'gap_to_lag_prev_teacher': sm['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
                'gap_to_task700_best_planner': float(sm['gap_to_task700_best_planner']),
                'planner_recovery_ratio': float(sm['planner_recovery_ratio']),
                'planner_good_coverage': float(sm['planner_good_coverage']),
                'selector_false_override_rate': float(sm['selector_false_override_rate']),
                'good_precision': float(sm['classifier_eval']['good_precision']),
                'good_recall': float(sm['classifier_eval']['good_recall']),
                'planner_best_in_good_set_rate': float(sm['classifier_eval']['planner_best_in_good_set_rate']),
                'top_good_hit_rate': float(sm['classifier_eval']['top_good_hit_rate']),
                'mean_good_actions_per_state': float(sm['classifier_eval']['mean_good_actions_per_state']),
            })
            selector_rows.append({
                'split': split_name,
                'variant': variant,
                'selector': data['selector'],
                'horizon': int(data['horizon']),
                'planner_good_coverage': float(sm['planner_good_coverage']),
                'selector_false_override_rate': float(sm['selector_false_override_rate']),
                'planner_best_in_good_set_rate': float(sm['classifier_eval']['planner_best_in_good_set_rate']),
                'top_good_hit_rate': float(sm['classifier_eval']['top_good_hit_rate']),
                'mean_good_actions_per_state': float(sm['classifier_eval']['mean_good_actions_per_state']),
                'nonempty_good_set_rate': float(sm['classifier_eval']['nonempty_good_set_rate']),
            })
            file_rows.extend(sm.get('file_rows', []))
    ensure_dir(args.output_root)
    for name, rows in [('comparison.csv', comparison_rows), ('class_distribution.csv', class_rows), ('good_set_coverage.csv', coverage_rows), ('selector_metrics.csv', selector_rows), ('file_level_leaderboard.csv', file_rows)]:
        with open(os.path.join(args.output_root, name), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
            writer.writeheader()
            writer.writerows(rows)
    smoke_rows = [r for r in comparison_rows if r['split'] == 'smoke']
    smallval_rows = [r for r in comparison_rows if r['split'] == 'smallval']
    best_smoke = min(smoke_rows, key=lambda r: r['induced_seld']) if smoke_rows else None
    best_smallval = min(smallval_rows, key=lambda r: r['induced_seld']) if smallval_rows else None
    success = bool(best_smoke and best_smallval and float(best_smoke['gap_to_task640v2']) < 0.0 and float(best_smallval['gap_to_task640v2']) <= 0.0)
    verdict = 'success' if success else 'action-value classification line should be stopped'
    package = {
        'task': 'task702',
        'purpose': 'good/neutral/bad action-value classification plus conservative selector on top of task700 headroom',
        'target_discretization_definition': 'good if A_H>=tau_pos, neutral if -tau_neg<A_H<tau_pos, bad if A_H<=-tau_neg',
        'H1_vs_H3': 'H=1 main variants and H=3 reference variant included in sweep',
        'smoke_rows': smoke_rows,
        'smallval_rows': smallval_rows,
        'best_smoke_variant': best_smoke['variant'] if best_smoke else None,
        'best_smallval_variant': best_smallval['variant'] if best_smallval else None,
        'verdict': verdict,
        'success': success,
        'recommended_next_step': 'stop actor/correction/RL line and keep task640v2_both mainline' if not success else 'classification selector may justify one more conservative integration round',
    }
    with open(os.path.join(args.output_root, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(to_jsonable(package), f, indent=2)
    with open(os.path.join(args.output_root, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('# Task702 Package\n\n')
        f.write(f'- verdict: `{verdict}`\n')
        if best_smoke:
            f.write(f'- best_smoke_variant: `{best_smoke["variant"]}`\n')
            f.write(f'- best_smoke_seld: `{best_smoke["induced_seld"]:.6f}`\n')
        if best_smallval:
            f.write(f'- best_smallval_variant: `{best_smallval["variant"]}`\n')
            f.write(f'- best_smallval_seld: `{best_smallval["induced_seld"]:.6f}`\n')
        f.write(f'- recommended_next_step: `{package["recommended_next_step"]}`\n')
    print(json.dumps(to_jsonable(package), indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task702 action-value classification + conservative selector')
    sub = parser.add_subparsers(dest='command', required=True)

    build_targets = sub.add_parser('build-targets')
    build_targets.add_argument('--task700-target-path', required=True)
    build_targets.add_argument('--output-path', required=True)
    build_targets.add_argument('--tau-pos', type=float, default=0.01)
    build_targets.add_argument('--tau-neg', type=float, default=0.01)
    build_targets.add_argument('--horizons', default='1,3')
    build_targets.add_argument('--summary-json', required=True)
    build_targets.add_argument('--summary-md', required=True)
    build_targets.add_argument('--class-distribution-csv', required=True)
    build_targets.add_argument('--coverage-csv', required=True)
    build_targets.set_defaults(func=cmd_build_targets)

    train_eval = sub.add_parser('train-eval')
    train_eval.add_argument('--teacher-task-id', default='612')
    train_eval.add_argument('--variant', required=True, choices=['cls_h1_h128_selectorA', 'cls_h1_h256_selectorA', 'cls_h1_h128_selectorB', 'cls_h3_h128_selectorA'])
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
    package.add_argument('--classifier-root', required=True)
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
