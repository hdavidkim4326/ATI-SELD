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
from torch.utils.data import DataLoader, Dataset

from eval_task63_policy import evaluate_induced_seld_from_rollout_dir
from eval_task640 import (
    build_gaps,
    compare_refs,
    load_subset_manifest,
    parse_float_sweep,
    pick_device,
    switch_cost_suffix,
)
from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    Task640Model,
    action_meta_from_dataset,
    angle_from_sincos_pair,
    apply_absolute_action,
    build_context_vector,
    export_rollouts,
    previous_yaw_index,
    save_markdown_summary,
    soft_target_from_utility,
    split_file_ids,
    summarize_rollouts,
    weighted_hist_support,
    wrap_angle_rad,
    yaw_bin_center_rad,
)


EPS = 1e-8


def default_paths(run_mode, teacher_task_id):
    run_mode = str(run_mode or 'smoke')
    teacher_task_id = str(teacher_task_id)
    if run_mode == 'smallval':
        return {
            'dataset_path': '/tmp/task640_smalltrain2_smallval8.pt',
            'base_checkpoint': f'policy_models/task640v2_both_both_smallval_t{teacher_task_id}/best.pt',
            'subset_manifest': 'policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json',
            'eval_subset_manifest': 'policy_datasets/subsets/task63_smallval8_subset.json',
            'task634_ref': 'policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json',
            'task635_ref': 'policy_eval/task635_smoke635_smallval8/summary_with_induced.json',
            'task636_ref': 'policy_eval/task636_smallval636v2/summary.json',
            'task639v3_ref': '',
            'task640v3_ref': 'policy_eval/task640v3_task640v3_smallval_t612/summary.json',
            'task640v2_ref': 'policy_eval/task640v2_both_both_smallval_t612_reval/summary.json',
        }
    return {
        'dataset_path': '/tmp/task640_smoke.pt',
        'base_checkpoint': f'policy_models/task640v2_both_both_smoke_t{teacher_task_id}/best.pt',
        'subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'eval_subset_manifest': 'policy_datasets/subsets/task63_smoke_subset.json',
        'task634_ref': 'policy_eval/task634_smoke634_smoke/summary.json',
        'task635_ref': 'policy_eval/task635_smoke635/summary.json',
        'task636_ref': 'policy_eval/task636_smoke636/summary.json',
        'task639v3_ref': 'policy_eval/task639v3_task639v3_t612/summary.json',
        'task640v3_ref': 'policy_eval/task640v3_task640v3_smoke_t612/summary.json',
        'task640v2_ref': 'policy_eval/task640v2_both_both_smoke_t612_reval/summary.json',
    }


def subset_lists(dataset_payload, subset_manifest_path):
    payload = load_subset_manifest(subset_manifest_path) if subset_manifest_path else None
    if payload is None:
        train_ids = split_file_ids(dataset_payload, split_name='train')
        val_ids = split_file_ids(dataset_payload, split_name='val')
        return {
            'tag': 'default',
            'train_file_ids': train_ids,
            'val_file_ids': val_ids,
            'all_file_ids': train_ids + val_ids,
        }
    with open(subset_manifest_path, 'r', encoding='utf-8') as fid:
        raw = json.load(fid)
    return {
        'tag': raw.get('tag', payload['tag']),
        'train_file_ids': list(raw.get('train_file_ids', [])),
        'val_file_ids': list(raw.get('val_file_ids', payload['all_file_ids'])),
        'all_file_ids': list(payload['all_file_ids']),
    }


def stable_entropy(scores):
    scores = np.asarray(scores, dtype=np.float32)
    scores = scores - float(np.max(scores))
    prob = np.exp(scores)
    prob = prob / max(float(np.sum(prob)), EPS)
    return float(-(prob * np.log2(prob + EPS)).sum())


def base_feature_vector(context, scores, base_action):
    scores = np.asarray(scores, dtype=np.float32)
    base_action = int(base_action)
    onehot = np.zeros((scores.shape[0],), dtype=np.float32)
    onehot[base_action] = 1.0
    sorted_scores = np.sort(scores)
    top1_margin = float(sorted_scores[-1] - sorted_scores[-2]) if sorted_scores.size >= 2 else 0.0
    hold_score = float(scores[0])
    best_nonhold = float(np.max(scores[1:])) if scores.shape[0] > 1 else hold_score
    feat = np.concatenate([
        np.asarray(context, dtype=np.float32),
        scores.astype(np.float32),
        onehot,
        np.asarray([
            hold_score,
            best_nonhold,
            float(scores[base_action]),
            hold_score - float(scores[base_action]),
            hold_score - best_nonhold,
            float(np.max(scores)) - hold_score,
            top1_margin,
            stable_entropy(scores),
            float(base_action == 0),
        ], dtype=np.float32),
    ], axis=0)
    return feat.astype(np.float32)


def alignment_summary(file_entry, seg_idx, prev_idx, meta):
    dir_hist = np.asarray(file_entry['dir_hist'][seg_idx], dtype=np.float32)
    prev_yaw_rad = float(file_entry['task640_prev_yaw_rad'][prev_idx])
    prev_yaw_bin = int(file_entry['task640_prev_yaw_bin'][prev_idx])
    dom_angle = angle_from_sincos_pair(file_entry['dominant_doa'][seg_idx])
    peak_bin = int(np.argmax(dir_hist))
    peak_angle = yaw_bin_center_rad(peak_bin, meta)
    return {
        'dominant_prev_yaw_abs': abs(wrap_angle_rad(dom_angle - prev_yaw_rad)) / np.pi,
        'hist_peak_prev_yaw_abs': abs(wrap_angle_rad(peak_angle - prev_yaw_rad)) / np.pi,
        'prev_yaw_support': weighted_hist_support(dir_hist, prev_yaw_bin),
    }


def task642_step_records(
    model,
    dataset_payload,
    file_ids,
    device,
    switch_cost=0.001,
    override_model=None,
    override_threshold=0.5,
):
    meta = dataset_payload['meta']
    action_meta = action_meta_from_dataset(meta)
    prev_meta = {
        'yaw_rad': np.asarray(meta['task640_prev_yaw_rad'], dtype=np.float32),
    }
    rollout_results = []
    audit_records = []
    override_flags = []
    override_correct = []
    override_probs = []

    for file_id in file_ids:
        file_entry = dataset_payload['files'][file_id]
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
            context_np = build_context_vector(file_entry, seg_idx, prev_idx, meta, state_variant='task640_base', state_config=None)
            context = torch.from_numpy(context_np).unsqueeze(0).to(device)
            with torch.no_grad():
                score = model(patch, context)[0].detach().cpu().numpy().astype(np.float32)

            penalized = np.array(score, copy=True)
            for action_id in range(len(action_meta['names'])):
                if action_id != prev_action_id:
                    penalized[action_id] -= float(switch_cost)
            base_action = int(np.argmax(penalized))

            feature_vec = base_feature_vector(context_np, score, base_action)
            override_prob = 0.0
            override = False
            if override_model is not None and base_action != 0:
                with torch.no_grad():
                    x = torch.from_numpy(feature_vec).unsqueeze(0).to(device)
                    override_logit = override_model(x)[0, 0]
                    override_prob = float(torch.sigmoid(override_logit).item())
                override = bool(override_prob >= float(override_threshold))

            final_action = 0 if override else base_action
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(final_action, prev_yaw_rad, action_meta, meta['bin_step_deg'], meta['nb_bins'])

            utility_raw = np.asarray(file_entry['task640_action_utilities_raw'][seg_idx, prev_idx], dtype=np.float32)
            delta_hold_gain = float(utility_raw[0] - utility_raw[base_action])
            hold_benefit_flag = int(delta_hold_gain > 0.0)
            target_action = int(file_entry['task640_teacher_top1_action'][seg_idx, prev_idx])
            top1_margin = float(file_entry['task640_teacher_top1_margin'][seg_idx, prev_idx])
            top1_hold_margin = float(file_entry['task640_teacher_top1_hold_margin'][seg_idx, prev_idx])
            hold_near_best = int(file_entry['task640_hold_near_best'][seg_idx, prev_idx])
            teacher_top2 = int(file_entry['task640_teacher_top2_action'][seg_idx, prev_idx])
            best_gain = float(file_entry['task640_best_gain'][seg_idx, prev_idx])
            ambiguity = float(file_entry['ambiguity'][seg_idx])
            prev_yaw_distance_bins = float(np.minimum(
                abs(int(file_entry['task640_prev_yaw_bin'][prev_idx]) - int(file_entry['teacher_yaw_bin'][seg_idx])),
                int(meta['nb_bins']) - abs(int(file_entry['task640_prev_yaw_bin'][prev_idx]) - int(file_entry['teacher_yaw_bin'][seg_idx])),
            ))
            align = alignment_summary(file_entry, seg_idx, prev_idx, meta)
            entropy = stable_entropy(score)
            base_action_score = float(score[base_action])
            best_nonhold_score = float(np.max(score[1:])) if score.shape[0] > 1 else float(score[0])

            record = {
                'file_id': file_id,
                'split': file_entry['split'],
                'segment_idx': int(file_entry['segment_idx'][seg_idx]),
                'local_seg_idx': int(seg_idx),
                'prev_idx': int(prev_idx),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
                'base_action_id': int(base_action),
                'base_action': action_meta['names'][base_action],
                'final_action_id': int(final_action),
                'final_action': action_meta['names'][final_action],
                'override_prob': float(override_prob),
                'override_applied': int(override),
                'hold_score': float(score[0]),
                'base_action_score': base_action_score,
                'best_nonhold_score': best_nonhold_score,
                'hold_vs_base_score': float(score[0] - base_action_score),
                'hold_vs_best_nonhold_score': float(score[0] - best_nonhold_score),
                'pred_entropy': entropy,
                'teacher_top1_action_id': int(target_action),
                'teacher_top2_action_id': int(teacher_top2),
                'top1_top2_margin': top1_margin,
                'top1_hold_margin': top1_hold_margin,
                'hold_near_best': hold_near_best,
                'ambiguity': ambiguity,
                'best_gain': best_gain,
                'previous_yaw_teacher_distance_bins': prev_yaw_distance_bins,
                'dominant_prev_yaw_abs': align['dominant_prev_yaw_abs'],
                'hist_peak_prev_yaw_abs': align['hist_peak_prev_yaw_abs'],
                'prev_yaw_support': align['prev_yaw_support'],
                'delta_hold_gain': delta_hold_gain,
                'hold_benefit_flag': hold_benefit_flag,
                'feature_vector': feature_vec.tolist(),
                'score_vector': score.tolist(),
            }
            audit_records.append(record)
            override_flags.append(int(override))
            if override:
                override_correct.append(int(hold_benefit_flag == 1))
                override_probs.append(float(override_prob))

            row = {
                'file_id': file_id,
                'segment_idx': int(file_entry['segment_idx'][seg_idx]),
                'start_label_frame': int(file_entry['start_label_frame'][seg_idx]),
                'start_time_s': float(file_entry['start_time_s'][seg_idx]),
                'duration_frames': int(file_entry['duration_frames'][seg_idx]),
                'prev_yaw_deg': float(np.rad2deg(prev_yaw_rad)),
                'prev_yaw_bin': int(file_entry['task640_prev_yaw_bin'][prev_idx]),
                'chosen_action_id': int(final_action),
                'chosen_action': action_meta['names'][final_action],
                'base_action_id': int(base_action),
                'base_action': action_meta['names'][base_action],
                'override_applied': int(override),
                'override_prob': float(override_prob),
                'target_action_id': int(target_action),
                'target_action': action_meta['names'][target_action],
                'yaw_rad': float(yaw_rad),
                'yaw_deg': float(yaw_deg),
                'yaw_bin': int(yaw_bin),
                'target_yaw_rad': float(file_entry['teacher_yaw_rad'][seg_idx]),
                'target_yaw_deg': float(np.rad2deg(float(file_entry['teacher_yaw_rad'][seg_idx]))),
                'target_yaw_bin': int(file_entry['teacher_yaw_bin'][seg_idx]),
                'top1_top2_margin': top1_margin,
                'top1_hold_margin': top1_hold_margin,
                'hold_near_best': hold_near_best,
                'delta_hold_gain': delta_hold_gain,
                'hold_benefit_flag': hold_benefit_flag,
                'pred_entropy': entropy,
            }
            for action_name, action_score in zip(action_meta['names'], score.tolist()):
                row[f'score_{action_name}'] = float(action_score)
            rows.append(row)

            pred_action_ids.append(final_action)
            target_action_ids.append(target_action)
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(file_entry['teacher_yaw_rad'][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(file_entry['teacher_yaw_bin'][seg_idx]))
            pred_entropy.append(entropy)
            pred_scores.append(np.asarray(score, dtype=np.float32))
            teacher_utility_raw.append(utility_raw.astype(np.float32))
            teacher_margin.append(top1_margin)
            teacher_hold_margin.append(top1_hold_margin)
            teacher_hold_near_best.append(hold_near_best)
            teacher_hold_activation.append(hold_benefit_flag)
            teacher_top2_action_ids.append(teacher_top2)
            teacher_best_gain.append(best_gain)
            teacher_ambiguity.append(ambiguity)
            teacher_prev_yaw_distance_bins.append(prev_yaw_distance_bins)

            prev_action_id = int(final_action)
            prev_yaw_rad = float(yaw_rad)

        rollout_results.append(RolloutResult(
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
        ))

    override_stats = {
        'override_rate': float(np.mean(override_flags)) if override_flags else 0.0,
        'override_precision': float(np.mean(override_correct)) if override_correct else 0.0,
        'override_prob_mean_when_applied': float(np.mean(override_probs)) if override_probs else 0.0,
        'num_overrides': int(sum(override_flags)),
        'num_steps': int(len(override_flags)),
    }
    return rollout_results, audit_records, override_stats


def quantiles(values):
    arr = np.asarray(list(values), dtype=np.float32)
    if arr.size == 0:
        return None
    return {
        'mean': float(np.mean(arr)),
        'p25': float(np.percentile(arr, 25)),
        'p50': float(np.percentile(arr, 50)),
        'p75': float(np.percentile(arr, 75)),
    }


def audit_summary(records, subset_tag):
    overall = list(records)
    beneficial = [row for row in overall if int(row['hold_benefit_flag']) == 1]
    non_beneficial = [row for row in overall if int(row['hold_benefit_flag']) == 0]
    feature_names = [
        'top1_top2_margin',
        'top1_hold_margin',
        'ambiguity',
        'previous_yaw_teacher_distance_bins',
        'dominant_prev_yaw_abs',
        'hist_peak_prev_yaw_abs',
        'prev_yaw_support',
        'delta_hold_gain',
    ]
    stats = {}
    for name in feature_names:
        stats[name] = {
            'all': quantiles(row[name] for row in overall),
            'hold_benefit': quantiles(row[name] for row in beneficial),
            'not_hold_benefit': quantiles(row[name] for row in non_beneficial),
        }
    action_hist = {}
    for row in beneficial:
        action_hist[row['base_action']] = action_hist.get(row['base_action'], 0) + 1
    common_actions = sorted(action_hist.items(), key=lambda item: (-item[1], item[0]))
    return {
        'subset_tag': subset_tag,
        'num_records': len(overall),
        'hold_benefit_ratio': float(len(beneficial) / max(len(overall), 1)),
        'hold_benefit_count': len(beneficial),
        'non_hold_benefit_count': len(non_beneficial),
        'feature_distributions': stats,
        'beneficial_base_action_histogram': common_actions,
        'interpretation': (
            'Empirical hold-benefit label is computed as delta_hold_gain = utility(hold) - utility(base_action) '
            'under the current task640v2_both rollout state. Positive values mean hold would have been better than the chosen base action.'
        ),
    }


def save_audit(output_dir, audit_records, subset_tag):
    ensure_dir(output_dir)
    csv_path = os.path.join(output_dir, 'segment_audit.csv')
    export_rows = []
    for row in audit_records:
        export = dict(row)
        export.pop('feature_vector', None)
        export.pop('score_vector', None)
        export_rows.append(export)
    with open(csv_path, 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=list(export_rows[0].keys()) if export_rows else ['empty'])
        writer.writeheader()
        for row in export_rows:
            writer.writerow(row)
    torch.save({'records': audit_records, 'subset_tag': subset_tag}, os.path.join(output_dir, 'audit_records.pt'))
    summary = audit_summary(audit_records, subset_tag)
    with open(os.path.join(output_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    md_lines = [
        '# task642 Hold Audit',
        '',
        f"- subset_tag: `{subset_tag}`",
        f"- hold_benefit_ratio: `{summary['hold_benefit_ratio']:.6f}`",
        f"- hold_benefit_count: `{summary['hold_benefit_count']}`",
        f"- num_records: `{summary['num_records']}`",
        '',
        '## Common Characteristics of Hold-Benefit Subset',
    ]
    for key, value in summary['feature_distributions'].items():
        md_lines.append(f"- `{key}`:")
        md_lines.append(f"  hold_benefit mean=`{value['hold_benefit']['mean'] if value['hold_benefit'] else None}` all mean=`{value['all']['mean'] if value['all'] else None}`")
    md_lines.append('')
    md_lines.append('## Beneficial Base Action Histogram')
    for name, count in summary['beneficial_base_action_histogram'][:8]:
        md_lines.append(f"- `{name}`: `{count}`")
    md_lines.append('')
    md_lines.append(summary['interpretation'])
    with open(os.path.join(output_dir, 'summary.md'), 'w', encoding='utf-8') as fid:
        fid.write('\n'.join(md_lines))
    return summary


class ArrayDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32)).unsqueeze(-1)

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


class Task642Gate(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x)


def standardize(train_x, other_x):
    mean = np.mean(train_x, axis=0, keepdims=True)
    std = np.std(train_x, axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_x - mean) / std, (other_x - mean) / std, mean.astype(np.float32), std.astype(np.float32)


def classification_metrics(logits, labels):
    probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
    labels = labels.detach().cpu().numpy().reshape(-1)
    pred = (probs >= 0.5).astype(np.int64)
    acc = float(np.mean(pred == labels)) if labels.size else 0.0
    pos_rate = float(np.mean(pred)) if pred.size else 0.0
    precision = float(np.sum((pred == 1) & (labels == 1)) / max(np.sum(pred == 1), 1))
    recall = float(np.sum((pred == 1) & (labels == 1)) / max(np.sum(labels == 1), 1))
    return {
        'accuracy': acc,
        'positive_rate': pos_rate,
        'precision': precision,
        'recall': recall,
    }


def train_gate_model(train_records, val_records, device, hidden_dim=64, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=128, max_epochs=20):
    train_x = np.asarray([row['feature_vector'] for row in train_records], dtype=np.float32)
    train_y = np.asarray([row['hold_benefit_flag'] for row in train_records], dtype=np.float32)
    val_x = np.asarray([row['feature_vector'] for row in val_records], dtype=np.float32)
    val_y = np.asarray([row['hold_benefit_flag'] for row in val_records], dtype=np.float32)
    train_x_std, val_x_std, mean, std = standardize(train_x, val_x)

    train_loader = DataLoader(ArrayDataset(train_x_std, train_y), batch_size=min(batch_size, len(train_x_std)), shuffle=True)
    val_loader = DataLoader(ArrayDataset(val_x_std, val_y), batch_size=min(batch_size, len(val_x_std)), shuffle=False)
    model = Task642Gate(input_dim=int(train_x_std.shape[1]), hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pos = float(np.sum(train_y == 1.0))
    neg = float(np.sum(train_y == 0.0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best = None
    best_state = None
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                logits = model(batch_x)
                loss = loss_fn(logits, batch_y)
                val_losses.append(float(loss.item()))
                all_logits.append(logits.cpu())
                all_labels.append(batch_y.cpu())
        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = classification_metrics(all_logits, all_labels)
        score = float(np.mean(val_losses))
        if best is None or score < best['val_loss']:
            best = {
                'epoch': int(epoch),
                'train_loss': float(np.mean(train_losses)) if train_losses else 0.0,
                'val_loss': score,
                'val_metrics': metrics,
                'train_positive_ratio': float(np.mean(train_y)) if train_y.size else 0.0,
                'val_positive_ratio': float(np.mean(val_y)) if val_y.size else 0.0,
            }
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, mean, std, best


class WrappedGate(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.register_buffer('std', torch.from_numpy(np.asarray(std, dtype=np.float32)))

    def forward(self, x):
        x = (x - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)
        return self.model(x)


def run_eval(
    base_checkpoint_path,
    gate_checkpoint_path,
    dataset_path,
    subset_manifest_path,
    eval_dir,
    rollout_root,
    induced_output_dir,
    teacher_task_id='612',
    evaluator_task_id='612',
    evaluator_job_id='',
    device_arg='auto',
    switch_cost_sweep='0.0,0.001,0.005',
    override_threshold_sweep='0.5,0.6,0.7',
    force_rebuild=False,
    task634_ref_summary='',
    task635_ref_summary='',
    task636_ref_summary='',
    task639v3_ref_summary='',
    task640v3_ref_summary='',
    task640v2_ref_summary='',
):
    device = pick_device(device_arg)
    dataset_payload = torch.load(dataset_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(base_checkpoint_path, map_location='cpu')
    gate_payload = torch.load(gate_checkpoint_path, map_location='cpu')
    subset_info = subset_lists(dataset_payload, subset_manifest_path)
    subset_file_ids = list(subset_info['val_file_ids'] or subset_info['all_file_ids'])
    subset_tag = 'smallval8' if 'smallval' in subset_info['tag'] or 'smallval' in os.path.basename(str(subset_manifest_path)) else 'smoke'

    base_model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    base_model.load_state_dict(checkpoint['model_state'])
    base_model.eval()

    gate_core = Task642Gate(
        input_dim=int(gate_payload['input_dim']),
        hidden_dim=int(gate_payload['hidden_dim']),
        dropout=float(gate_payload['dropout']),
    ).to(device)
    gate_core.load_state_dict(gate_payload['model_state'])
    gate_model = WrappedGate(gate_core, gate_payload['feature_mean'], gate_payload['feature_std']).to(device)
    gate_model.eval()

    refs = compare_refs(
        subset_tag,
        task634_ref_summary,
        task635_ref_summary,
        task636_ref_summary,
        task639v3_ref_summary,
        task640v3_ref_summary,
        task640v2_ref_summary,
    )

    switch_values = parse_float_sweep(0.001, switch_cost_sweep)
    threshold_values = parse_float_sweep(0.5, override_threshold_sweep)
    switch_results = {}
    best_summary = None
    best_key = None
    best_seld = None

    for sc in switch_values:
        for threshold in threshold_values:
            key = f"{switch_cost_suffix(sc)}_th{str(threshold).replace('.', 'p')}"
            rollout_dir = os.path.join(rollout_root, key)
            if os.path.isdir(rollout_dir):
                for name in os.listdir(rollout_dir):
                    if name.endswith('.csv'):
                        os.remove(os.path.join(rollout_dir, name))
            rollout_results, audit_records, override_stats = task642_step_records(
                base_model,
                dataset_payload,
                subset_file_ids,
                device=device,
                switch_cost=sc,
                override_model=gate_model,
                override_threshold=threshold,
            )
            export_rollouts(rollout_dir, rollout_results)
            imitation_metrics = summarize_rollouts(
                rollout_results,
                dataset_payload['meta'],
                objective_name='task642',
                objective_config={'override_threshold': float(threshold)},
                utility_temperature=float(checkpoint.get('utility_temperature', 0.25)),
            )
            imitation_metrics['hold_override_rate'] = override_stats['override_rate']
            imitation_metrics['hold_override_precision'] = override_stats['override_precision']
            imitation_metrics['hold_override_prob_mean_when_applied'] = override_stats['override_prob_mean_when_applied']
            induced = evaluate_induced_seld_from_rollout_dir(
                rollout_dir=rollout_dir,
                evaluator_task_id=evaluator_task_id,
                evaluator_job_id=evaluator_job_id,
                device=device,
                subset_file_ids=subset_file_ids,
                subset_tag=subset_tag,
                oracle_suffix_tag=f'task642_{os.path.basename(eval_dir)}_{key}',
                force_rebuild=force_rebuild,
                induced_output_dir=os.path.join(induced_output_dir, key) if induced_output_dir else '',
            )
            gaps = build_gaps(induced, refs)
            item = {
                'switch_cost': float(sc),
                'override_threshold': float(threshold),
                'rollout_dir': rollout_dir,
                'imitation_metrics': imitation_metrics,
                'induced_seld': induced,
                'comparison_gaps': gaps,
            }
            switch_results[key] = item
            if best_seld is None or float(induced['SELD']) < best_seld:
                best_seld = float(induced['SELD'])
                best_key = key
                best_summary = item

    summary = {
        'variant': 'task642',
        'experiment_purpose': 'Empirical hold-benefit audit on current task640v2_both rollout, then local hold override gating without changing the base action policy.',
        'current_hypothesis': 'task640v2_both may be under-hold because it misses only a sparse subset where hold is empirically better than the chosen base action; local override may help without global hold bias.',
        'checkpoint': gate_checkpoint_path,
        'base_checkpoint': base_checkpoint_path,
        'gating_checkpoint': gate_checkpoint_path,
        'dataset_path': dataset_path,
        'subset_manifest': subset_manifest_path,
        'subset_tag': subset_tag,
        'action_set': list(dataset_payload['meta']['task640_action_names']),
        'teacher_task_id': str(teacher_task_id),
        'state_description': checkpoint.get('state_description', 'task640 base state reused'),
        'loss_description': 'task640v2_both base action policy + binary hold-benefit gating override',
        'gating_model_description': gate_payload.get('model_description', 'MLP on task640 base context + base policy score features'),
        'gating_input_description': gate_payload.get('input_description', []),
        'switch_cost_results': switch_results,
        'best_setting_by_induced_seld': best_key,
        'best_switch_cost': best_summary['switch_cost'],
        'best_override_threshold': best_summary['override_threshold'],
        'switch_cost': best_summary['switch_cost'],
        'imitation_metrics': best_summary['imitation_metrics'],
        'hold_near_best_subset': {
            'hold_chosen_ratio': best_summary['imitation_metrics'].get('hold_near_best_hold_chosen_ratio'),
            'hold_would_win_without_switch_cost_ratio': best_summary['imitation_metrics'].get('hold_would_win_without_switch_cost_ratio'),
            'pred_hold_score_mean': best_summary['imitation_metrics'].get('hold_near_best_pred_hold_score_mean'),
            'pred_best_score_mean': best_summary['imitation_metrics'].get('hold_near_best_pred_best_score_mean'),
            'ordering_success_mean': best_summary['imitation_metrics'].get('hold_near_best_ordering_success_mean'),
        },
        'induced_seld': best_summary['induced_seld'],
        'comparison_refs': refs,
        'comparison_gaps': best_summary['comparison_gaps'],
        'hold_selection_diagnosis': (
            'override fires on a sparse empirical hold-benefit subset'
            if float(best_summary['imitation_metrics'].get('hold_override_rate', 0.0) or 0.0) > 0.0
            else 'gating never overrides, so under-hold remains unchanged'
        ),
        'recommended_for_task64': False,
        'candidate_for_task64': False,
        'deprecated': False,
        'interpretation': (
            'task642 keeps task640v2_both as the action policy and only overrides to hold when the local gating head predicts empirical hold benefit. '
            'This tests whether targeted local override can relieve under-hold without the over-hold failure seen in task640v3.'
        ),
    }
    ensure_dir(eval_dir)
    with open(os.path.join(eval_dir, 'summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(summary, fid, indent=2)
    save_markdown_summary(os.path.join(eval_dir, 'summary.md'), summary)
    with open(os.path.join(eval_dir, 'summary.csv'), 'w', encoding='utf-8', newline='') as fid:
        writer = csv.DictWriter(fid, fieldnames=[
            'variant', 'subset_tag', 'best_switch_cost', 'best_override_threshold',
            'induced_seld', 'hold_ratio', 'switch_rate', 'final_abs_yaw_mae',
            'hold_override_rate', 'hold_override_precision',
            'gap_to_task640v2', 'gap_to_task640v3', 'gap_to_task636', 'gap_to_lag_prev_teacher'
        ])
        writer.writeheader()
        writer.writerow({
            'variant': 'task642',
            'subset_tag': subset_tag,
            'best_switch_cost': best_summary['switch_cost'],
            'best_override_threshold': best_summary['override_threshold'],
            'induced_seld': best_summary['induced_seld']['SELD'],
            'hold_ratio': best_summary['imitation_metrics']['hold_ratio'],
            'switch_rate': best_summary['imitation_metrics']['switch_rate'],
            'final_abs_yaw_mae': best_summary['imitation_metrics']['final_absolute_yaw_sequence_mae'],
            'hold_override_rate': best_summary['imitation_metrics']['hold_override_rate'],
            'hold_override_precision': best_summary['imitation_metrics']['hold_override_precision'],
            'gap_to_task640v2': best_summary['comparison_gaps'].get('gap_to_task640v2_SELD'),
            'gap_to_task640v3': best_summary['comparison_gaps'].get('gap_to_task640v3_SELD'),
            'gap_to_task636': best_summary['comparison_gaps'].get('gap_to_task636_SELD'),
            'gap_to_lag_prev_teacher': best_summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        })
    return summary


def cmd_audit(args):
    device = pick_device(args.device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(args.base_checkpoint, map_location='cpu')
    subset_info = subset_lists(dataset_payload, args.subset_manifest)
    file_ids = list(subset_info['val_file_ids'] if args.audit_split == 'val' else subset_info['train_file_ids'])
    base_model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    base_model.load_state_dict(checkpoint['model_state'])
    base_model.eval()
    _, records, _ = task642_step_records(
        base_model,
        dataset_payload,
        file_ids,
        device=device,
        switch_cost=args.switch_cost,
        override_model=None,
    )
    summary = save_audit(args.output_dir, records, f'{subset_info["tag"]}_{args.audit_split}')
    print(json.dumps(summary, indent=2))


def cmd_train(args):
    device = pick_device(args.device)
    dataset_payload = torch.load(args.dataset_path, map_location='cpu', weights_only=False)
    checkpoint = torch.load(args.base_checkpoint, map_location='cpu')
    subset_info = subset_lists(dataset_payload, args.subset_manifest)

    base_model = Task640Model(
        context_dim=int(checkpoint['context_dim']),
        nb_actions=int(checkpoint['nb_actions']),
        hidden_dim=int(checkpoint['hidden_dim']),
        dropout=float(checkpoint['dropout']),
    ).to(device)
    base_model.load_state_dict(checkpoint['model_state'])
    base_model.eval()

    audit_root = args.audit_output_dir or os.path.join(os.getcwd(), 'results_l2', 'task642_hold_audit', args.job_id)
    ensure_dir(audit_root)
    _, train_records, _ = task642_step_records(
        base_model,
        dataset_payload,
        subset_info['train_file_ids'],
        device=device,
        switch_cost=args.switch_cost,
        override_model=None,
    )
    _, val_records, _ = task642_step_records(
        base_model,
        dataset_payload,
        subset_info['val_file_ids'],
        device=device,
        switch_cost=args.switch_cost,
        override_model=None,
    )
    train_audit = save_audit(os.path.join(audit_root, 'train'), train_records, f"{subset_info['tag']}_train")
    val_audit = save_audit(os.path.join(audit_root, 'val'), val_records, f"{subset_info['tag']}_val")

    gate_model, mean, std, train_summary = train_gate_model(
        train_records,
        val_records,
        device=device,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
    )
    out_dir = os.path.join(args.output_dir, f'task642_{args.job_id}')
    ensure_dir(out_dir)
    checkpoint_path = os.path.join(out_dir, 'best.pt')
    feature_dim = len(train_records[0]['feature_vector'])
    payload = {
        'variant': 'task642',
        'job_id': args.job_id,
        'teacher_task_id': str(args.teacher_task_id),
        'base_checkpoint': args.base_checkpoint,
        'dataset_path': args.dataset_path,
        'input_dim': int(feature_dim),
        'hidden_dim': int(args.hidden_dim),
        'dropout': float(args.dropout),
        'lr': float(args.lr),
        'weight_decay': float(args.weight_decay),
        'switch_cost': float(args.switch_cost),
        'feature_mean': np.asarray(mean, dtype=np.float32),
        'feature_std': np.asarray(std, dtype=np.float32),
        'model_state': {k: v.detach().cpu() for k, v in gate_model.state_dict().items()},
        'train_summary': train_summary,
        'audit_summary': {
            'train': train_audit,
            'val': val_audit,
        },
        'model_description': 'Task642Gate MLP over task640v2_both base context + base score margins for local hold override',
        'input_description': [
            'task640 base context vector',
            'raw base policy score vector',
            'base action one-hot',
            'derived margins: hold-vs-base, hold-vs-best-nonhold, best-vs-second, entropy',
        ],
    }
    torch.save(payload, checkpoint_path)
    with open(os.path.join(out_dir, 'train_summary.json'), 'w', encoding='utf-8') as fid:
        json.dump(payload['train_summary'], fid, indent=2)
    print(json.dumps({
        'checkpoint': checkpoint_path,
        'train_summary': train_summary,
        'audit_root': audit_root,
    }, indent=2))


def cmd_eval(args):
    summary = run_eval(
        base_checkpoint_path=args.base_checkpoint,
        gate_checkpoint_path=args.gating_checkpoint,
        dataset_path=args.dataset_path,
        subset_manifest_path=args.subset_manifest,
        eval_dir=args.eval_dir,
        rollout_root=args.rollout_dir,
        induced_output_dir=args.induced_output_dir,
        teacher_task_id=args.teacher_task_id,
        evaluator_task_id=args.evaluator_task_id,
        evaluator_job_id=args.evaluator_job_id,
        device_arg=args.device,
        switch_cost_sweep=args.switch_cost_sweep,
        override_threshold_sweep=args.override_threshold_sweep,
        force_rebuild=args.force_rebuild,
        task634_ref_summary=args.task634_ref_summary,
        task635_ref_summary=args.task635_ref_summary,
        task636_ref_summary=args.task636_ref_summary,
        task639v3_ref_summary=args.task639v3_ref_summary,
        task640v3_ref_summary=args.task640v3_ref_summary,
        task640v2_ref_summary=args.task640v2_ref_summary,
    )
    print(json.dumps({
        'best_switch_cost': summary['best_switch_cost'],
        'best_override_threshold': summary['best_override_threshold'],
        'induced_seld': summary['induced_seld']['SELD'],
        'hold_ratio': summary['imitation_metrics']['hold_ratio'],
        'hold_override_rate': summary['imitation_metrics']['hold_override_rate'],
        'gap_to_lag_prev_teacher': summary['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description='Task642 empirical hold-benefit audit + local hold override gating')
    sub = parser.add_subparsers(dest='cmd', required=True)

    audit = sub.add_parser('audit')
    audit.add_argument('--base-checkpoint', required=True)
    audit.add_argument('--dataset-path', required=True)
    audit.add_argument('--subset-manifest', required=True)
    audit.add_argument('--audit-split', choices=['train', 'val'], default='val')
    audit.add_argument('--output-dir', required=True)
    audit.add_argument('--teacher-task-id', default='612')
    audit.add_argument('--device', default='auto')
    audit.add_argument('--switch-cost', type=float, default=0.001)
    audit.set_defaults(func=cmd_audit)

    train = sub.add_parser('train')
    train.add_argument('--base-checkpoint', required=True)
    train.add_argument('--dataset-path', required=True)
    train.add_argument('--subset-manifest', required=True)
    train.add_argument('--job-id', required=True)
    train.add_argument('--teacher-task-id', default='612')
    train.add_argument('--output-dir', default='policy_models')
    train.add_argument('--audit-output-dir', default='')
    train.add_argument('--device', default='auto')
    train.add_argument('--hidden-dim', type=int, default=64)
    train.add_argument('--dropout', type=float, default=0.1)
    train.add_argument('--lr', type=float, default=1e-3)
    train.add_argument('--weight-decay', type=float, default=1e-4)
    train.add_argument('--batch-size', type=int, default=128)
    train.add_argument('--max-epochs', type=int, default=20)
    train.add_argument('--switch-cost', type=float, default=0.001)
    train.set_defaults(func=cmd_train)

    ev = sub.add_parser('eval')
    ev.add_argument('--base-checkpoint', required=True)
    ev.add_argument('--gating-checkpoint', required=True)
    ev.add_argument('--dataset-path', required=True)
    ev.add_argument('--subset-manifest', required=True)
    ev.add_argument('--eval-dir', required=True)
    ev.add_argument('--rollout-dir', required=True)
    ev.add_argument('--induced-output-dir', default='')
    ev.add_argument('--teacher-task-id', default='612')
    ev.add_argument('--evaluator-task-id', default='612')
    ev.add_argument('--evaluator-job-id', default='')
    ev.add_argument('--device', default='auto')
    ev.add_argument('--switch-cost-sweep', default='0.0,0.001,0.005')
    ev.add_argument('--override-threshold-sweep', default='0.5,0.6,0.7')
    ev.add_argument('--force-rebuild', action='store_true')
    ev.add_argument('--task634-ref-summary', default='')
    ev.add_argument('--task635-ref-summary', default='')
    ev.add_argument('--task636-ref-summary', default='')
    ev.add_argument('--task639v3-ref-summary', default='')
    ev.add_argument('--task640v3-ref-summary', default='')
    ev.add_argument('--task640v2-ref-summary', default='')
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
