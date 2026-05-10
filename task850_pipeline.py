import argparse
import csv
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from task800_pipeline import (
    DEFAULT_INITIAL_YAW_CHOICES_DEG,
    DEFAULT_INITIAL_YAW_MODE,
    EPS,
    angular_distance_rad,
    default_paths as task800_default_paths,
    evaluate_induced_seld_local,
    extract_seld_scalar,
    load_simulator,
    mean_or_zero,
    normalize_file_id,
    normalize_initial_yaw_mode,
    parse_initial_yaw_choices_deg,
    read_ref_summary,
    resolve_initial_yaw_for_eval,
    set_seed,
    summarize_action_prefix_sequences,
    wrap_angle_rad,
    yaw_deg_to_bin,
)
from task850_dataset import (
    build_dataset_from_dual_teacher,
    build_dataset_from_simulator,
    load_dual_teacher_payload,
    save_dataset_payload,
)
from task850_features import (
    build_step_feature,
    selector_action_index_from_yaw_rad,
    selector_action_label,
    selector_action_values_from_sim_meta,
    standardize_feature_matrix,
)
from task850_model import Task850Model
from build_task63_dataset import pick_device


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def default_strong_simulator_path(run_mode='smallval', teacher_task_id='612'):
    run_mode = str(run_mode or 'smallval')
    teacher_task_id = str(teacher_task_id)
    repo_root = os.path.dirname(os.path.abspath(__file__))
    if run_mode == 'smoke':
        rel_path = f'results_l2/task650_simulator/task650_smoke_t{teacher_task_id}_strongabs/simulator.pt'
    else:
        rel_path = f'results_l2/task650_simulator/task650_smallval_t{teacher_task_id}_strongabs/simulator.pt'
    return os.path.join(repo_root, rel_path)


def parse_threshold_values(text, fallback=0.5):
    raw = str(text or '').strip()
    if not raw:
        return [float(fallback)]
    values = []
    for part in raw.split(','):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        values.append(float(fallback))
    seen = set()
    ordered = []
    for val in values:
        key = round(float(val), 6)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(float(val))
    return ordered


class Task850WindowDataset(Dataset):
    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        selector_weight = sample.get('selector_weight', sample.get('selector_mask'))
        return {
            'features': torch.from_numpy(np.asarray(sample['features'], dtype=np.float32)),
            'gate_targets': torch.from_numpy(np.asarray(sample['gate_targets'], dtype=np.float32)),
            'selector_targets': torch.from_numpy(np.asarray(sample['selector_targets'], dtype=np.int64)),
            'selector_soft_target': torch.from_numpy(np.asarray(sample.get('selector_soft_target'), dtype=np.float32)),
            'selector_weight': torch.from_numpy(np.asarray(selector_weight, dtype=np.float32)),
            'valid_mask': torch.from_numpy(np.asarray(sample['valid_mask'], dtype=np.float32)),
        }


def masked_bce_with_logits(logits, targets, mask, pos_weight=None, focal_gamma=0.0):
    logits = logits.float()
    targets = targets.float()
    mask = mask.float()
    pos_weight_tensor = None if pos_weight is None else torch.as_tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none', pos_weight=pos_weight_tensor)
    if float(focal_gamma) > 0.0:
        prob = torch.sigmoid(logits)
        pt = targets * prob + (1.0 - targets) * (1.0 - prob)
        loss = loss * torch.pow(torch.clamp(1.0 - pt, min=0.0), float(focal_gamma))
    denom = torch.clamp(mask.sum(), min=1.0)
    return torch.sum(loss * mask) / denom


def masked_selector_ce(logits, targets, weight):
    logits = logits.float()
    targets = targets.long()
    weight = weight.float()
    loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none')
    denom = torch.clamp(weight.sum(), min=1.0)
    return torch.sum(loss * weight) / denom


def masked_selector_soft_kl(logits, soft_targets, weight, temperature=1.0):
    logits = logits.float()
    soft_targets = soft_targets.float()
    weight = weight.float()
    temp = max(float(temperature), 1e-6)
    log_prob = F.log_softmax(logits / temp, dim=-1)
    target_prob = torch.clamp(soft_targets, min=0.0)
    target_prob = target_prob / torch.clamp(target_prob.sum(dim=-1, keepdim=True), min=1e-6)
    kl = torch.sum(target_prob * (torch.log(torch.clamp(target_prob, min=1e-6)) - log_prob), dim=-1)
    denom = torch.clamp(weight.sum(), min=1.0)
    return torch.sum(kl * weight) / denom


def compute_gate_stats(pred, target, mask):
    pred = np.asarray(pred, dtype=np.float32) > 0.5
    target = np.asarray(target, dtype=np.float32) > 0.5
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    pred = pred[mask]
    target = target[mask]
    tp = int(np.sum(pred & target))
    fp = int(np.sum(pred & ~target))
    fn = int(np.sum(~pred & target))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float((2.0 * precision * recall) / max(precision + recall, EPS))
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'positive_rate': float(np.mean(pred)) if pred.size else 0.0,
        'target_positive_rate': float(np.mean(target)) if target.size else 0.0,
    }


def compute_selector_stats(pred_idx, target_idx, mask, action_values_deg):
    pred_idx = np.asarray(pred_idx, dtype=np.int64)
    target_idx = np.asarray(target_idx, dtype=np.int64)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    pred_idx = pred_idx[mask]
    target_idx = target_idx[mask]
    if pred_idx.size == 0:
        return {
            'accuracy': 0.0,
            'yaw_mae_deg': 0.0,
            'count': 0,
        }
    pred_deg = np.asarray([float(action_values_deg[int(idx)]) for idx in pred_idx], dtype=np.float32)
    target_deg = np.asarray([float(action_values_deg[int(idx)]) for idx in target_idx], dtype=np.float32)
    yaw_mae = np.asarray([
        abs(math.degrees(angular_distance_rad(math.radians(float(a)), math.radians(float(b)))))
        for a, b in zip(pred_deg, target_deg)
    ], dtype=np.float32)
    return {
        'accuracy': float(np.mean(pred_idx == target_idx)),
        'yaw_mae_deg': float(np.mean(yaw_mae)) if yaw_mae.size else 0.0,
        'count': int(pred_idx.size),
    }


def load_dataset_payload(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs):
    action_counts = Counter()
    hold_flags = []
    switch_flags = []
    yaw_changes = []
    prefixes = {}
    for labels, yaw_schedule, initial_yaw_deg in zip(action_label_sequences, yaw_sequences, initial_yaw_degs):
        labels = list(labels)
        yaw_schedule = np.asarray(yaw_schedule, dtype=np.float32)
        if not labels:
            continue
        for label in labels:
            action_counts[str(label)] += 1
            hold_flags.append(1 if str(label) == 'hold' else 0)
        if len(labels) > 1:
            switch_flags.extend([1 if labels[i] != labels[i - 1] else 0 for i in range(1, len(labels))])
        prev = np.concatenate((np.asarray([math.radians(float(initial_yaw_deg))], dtype=np.float32), yaw_schedule[:-1]), axis=0)
        yaw_changes.extend([abs(math.degrees(wrap_angle_rad(float(cur) - float(prev_yaw)))) for cur, prev_yaw in zip(yaw_schedule, prev)])
        prefix = ' '.join(labels[:3])
        prefixes[prefix] = int(prefixes.get(prefix, 0)) + 1
    dominant_prefix = None
    dominant_rate = 0.0
    if prefixes:
        dominant_prefix = max(prefixes.items(), key=lambda kv: kv[1])[0]
        dominant_rate = float(max(prefixes.values()) / max(len(action_label_sequences), 1))
    return {
        'action_histogram': dict(sorted(action_counts.items())),
        'hold_ratio': float(np.mean(hold_flags)) if hold_flags else 0.0,
        'update_rate': float(1.0 - np.mean(hold_flags)) if hold_flags else 0.0,
        'switch_rate': float(np.mean(switch_flags)) if switch_flags else 0.0,
        'avg_yaw_change_deg': float(np.mean(yaw_changes)) if yaw_changes else 0.0,
        'dominant_first_three_prefix': dominant_prefix,
        'dominant_first_three_prefix_rate': dominant_rate,
        'first_three_prefix_histogram': dict(sorted(prefixes.items())),
        'initial_yaw_hist': {str(k): int(v) for k, v in sorted(Counter('{:.6f}'.format(v) for v in initial_yaw_degs).items())},
    }


def oracle_alignment_score(yaw_rad, target_yaw_rad):
    return float(1.0 - (angular_distance_rad(float(yaw_rad), float(target_yaw_rad)) / math.pi))


def compute_rollout_teacher_metrics(file_payload, yaw_schedule_rad, action_values_deg):
    teacher_yaw = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
    duration = np.asarray(file_payload['duration_frames'], dtype=np.float32)
    weight_sum = float(np.clip(np.sum(duration), EPS, None))
    policy_align = float(np.sum(duration * np.asarray([oracle_alignment_score(y, t) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)) / weight_sum)
    mae_deg = float(np.sum(duration * np.asarray([abs(math.degrees(angular_distance_rad(y, t))) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)) / weight_sum)
    static_aligns = []
    teacher_rollout = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
    for yaw_deg in action_values_deg:
        yaw_rad = math.radians(float(yaw_deg))
        static_aligns.append(float(np.sum(duration * np.asarray([oracle_alignment_score(yaw_rad, t) for t in teacher_rollout], dtype=np.float32)) / weight_sum))
    best_static_alignment = float(max(static_aligns)) if static_aligns else 0.0
    return {
        'mean_oracle_alignment': policy_align,
        'mean_target_yaw_mae_deg': mae_deg,
        'best_static_oracle_alignment': best_static_alignment,
        'static_advantage': float(policy_align - best_static_alignment),
    }


def rollout_model_on_files(
    sim_payload,
    file_ids,
    model,
    scaler,
    action_values_deg,
    rollout_dir=None,
    gate_threshold=0.5,
    cooldown_steps=1,
    gate_proposal_gap_min_deg=20.0,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name='eval',
    device='cpu',
):
    if rollout_dir:
        ensure_dir(rollout_dir)
    model.eval()
    scaler_mean = np.asarray(scaler['mean'], dtype=np.float32)
    scaler_std = np.asarray(scaler['std'], dtype=np.float32)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    gate_probs = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        hidden = None
        prev_gate_flag = 0.0
        cooldown = 0
        file_action_labels = []
        file_yaw_schedule = []
        meta = sim_payload['meta']
        writer = None
        file_handle = None
        if rollout_dir:
            csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
            file_handle = open(csv_path, 'w', encoding='utf-8', newline='')
            writer = csv.writer(file_handle)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
        try:
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                feat, _ = build_step_feature(file_payload, int(local_idx), current_yaw, prev_gate_flag=prev_gate_flag)
                feat = standardize_feature_matrix(feat[np.newaxis, :], scaler_mean, scaler_std)[0]
                inp = torch.from_numpy(feat).unsqueeze(0).to(device)
                out = model.forward_step(inp, hidden=hidden)
                hidden = out['hidden']
                gate_prob = float(torch.sigmoid(out['gate_logits'])[0].detach().cpu().item())
                selector_idx = int(torch.argmax(out['selector_logits'], dim=-1)[0].detach().cpu().item())
                proposal_yaw_deg = float(action_values_deg[selector_idx])
                proposal_gap_deg = abs(math.degrees(angular_distance_rad(float(current_yaw), math.radians(proposal_yaw_deg))))
                gate_probs.append(gate_prob)
                update = bool((gate_prob >= float(gate_threshold)) and (cooldown <= 0) and (proposal_gap_deg >= float(gate_proposal_gap_min_deg)))
                if update:
                    current_yaw = math.radians(proposal_yaw_deg)
                    label = selector_action_label(selector_idx, action_values_deg)
                    cooldown = int(cooldown_steps)
                else:
                    label = 'hold'
                    cooldown = max(int(cooldown) - 1, 0)
                prev_gate_flag = 1.0 if update else 0.0
                file_action_labels.append(label)
                file_yaw_schedule.append(float(current_yaw))
                if writer is not None:
                    writer.writerow([
                        file_id,
                        int(seg_idx),
                        int(file_payload['start_label_frame'][local_idx]),
                        f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                        int(file_payload['duration_frames'][local_idx]),
                        f'{float(initial_yaw_deg):.3f}',
                        f'{float(current_yaw):.6f}',
                        f'{float(math.degrees(current_yaw)):.3f}',
                        int(yaw_deg_to_bin(math.degrees(current_yaw), meta['bin_step_deg'], meta['nb_bins'])),
                        'task850',
                        int(meta['update_frames']),
                        0.0,
                    ])
        finally:
            if file_handle is not None:
                file_handle.close()
        action_label_sequences.append(file_action_labels)
        yaw_sequences.append(np.asarray(file_yaw_schedule, dtype=np.float32))
        initial_yaw_degs.append(float(initial_yaw_deg))
        teacher_metrics = compute_rollout_teacher_metrics(file_payload, np.asarray(file_yaw_schedule, dtype=np.float32), action_values_deg)
        oracle_align_vals.append(float(teacher_metrics['mean_oracle_alignment']))
        oracle_mae_vals.append(float(teacher_metrics['mean_target_yaw_mae_deg']))
        static_adv_vals.append(float(teacher_metrics['static_advantage']))
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['mean_static_advantage'] = mean_or_zero(static_adv_vals)
    stats['mean_gate_prob'] = mean_or_zero(gate_probs)
    return stats


def write_teacher_rollout_csv(sim_payload, file_ids, rollout_dir):
    ensure_dir(rollout_dir)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    for file_id in file_ids:
        file_payload = sim_payload['files'][file_id]
        teacher_yaw = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
        labels = []
        prev = teacher_yaw[0] if teacher_yaw.size else 0.0
        csv_path = os.path.join(rollout_dir, f'{file_id}.csv')
        meta = sim_payload['meta']
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['file_id','segment_idx','start_label_frame','start_time_s','duration_frames','initial_yaw_deg','yaw_rad','yaw_deg','yaw_bin','oracle_mode','oracle_update_frames','oracle_slew_deg_per_sec'])
            for local_idx, seg_idx in enumerate(np.asarray(file_payload['segment_idx'], dtype=np.int64).tolist()):
                cur = float(teacher_yaw[local_idx])
                if local_idx == 0 or angular_distance_rad(cur, prev) < 1e-6:
                    labels.append('hold')
                else:
                    yaw_deg = math.degrees(cur)
                    labels.append('yaw{:+d}'.format(int(round(yaw_deg))) if abs(yaw_deg) >= 1e-6 else 'yaw0')
                writer.writerow([
                    file_id,
                    int(seg_idx),
                    int(file_payload['start_label_frame'][local_idx]),
                    f'{float(file_payload["start_time_s"][local_idx]):.3f}',
                    int(file_payload['duration_frames'][local_idx]),
                    f'{0.0:.3f}',
                    f'{cur:.6f}',
                    f'{float(math.degrees(cur)):.3f}',
                    int(yaw_deg_to_bin(math.degrees(cur), meta['bin_step_deg'], meta['nb_bins'])),
                    'teacher',
                    int(meta['update_frames']),
                    0.0,
                ])
                prev = cur
        action_label_sequences.append(labels)
        yaw_sequences.append(teacher_yaw)
        initial_yaw_degs.append(0.0)
        teacher_metrics = compute_rollout_teacher_metrics(file_payload, teacher_yaw, selector_action_values_from_sim_meta(meta))
        oracle_align_vals.append(float(teacher_metrics['mean_oracle_alignment']))
        oracle_mae_vals.append(float(teacher_metrics['mean_target_yaw_mae_deg']))
        static_adv_vals.append(float(teacher_metrics['static_advantage']))
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats['mean_oracle_alignment'] = mean_or_zero(oracle_align_vals)
    stats['mean_target_yaw_mae_deg'] = mean_or_zero(oracle_mae_vals)
    stats['mean_static_advantage'] = mean_or_zero(static_adv_vals)
    stats['mean_gate_prob'] = 1.0
    return stats


def evaluate_teacher_forced(model, loader, action_values_deg, gate_threshold=0.5, device='cpu'):
    model.eval()
    all_gate_pred = []
    all_gate_target = []
    all_gate_mask = []
    all_sel_pred = []
    all_sel_target = []
    all_sel_mask = []
    total_gate_loss = 0.0
    total_sel_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in loader:
            x = batch['features'].to(device)
            gate_targets = batch['gate_targets'].to(device)
            selector_targets = batch['selector_targets'].to(device)
            selector_weight = batch['selector_weight'].to(device)
            valid_mask = batch['valid_mask'].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out['gate_logits'], gate_targets, valid_mask)
            selector_loss = masked_selector_ce(out['selector_logits'], selector_targets, selector_weight)
            total_gate_loss += float(gate_loss.detach().cpu().item())
            total_sel_loss += float(selector_loss.detach().cpu().item())
            total_batches += 1
            gate_prob = torch.sigmoid(out['gate_logits']).detach().cpu().numpy()
            gate_pred = (gate_prob >= float(gate_threshold)).astype(np.float32)
            sel_pred = torch.argmax(out['selector_logits'], dim=-1).detach().cpu().numpy()
            all_gate_pred.append(gate_pred)
            all_gate_target.append(gate_targets.detach().cpu().numpy())
            all_gate_mask.append(valid_mask.detach().cpu().numpy())
            all_sel_pred.append(sel_pred)
            all_sel_target.append(selector_targets.detach().cpu().numpy())
            all_sel_mask.append(selector_weight.detach().cpu().numpy())
    gate_stats = compute_gate_stats(
        np.concatenate(all_gate_pred, axis=0) if all_gate_pred else np.zeros((0,), dtype=np.float32),
        np.concatenate(all_gate_target, axis=0) if all_gate_target else np.zeros((0,), dtype=np.float32),
        np.concatenate(all_gate_mask, axis=0) if all_gate_mask else np.zeros((0,), dtype=np.float32),
    )
    selector_stats = compute_selector_stats(
        np.concatenate(all_sel_pred, axis=0) if all_sel_pred else np.zeros((0,), dtype=np.int64),
        np.concatenate(all_sel_target, axis=0) if all_sel_target else np.zeros((0,), dtype=np.int64),
        np.concatenate(all_sel_mask, axis=0) if all_sel_mask else np.zeros((0,), dtype=np.float32),
        action_values_deg,
    )
    return {
        'gate_loss': float(total_gate_loss / max(total_batches, 1)),
        'selector_loss': float(total_sel_loss / max(total_batches, 1)),
        'gate': gate_stats,
        'selector': selector_stats,
    }


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    action_values_deg = list(ckpt['selector_action_values_deg'])
    model = Task850Model(
        input_dim=int(ckpt['input_dim']),
        action_dim=int(ckpt['action_dim']),
        action_values_deg=action_values_deg,
        hidden_dim=int(ckpt['hidden_dim']),
        num_layers=int(ckpt['num_layers']),
        dropout=float(ckpt['dropout']),
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def write_summary_md(path, summary):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('# Task850 Summary\n\n')
        for key, val in summary.items():
            if isinstance(val, (dict, list)):
                f.write(f'## {key}\n')
                f.write('```json\n')
                f.write(json.dumps(val, ensure_ascii=False, indent=2))
                f.write('\n```\n\n')
            else:
                f.write(f'- {key}: `{val}`\n')


def build_dataset_cmd(args):
    sim_payload = load_simulator(args.simulator_path)
    if args.dual_teacher_path:
        teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
        payload = build_dataset_from_dual_teacher(
            sim_payload,
            teacher_payload,
            seq_len=args.seq_len,
            stride=args.stride,
            initial_yaw_choices_deg=parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg),
            selector_gate_positive_weight=args.selector_gate_positive_weight,
            selector_non_gate_weight=args.selector_non_gate_weight,
        )
    else:
        payload = build_dataset_from_simulator(
            sim_payload,
            seq_len=args.seq_len,
            stride=args.stride,
            initial_yaw_choices_deg=parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg),
            target_horizon_steps=args.target_horizon_steps,
            target_horizon_decay=args.target_horizon_decay,
            gate_adv_min=args.gate_adv_min,
            gate_proposal_gap_min_deg=args.gate_proposal_gap_min_deg,
            selector_non_silence_weight=args.selector_non_silence_weight,
        )
    ensure_dir(os.path.dirname(args.output_path))
    save_dataset_payload(args.output_path, payload)
    summary = {
        'output_path': args.output_path,
        'num_train_windows': len(payload['train_windows']),
        'num_val_windows': len(payload['val_windows']),
        'input_dim': int(payload['meta']['input_dim']),
        'dataset_mode': payload['meta'].get('dataset_mode', 'strong_teacher'),
        'selector_action_values_deg': list(payload['meta']['selector_action_values_deg']),
        'train_sequences_summary': payload['train_sequences_summary'],
        'val_sequences_summary': payload['val_sequences_summary'],
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def train_cmd(args):
    set_seed(args.seed)
    dataset_payload = load_dataset_payload(args.dataset_path)
    action_values_deg = tuple(float(x) for x in dataset_payload['meta']['selector_action_values_deg'])
    train_ds = Task850WindowDataset(dataset_payload['train_windows'])
    val_ds = Task850WindowDataset(dataset_payload['val_windows'])
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    device = pick_device(args.device)
    model = Task850Model(
        input_dim=int(dataset_payload['meta']['input_dim']),
        action_dim=len(action_values_deg),
        action_values_deg=action_values_deg,
        hidden_dim=int(args.hidden_dim),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    train_gate_positive = float(dataset_payload['train_sequences_summary'].get('gate_positive_rate', 0.0))
    pos_weight = float((1.0 - train_gate_positive) / max(train_gate_positive, 1e-6)) if train_gate_positive > 0 else 1.0
    gate_threshold_candidates = parse_threshold_values(args.gate_threshold_values, fallback=args.gate_threshold)
    train_rows = []
    best_metric = None
    best_state = None
    sim_payload = load_simulator(args.simulator_path)
    scaler = dataset_payload['scaler']
    selector_pretrain_epochs = int(args.selector_pretrain_epochs)
    initial_yaw_choices = parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)
    for epoch in range(int(args.max_epochs)):
        model.train()
        train_gate_loss = 0.0
        train_selector_loss = 0.0
        batches = 0
        gate_loss_weight_eff = 0.0 if epoch < selector_pretrain_epochs else float(args.gate_loss_weight)
        selector_loss_weight_eff = float(args.selector_loss_weight)
        for batch in train_loader:
            x = batch['features'].to(device)
            gate_targets = batch['gate_targets'].to(device)
            selector_targets = batch['selector_targets'].to(device)
            selector_soft_target = batch['selector_soft_target'].to(device)
            selector_weight = batch['selector_weight'].to(device)
            valid_mask = batch['valid_mask'].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out['gate_logits'], gate_targets, valid_mask, pos_weight=pos_weight, focal_gamma=args.gate_focal_gamma)
            selector_ce_loss = masked_selector_ce(out['selector_logits'], selector_targets, selector_weight)
            selector_soft_loss = masked_selector_soft_kl(
                out['selector_logits'],
                selector_soft_target,
                selector_weight,
                temperature=args.selector_soft_temperature,
            )
            selector_loss = float(args.selector_hard_loss_weight) * selector_ce_loss + float(args.selector_soft_loss_weight) * selector_soft_loss
            loss = gate_loss_weight_eff * gate_loss + selector_loss_weight_eff * selector_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            train_gate_loss += float(gate_loss.detach().cpu().item())
            train_selector_loss += float(selector_loss.detach().cpu().item())
            batches += 1

        best_threshold = None
        best_threshold_stats = None
        best_threshold_key = None
        for gate_threshold in gate_threshold_candidates:
            rl_stats = rollout_model_on_files(
                sim_payload,
                sim_payload.get('val_file_ids', []),
                model,
                scaler,
                action_values_deg,
                rollout_dir=None,
                gate_threshold=gate_threshold,
                cooldown_steps=args.cooldown_steps,
                gate_proposal_gap_min_deg=args.gate_proposal_gap_min_deg,
                initial_yaw_mode=args.initial_yaw_mode,
                initial_yaw_choices_deg=initial_yaw_choices,
                seed=int(args.seed) + 31,
                split_name='val_eval',
                device=device,
            )
            key = (
                float(rl_stats.get('mean_static_advantage', 0.0)),
                float(rl_stats.get('mean_oracle_alignment', 0.0)),
                float(rl_stats.get('update_rate', 0.0)),
            )
            if best_threshold_key is None or key > best_threshold_key:
                best_threshold_key = key
                best_threshold = float(gate_threshold)
                best_threshold_stats = rl_stats
        teacher_forced = evaluate_teacher_forced(model, val_loader, action_values_deg, gate_threshold=best_threshold, device=device)
        rl_stats = best_threshold_stats or {}
        metric = (
            float(rl_stats.get('mean_static_advantage', 0.0)),
            float(rl_stats.get('mean_oracle_alignment', 0.0)),
            float(rl_stats.get('update_rate', 0.0)),
        )
        row = {
            'epoch': int(epoch),
            'stage': 'selector_pretrain' if epoch < selector_pretrain_epochs else 'joint',
            'gate_loss_weight_eff': float(gate_loss_weight_eff),
            'selector_loss_weight_eff': float(selector_loss_weight_eff),
            'train_gate_loss': float(train_gate_loss / max(batches, 1)),
            'train_selector_loss': float(train_selector_loss / max(batches, 1)),
            'val_gate_loss': float(teacher_forced['gate_loss']),
            'val_selector_loss': float(teacher_forced['selector_loss']),
            'val_gate_precision': float(teacher_forced['gate']['precision']),
            'val_gate_recall': float(teacher_forced['gate']['recall']),
            'val_gate_f1': float(teacher_forced['gate']['f1']),
            'val_selector_acc': float(teacher_forced['selector']['accuracy']),
            'val_selector_yaw_mae_deg': float(teacher_forced['selector']['yaw_mae_deg']),
            'val_gate_threshold': float(best_threshold),
            'val_rollout_oracle_alignment': float(rl_stats.get('mean_oracle_alignment', 0.0)),
            'val_rollout_target_yaw_mae_deg': float(rl_stats.get('mean_target_yaw_mae_deg', 0.0)),
            'val_rollout_static_advantage': float(rl_stats.get('mean_static_advantage', 0.0)),
            'val_rollout_hold_ratio': float(rl_stats.get('hold_ratio', 0.0)),
            'val_rollout_update_rate': float(rl_stats.get('update_rate', 0.0)),
            'val_rollout_dominant_prefix': rl_stats.get('dominant_first_three_prefix'),
        }
        train_rows.append(row)
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_state = {
                'epoch': int(epoch),
                'state_dict': model.state_dict(),
                'input_dim': int(dataset_payload['meta']['input_dim']),
                'action_dim': len(action_values_deg),
                'hidden_dim': int(args.hidden_dim),
                'num_layers': int(args.num_layers),
                'dropout': float(args.dropout),
                'selector_action_values_deg': list(action_values_deg),
                'scaler': {
                    'mean': np.asarray(scaler['mean'], dtype=np.float32),
                    'std': np.asarray(scaler['std'], dtype=np.float32),
                },
                'simulator_path': args.simulator_path,
                'teacher_task_id': str(args.teacher_task_id),
                'evaluator_job_id': str(args.evaluator_job_id),
                'gate_threshold': float(best_threshold),
                'gate_threshold_values': list(gate_threshold_candidates),
                'cooldown_steps': int(args.cooldown_steps),
                'gate_proposal_gap_min_deg': float(args.gate_proposal_gap_min_deg),
                'initial_yaw_mode': str(args.initial_yaw_mode),
                'initial_yaw_choices_deg': list(initial_yaw_choices),
                'train_config': {
                    'seq_len': int(dataset_payload['meta']['seq_len']),
                    'stride': int(dataset_payload['meta']['stride']),
                    'target_horizon_steps': int(dataset_payload['meta'].get('target_horizon_steps', 0)),
                    'target_horizon_decay': float(dataset_payload['meta'].get('target_horizon_decay', 0.0)),
                    'gate_adv_min': float(dataset_payload['meta'].get('gate_adv_min', 0.0)),
                    'gate_proposal_gap_min_deg': float(dataset_payload['meta'].get('gate_proposal_gap_min_deg', args.gate_proposal_gap_min_deg)),
                    'selector_non_silence_weight': float(dataset_payload['meta'].get('selector_non_silence_weight', 0.0)),
                    'selector_gate_positive_weight': float(dataset_payload['meta'].get('selector_gate_positive_weight', 0.0)),
                    'selector_non_gate_weight': float(dataset_payload['meta'].get('selector_non_gate_weight', 0.0)),
                    'dataset_mode': str(dataset_payload['meta'].get('dataset_mode', 'strong_teacher')),
                    'selector_pretrain_epochs': int(selector_pretrain_epochs),
                    'selector_hard_loss_weight': float(args.selector_hard_loss_weight),
                    'selector_soft_loss_weight': float(args.selector_soft_loss_weight),
                    'selector_soft_temperature': float(args.selector_soft_temperature),
                },
                'best_metric_name': 'val_rollout_static_advantage_then_oracle_alignment_then_update_rate',
                'best_metric_value': {
                    'val_rollout_static_advantage': float(best_metric[0]),
                    'val_rollout_oracle_alignment': float(best_metric[1]),
                    'val_rollout_update_rate': float(best_metric[2]),
                },
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(best_state, args.checkpoint_path)

    if args.train_csv:
        ensure_dir(os.path.dirname(args.train_csv))
        with open(args.train_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ['epoch'])
            writer.writeheader()
            for row in train_rows:
                writer.writerow(row)
    summary = {
        'checkpoint_path': args.checkpoint_path,
        'best_metric_name': 'val_rollout_static_advantage_then_oracle_alignment_then_update_rate',
        'best_metric_value': None if best_metric is None else {
            'val_rollout_static_advantage': float(best_metric[0]),
            'val_rollout_oracle_alignment': float(best_metric[1]),
            'val_rollout_update_rate': float(best_metric[2]),
        },
        'best_epoch': None if best_state is None else int(best_state['epoch']),
        'num_train_windows': len(dataset_payload['train_windows']),
        'num_val_windows': len(dataset_payload['val_windows']),
        'dataset_mode': str(dataset_payload['meta'].get('dataset_mode', 'strong_teacher')),
        'train_sequences_summary': dataset_payload['train_sequences_summary'],
        'val_sequences_summary': dataset_payload['val_sequences_summary'],
        'gate_threshold_values': list(gate_threshold_candidates),
        'last_epoch': train_rows[-1] if train_rows else {},
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.summary_md:
        write_summary_md(args.summary_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def eval_cmd(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, model = load_checkpoint(args.checkpoint_path, device=device)
    action_values_deg = tuple(float(x) for x in ckpt['selector_action_values_deg'])
    scaler = ckpt['scaler']
    initial_yaw_mode = normalize_initial_yaw_mode(ckpt.get('initial_yaw_mode', DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get('initial_yaw_choices_deg', list(DEFAULT_INITIAL_YAW_CHOICES_DEG)))
    gate_threshold = float(ckpt.get('gate_threshold', 0.5))
    cooldown_steps = int(ckpt.get('cooldown_steps', 1))
    gate_proposal_gap_min_deg = float(ckpt.get('gate_proposal_gap_min_deg', 20.0))
    rows = []
    summaries = {}
    split_names = ['smoke'] + (['smallval'] if args.run_smallval else [])
    for split_name in split_names:
        simulator_path = getattr(args, f'{split_name}_simulator_path', '') or default_strong_simulator_path(split_name, args.teacher_task_id)
        sim_payload = load_simulator(simulator_path)
        file_ids = list(sim_payload.get('val_file_ids', []))
        rl_rollout_dir = os.path.join(args.eval_root, split_name, 'rl_rollouts')
        fixed_rollout_dir = os.path.join(args.eval_root, split_name, 'fixed_yaw0_rollouts')
        teacher_rollout_dir = os.path.join(args.eval_root, split_name, 'teacher_rollouts')
        feat_cache_root = os.path.join(args.eval_root, split_name, '_feat_label_cache')
        rl_stats = rollout_model_on_files(
            sim_payload,
            file_ids,
            model,
            scaler,
            action_values_deg,
            rollout_dir=rl_rollout_dir,
            gate_threshold=gate_threshold,
            cooldown_steps=cooldown_steps,
            gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
            device=device,
        )
        from task800_pipeline import write_fixed_rollout_csv
        fixed_stats = write_fixed_rollout_csv(
            sim_payload,
            file_ids,
            fixed_rollout_dir,
            action_values_deg,
            action_mode='absolute',
            yaw_deg=0.0,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
        )
        teacher_stats = write_teacher_rollout_csv(sim_payload, file_ids, teacher_rollout_dir)
        rl_induced = evaluate_induced_seld_local(
            rollout_dir=rl_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag='task850_{}'.format(split_name),
            oracle_suffix_tag='task850_rl_{}'.format(split_name),
            induced_output_dir=os.path.join(args.eval_root, split_name, 'rl_induced'),
            feat_label_root=feat_cache_root,
        )
        fixed_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag='task850_{}'.format(split_name),
            oracle_suffix_tag='task850_fixed_{}'.format(split_name),
            induced_output_dir=os.path.join(args.eval_root, split_name, 'fixed_induced'),
            feat_label_root=feat_cache_root,
        )
        teacher_induced = evaluate_induced_seld_local(
            rollout_dir=teacher_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag='task850_{}'.format(split_name),
            oracle_suffix_tag='task850_teacher_{}'.format(split_name),
            induced_output_dir=os.path.join(args.eval_root, split_name, 'teacher_induced'),
            feat_label_root=feat_cache_root,
        )
        refs = task800_default_paths(split_name, args.teacher_task_id)
        task640_ref = read_ref_summary(refs['task640v2_ref'])
        task702_ref = read_ref_summary(refs['task702_ref'])
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        row = {
            'split': split_name,
            'rl_seld': float(rl_induced['SELD']),
            'fixed_yaw0_seld': float(fixed_induced['SELD']),
            'teacher_schedule_seld': float(teacher_induced['SELD']),
            'gap_vs_fixed_yaw0': float(rl_induced['SELD'] - fixed_induced['SELD']),
            'gap_vs_teacher_schedule': float(rl_induced['SELD'] - teacher_induced['SELD']),
            'task640v2_both_seld': task640_seld,
            'gap_vs_task640v2_both': None if task640_seld is None else float(rl_induced['SELD'] - task640_seld),
            'task702_best_seld': task702_seld,
            'gap_vs_task702_best': None if task702_seld is None else float(rl_induced['SELD'] - task702_seld),
            'hold_ratio': float(rl_stats['hold_ratio']),
            'update_rate': float(rl_stats['update_rate']),
            'switch_rate': float(rl_stats['switch_rate']),
            'avg_yaw_change_deg': float(rl_stats['avg_yaw_change_deg']),
            'rl_oracle_alignment': float(rl_stats['mean_oracle_alignment']),
            'rl_target_yaw_mae_deg': float(rl_stats['mean_target_yaw_mae_deg']),
            'rl_static_advantage': float(rl_stats['mean_static_advantage']),
            'fixed_oracle_alignment': float(fixed_stats.get('mean_oracle_alignment', 0.0)),
            'teacher_oracle_alignment': float(teacher_stats.get('mean_oracle_alignment', 0.0)),
            'dominant_first_three_prefix': rl_stats.get('dominant_first_three_prefix'),
            'dominant_first_three_prefix_rate': float(rl_stats.get('dominant_first_three_prefix_rate', 0.0)),
            'action_histogram': rl_stats['action_histogram'],
        }
        rows.append(row)
        summaries[split_name] = {
            'rl_induced': rl_induced,
            'fixed_induced': fixed_induced,
            'teacher_induced': teacher_induced,
            'rl_rollout_stats': rl_stats,
            'fixed_rollout_stats': fixed_stats,
            'teacher_rollout_stats': teacher_stats,
            'task640v2_ref': task640_ref,
            'task702_ref': task702_ref,
            'comparison_row': row,
        }
    summary = {
        'checkpoint_path': args.checkpoint_path,
        'comparison_rows': rows,
        'summaries': summaries,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.summary_md:
        write_summary_md(args.summary_md, summary)
    if args.results_csv:
        ensure_dir(os.path.dirname(args.results_csv))
        with open(args.results_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['split'])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    print(json.dumps({'summary_json': args.summary_json, 'splits': split_names, 'rows': len(rows)}, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description='Task850 two-stage gate+selector policy pipeline')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_build = sub.add_parser('build-dataset')
    p_build.add_argument('--simulator-path', required=True)
    p_build.add_argument('--output-path', required=True)
    p_build.add_argument('--summary-json', default='')
    p_build.add_argument('--dual-teacher-path', default='')
    p_build.add_argument('--seq-len', type=int, default=32)
    p_build.add_argument('--stride', type=int, default=8)
    p_build.add_argument('--initial-yaw-choices-deg', type=str, default='-90,0,90')
    p_build.add_argument('--target-horizon-steps', type=int, default=3)
    p_build.add_argument('--target-horizon-decay', type=float, default=0.7)
    p_build.add_argument('--gate-adv-min', type=float, default=0.08)
    p_build.add_argument('--gate-proposal-gap-min-deg', type=float, default=20.0)
    p_build.add_argument('--selector-non-silence-weight', type=float, default=1.0)
    p_build.add_argument('--selector-gate-positive-weight', type=float, default=1.0)
    p_build.add_argument('--selector-non-gate-weight', type=float, default=0.25)

    p_train = sub.add_parser('train')
    p_train.add_argument('--dataset-path', required=True)
    p_train.add_argument('--simulator-path', required=True)
    p_train.add_argument('--teacher-task-id', default='612')
    p_train.add_argument('--evaluator-job-id', default='oracle612')
    p_train.add_argument('--device', default='auto')
    p_train.add_argument('--batch-size', type=int, default=16)
    p_train.add_argument('--hidden-dim', type=int, default=128)
    p_train.add_argument('--num-layers', type=int, default=1)
    p_train.add_argument('--dropout', type=float, default=0.1)
    p_train.add_argument('--lr', type=float, default=1e-3)
    p_train.add_argument('--weight-decay', type=float, default=1e-4)
    p_train.add_argument('--max-epochs', type=int, default=20)
    p_train.add_argument('--grad-clip', type=float, default=1.0)
    p_train.add_argument('--gate-loss-weight', type=float, default=1.0)
    p_train.add_argument('--selector-loss-weight', type=float, default=1.0)
    p_train.add_argument('--selector-hard-loss-weight', type=float, default=1.0)
    p_train.add_argument('--selector-soft-loss-weight', type=float, default=1.0)
    p_train.add_argument('--selector-soft-temperature', type=float, default=1.0)
    p_train.add_argument('--gate-focal-gamma', type=float, default=1.0)
    p_train.add_argument('--gate-threshold', type=float, default=0.5)
    p_train.add_argument('--gate-threshold-values', type=str, default='0.05,0.1,0.15,0.2,0.3,0.4,0.5')
    p_train.add_argument('--cooldown-steps', type=int, default=1)
    p_train.add_argument('--gate-proposal-gap-min-deg', type=float, default=20.0)
    p_train.add_argument('--selector-pretrain-epochs', type=int, default=3)
    p_train.add_argument('--initial-yaw-mode', type=str, default='random')
    p_train.add_argument('--initial-yaw-choices-deg', type=str, default='-90,0,90')
    p_train.add_argument('--checkpoint-path', required=True)
    p_train.add_argument('--summary-json', required=True)
    p_train.add_argument('--summary-md', default='')
    p_train.add_argument('--train-csv', default='')
    p_train.add_argument('--seed', type=int, default=7)

    p_eval = sub.add_parser('eval')
    p_eval.add_argument('--checkpoint-path', required=True)
    p_eval.add_argument('--teacher-task-id', default='612')
    p_eval.add_argument('--evaluator-job-id', default='oracle612')
    p_eval.add_argument('--device', default='auto')
    p_eval.add_argument('--eval-root', required=True)
    p_eval.add_argument('--summary-json', required=True)
    p_eval.add_argument('--summary-md', default='')
    p_eval.add_argument('--results-csv', default='')
    p_eval.add_argument('--run-smallval', action='store_true')
    p_eval.add_argument('--smallval-simulator-path', default='')
    p_eval.add_argument('--smoke-simulator-path', default='')
    p_eval.add_argument('--seed', type=int, default=7)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == 'build-dataset':
        build_dataset_cmd(args)
    elif args.cmd == 'train':
        train_cmd(args)
    elif args.cmd == 'eval':
        eval_cmd(args)
    else:
        raise ValueError('unsupported cmd {}'.format(args.cmd))


if __name__ == '__main__':
    main()
