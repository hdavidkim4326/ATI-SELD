import math
from collections import Counter

import numpy as np
import torch

from task800_pipeline import angular_distance_rad
from task850_features import (
    build_step_feature,
    feature_name_list,
    selector_action_index_from_yaw_rad,
    selector_action_values_from_sim_meta,
    standardize_feature_matrix,
)


def yaw_alignment_score(yaw_a_rad, yaw_b_rad):
    return float(1.0 - (angular_distance_rad(float(yaw_a_rad), float(yaw_b_rad)) / math.pi))


def future_step_weight(file_payload, seg_idx, step_offset, horizon_decay=0.7, gain_weight=1.0, margin_weight=1.0):
    idx = min(int(seg_idx + step_offset), int(np.asarray(file_payload['segment_idx'], dtype=np.int64).shape[0]) - 1)
    duration = float(np.asarray(file_payload['duration_frames'], dtype=np.float32)[idx])
    best_gain = float(np.asarray(file_payload['task640_best_gain'], dtype=np.float32)[idx].max())
    margin = 0.0
    if 'teacher_loss_margin' in file_payload:
        margin = float(np.asarray(file_payload['teacher_loss_margin'], dtype=np.float32)[idx])
    base = float(horizon_decay) ** float(step_offset)
    return max(duration, 1.0) * base * (1.0 + float(gain_weight) * max(best_gain, 0.0)) * (1.0 + float(margin_weight) * max(margin, 0.0))


def compute_smoothed_selector_target(
    file_payload,
    seg_idx,
    action_values_deg,
    horizon_steps=3,
    horizon_decay=0.7,
    gain_weight=1.0,
    margin_weight=1.0,
):
    seg_idx = int(seg_idx)
    teacher_yaws = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
    action_values_deg = tuple(float(v) for v in action_values_deg)
    action_values_rad = np.asarray([math.radians(v) for v in action_values_deg], dtype=np.float32)
    scores = np.zeros((len(action_values_rad),), dtype=np.float32)
    for step_offset in range(int(horizon_steps) + 1):
        idx = min(seg_idx + step_offset, int(teacher_yaws.shape[0]) - 1)
        teacher_yaw = float(teacher_yaws[idx])
        weight = future_step_weight(
            file_payload,
            seg_idx,
            step_offset,
            horizon_decay=horizon_decay,
            gain_weight=gain_weight,
            margin_weight=margin_weight,
        )
        scores += np.asarray([weight * yaw_alignment_score(candidate, teacher_yaw) for candidate in action_values_rad], dtype=np.float32)
    best_idx = int(np.argmax(scores))
    sorted_scores = np.sort(scores)[::-1]
    second_score = float(sorted_scores[1]) if sorted_scores.shape[0] > 1 else float(sorted_scores[0])
    return {
        'selector_target_idx': int(best_idx),
        'selector_target_yaw_rad': float(action_values_rad[best_idx]),
        'selector_target_yaw_deg': float(action_values_deg[best_idx]),
        'selector_target_score': float(scores[best_idx]),
        'selector_target_margin': float(scores[best_idx] - second_score),
        'selector_scores': scores.astype(np.float32),
    }


def compute_gate_label(
    file_payload,
    seg_idx,
    current_yaw_rad,
    proposal_yaw_rad,
    lookahead_steps=3,
    lookahead_decay=0.7,
    gate_adv_min=0.08,
    gate_proposal_gap_min_deg=20.0,
):
    seg_idx = int(seg_idx)
    teacher_yaws = np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)
    silence_hold_arr = np.asarray(file_payload.get('teacher_is_silence_hold', np.zeros((teacher_yaws.shape[0],), dtype=np.int64)), dtype=np.int64)
    proposal_gap_deg = abs(math.degrees(angular_distance_rad(float(current_yaw_rad), float(proposal_yaw_rad))))
    hold_score = 0.0
    switch_score = 0.0
    weight_sum = 0.0
    for step_offset in range(int(lookahead_steps) + 1):
        idx = min(seg_idx + step_offset, int(teacher_yaws.shape[0]) - 1)
        teacher_yaw = float(teacher_yaws[idx])
        weight = float(lookahead_decay) ** float(step_offset)
        hold_score += weight * yaw_alignment_score(current_yaw_rad, teacher_yaw)
        switch_score += weight * yaw_alignment_score(proposal_yaw_rad, teacher_yaw)
        weight_sum += weight
    weight_sum = max(weight_sum, 1e-6)
    hold_score /= weight_sum
    switch_score /= weight_sum
    advantage = float(switch_score - hold_score)
    silence_hold = int(silence_hold_arr[seg_idx])
    gate = int((silence_hold == 0) and (proposal_gap_deg >= float(gate_proposal_gap_min_deg)) and (advantage >= float(gate_adv_min)))
    return gate, {
        'gate_advantage': float(advantage),
        'gate_hold_score': float(hold_score),
        'gate_switch_score': float(switch_score),
        'proposal_gap_deg': float(proposal_gap_deg),
        'teacher_is_silence_hold': int(silence_hold),
    }


def build_teacher_forced_file_sequence(
    file_id,
    file_payload,
    action_values_deg,
    initial_yaw_deg=0.0,
    target_horizon_steps=3,
    target_horizon_decay=0.7,
    gate_adv_min=0.08,
    gate_proposal_gap_min_deg=20.0,
    selector_non_silence_weight=1.0,
):
    num_segments = int(np.asarray(file_payload['segment_idx'], dtype=np.int64).shape[0])
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_gate_flag = 0.0
    features = []
    gate_targets = []
    selector_targets = []
    selector_weight = []
    current_yaws = []
    teacher_yaws = []
    selector_target_yaws = []
    gate_advantages = []
    proposal_gap_deg = []
    selector_target_margin = []
    silence_hold_vals = []
    for seg_idx in range(num_segments):
        feat, _ = build_step_feature(file_payload, seg_idx, current_yaw, prev_gate_flag=prev_gate_flag)
        target = compute_smoothed_selector_target(
            file_payload,
            seg_idx,
            action_values_deg=action_values_deg,
            horizon_steps=target_horizon_steps,
            horizon_decay=target_horizon_decay,
        )
        gate, gate_meta = compute_gate_label(
            file_payload,
            seg_idx,
            current_yaw_rad=current_yaw,
            proposal_yaw_rad=target['selector_target_yaw_rad'],
            lookahead_steps=target_horizon_steps,
            lookahead_decay=target_horizon_decay,
            gate_adv_min=gate_adv_min,
            gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
        )
        teacher_yaw = float(np.asarray(file_payload['teacher_yaw_rad'], dtype=np.float32)[seg_idx])
        silence_hold = int(gate_meta['teacher_is_silence_hold'])
        sel_weight = 0.0 if silence_hold else float(selector_non_silence_weight)
        features.append(feat)
        gate_targets.append(int(gate))
        selector_targets.append(int(target['selector_target_idx']))
        selector_weight.append(float(sel_weight))
        current_yaws.append(float(current_yaw))
        teacher_yaws.append(float(teacher_yaw))
        selector_target_yaws.append(float(target['selector_target_yaw_rad']))
        gate_advantages.append(float(gate_meta['gate_advantage']))
        proposal_gap_deg.append(float(gate_meta['proposal_gap_deg']))
        selector_target_margin.append(float(target['selector_target_margin']))
        silence_hold_vals.append(int(silence_hold))
        if gate:
            current_yaw = float(target['selector_target_yaw_rad'])
        prev_gate_flag = float(gate)
    return {
        'file_id': str(file_id),
        'split': str(file_payload['split']),
        'initial_yaw_deg': float(initial_yaw_deg),
        'features': np.asarray(features, dtype=np.float32),
        'gate_targets': np.asarray(gate_targets, dtype=np.float32),
        'selector_targets': np.asarray(selector_targets, dtype=np.int64),
        'selector_weight': np.asarray(selector_weight, dtype=np.float32),
        'current_yaw_rad': np.asarray(current_yaws, dtype=np.float32),
        'teacher_yaw_rad': np.asarray(teacher_yaws, dtype=np.float32),
        'selector_target_yaw_rad': np.asarray(selector_target_yaws, dtype=np.float32),
        'gate_advantage': np.asarray(gate_advantages, dtype=np.float32),
        'proposal_gap_deg': np.asarray(proposal_gap_deg, dtype=np.float32),
        'selector_target_margin': np.asarray(selector_target_margin, dtype=np.float32),
        'silence_hold': np.asarray(silence_hold_vals, dtype=np.int64),
    }


def load_dual_teacher_payload(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def build_distilled_file_sequence(
    file_id,
    sim_file_payload,
    teacher_file_payload,
    action_values_deg,
    initial_yaw_deg=0.0,
    selector_gate_positive_weight=1.0,
    selector_non_gate_weight=0.25,
):
    num_segments = int(np.asarray(sim_file_payload['segment_idx'], dtype=np.int64).shape[0])
    current_yaw = math.radians(float(initial_yaw_deg))
    prev_gate_flag = 0.0
    features = []
    gate_targets = []
    selector_targets = []
    selector_soft_target = []
    selector_weight = []
    current_yaws = []
    teacher_yaws = []
    selector_target_yaws = []
    gate_advantages = []
    proposal_gap_deg = []
    selector_target_margin = []
    silence_hold_vals = []

    teacher_yaw_seq = np.asarray(teacher_file_payload['teacher_yaw_rad'], dtype=np.float32)
    silence_hold_seq = np.asarray(teacher_file_payload['teacher_is_silence_hold'], dtype=np.int64)
    gate_label_arr = np.asarray(teacher_file_payload['gate_label'], dtype=np.int64)
    gate_gain_arr = np.asarray(teacher_file_payload['gate_best_switch_gain'], dtype=np.float32)
    selector_soft_arr = np.asarray(teacher_file_payload['selector_soft_target'], dtype=np.float32)
    selector_top1_idx_arr = np.asarray(teacher_file_payload['selector_top1_nonhold_idx'], dtype=np.int64)
    selector_top1_yaw_arr = np.asarray(teacher_file_payload['selector_top1_yaw_rad'], dtype=np.float32)
    selector_top1_margin_arr = np.asarray(teacher_file_payload['selector_top1_margin'], dtype=np.float32)

    for seg_idx in range(num_segments):
        feat, aux = build_step_feature(sim_file_payload, seg_idx, current_yaw, prev_gate_flag=prev_gate_flag)
        prev_idx = int(aux['prev_idx'])
        gate = int(gate_label_arr[seg_idx, prev_idx])
        silence_hold = int(silence_hold_seq[seg_idx])
        soft_target = np.asarray(selector_soft_arr[seg_idx, prev_idx], dtype=np.float32)
        soft_sum = float(np.sum(soft_target))
        if soft_sum > 0.0:
            soft_target = soft_target / soft_sum
        else:
            soft_target = np.full((len(action_values_deg),), 1.0 / max(len(action_values_deg), 1), dtype=np.float32)
        target_idx = int(selector_top1_idx_arr[seg_idx, prev_idx])
        target_yaw = float(selector_top1_yaw_arr[seg_idx, prev_idx])
        target_margin = float(selector_top1_margin_arr[seg_idx, prev_idx])
        gap_deg = abs(math.degrees(angular_distance_rad(float(current_yaw), float(target_yaw))))
        gate_gain = float(gate_gain_arr[seg_idx, prev_idx])
        if silence_hold:
            sel_weight = 0.0
        elif gate:
            sel_weight = float(selector_gate_positive_weight)
        else:
            # Keep a weak selector signal even on hold states so the selector
            # sees the teacher utility landscape instead of only sparse switch steps.
            sel_weight = float(selector_non_gate_weight) * (1.0 + max(gate_gain, 0.0))
        features.append(feat)
        gate_targets.append(float(gate))
        selector_targets.append(int(target_idx))
        selector_soft_target.append(soft_target.astype(np.float32, copy=False))
        selector_weight.append(float(sel_weight))
        current_yaws.append(float(current_yaw))
        teacher_yaws.append(float(teacher_yaw_seq[seg_idx]))
        selector_target_yaws.append(float(target_yaw))
        gate_advantages.append(float(gate_gain))
        proposal_gap_deg.append(float(gap_deg))
        selector_target_margin.append(float(target_margin))
        silence_hold_vals.append(int(silence_hold))
        if gate:
            current_yaw = float(target_yaw)
        prev_gate_flag = float(gate)

    return {
        'file_id': str(file_id),
        'split': str(sim_file_payload['split']),
        'initial_yaw_deg': float(initial_yaw_deg),
        'features': np.asarray(features, dtype=np.float32),
        'gate_targets': np.asarray(gate_targets, dtype=np.float32),
        'selector_targets': np.asarray(selector_targets, dtype=np.int64),
        'selector_soft_target': np.asarray(selector_soft_target, dtype=np.float32),
        'selector_weight': np.asarray(selector_weight, dtype=np.float32),
        'current_yaw_rad': np.asarray(current_yaws, dtype=np.float32),
        'teacher_yaw_rad': np.asarray(teacher_yaws, dtype=np.float32),
        'selector_target_yaw_rad': np.asarray(selector_target_yaws, dtype=np.float32),
        'gate_advantage': np.asarray(gate_advantages, dtype=np.float32),
        'proposal_gap_deg': np.asarray(proposal_gap_deg, dtype=np.float32),
        'selector_target_margin': np.asarray(selector_target_margin, dtype=np.float32),
        'silence_hold': np.asarray(silence_hold_vals, dtype=np.int64),
    }


def compute_feature_scaler(sequence_records):
    mats = [np.asarray(rec['features'], dtype=np.float32) for rec in sequence_records if np.asarray(rec['features']).size]
    if not mats:
        raise RuntimeError('no training features available to compute scaler')
    mat = np.concatenate(mats, axis=0)
    return {
        'mean': np.asarray(np.mean(mat, axis=0), dtype=np.float32),
        'std': np.asarray(np.std(mat, axis=0), dtype=np.float32),
    }


def apply_scaler_to_sequences(sequence_records, mean, std):
    out = []
    for rec in sequence_records:
        cloned = dict(rec)
        cloned['features'] = standardize_feature_matrix(rec['features'], mean, std)
        out.append(cloned)
    return out


def sequence_to_windows(sequence_record, seq_len=32, stride=8):
    seq_len = int(seq_len)
    stride = int(stride)
    feats = np.asarray(sequence_record['features'], dtype=np.float32)
    gate_targets = np.asarray(sequence_record['gate_targets'], dtype=np.float32)
    selector_targets = np.asarray(sequence_record['selector_targets'], dtype=np.int64)
    total = int(feats.shape[0])
    selector_soft_target = np.asarray(
        sequence_record.get(
            'selector_soft_target',
            np.eye(int(np.max(selector_targets)) + 1 if selector_targets.size else 1, dtype=np.float32)[selector_targets] if selector_targets.size else np.zeros((total, 1), dtype=np.float32),
        ),
        dtype=np.float32,
    )
    selector_weight = np.asarray(sequence_record['selector_weight'], dtype=np.float32)
    current_yaw = np.asarray(sequence_record['current_yaw_rad'], dtype=np.float32)
    teacher_yaw = np.asarray(sequence_record['teacher_yaw_rad'], dtype=np.float32)
    windows = []
    for start in range(0, total, stride):
        end = min(start + seq_len, total)
        win_len = end - start
        if win_len <= 0:
            continue
        feat_dim = int(feats.shape[1])
        feat_pad = np.zeros((seq_len, feat_dim), dtype=np.float32)
        gate_pad = np.zeros((seq_len,), dtype=np.float32)
        selector_pad = np.zeros((seq_len,), dtype=np.int64)
        selector_soft_pad = np.zeros((seq_len, int(selector_soft_target.shape[1])), dtype=np.float32)
        selector_weight_pad = np.zeros((seq_len,), dtype=np.float32)
        valid_mask = np.zeros((seq_len,), dtype=np.float32)
        feat_pad[:win_len] = feats[start:end]
        gate_pad[:win_len] = gate_targets[start:end]
        selector_pad[:win_len] = selector_targets[start:end]
        selector_soft_pad[:win_len] = selector_soft_target[start:end]
        selector_weight_pad[:win_len] = selector_weight[start:end]
        valid_mask[:win_len] = 1.0
        windows.append({
            'file_id': sequence_record['file_id'],
            'split': sequence_record['split'],
            'initial_yaw_deg': float(sequence_record['initial_yaw_deg']),
            'start_idx': int(start),
            'end_idx': int(end),
            'features': feat_pad,
            'gate_targets': gate_pad,
            'selector_targets': selector_pad,
            'selector_soft_target': selector_soft_pad,
            'selector_weight': selector_weight_pad,
            'valid_mask': valid_mask,
            'current_yaw_rad': np.pad(current_yaw[start:end], (0, seq_len - win_len)),
            'teacher_yaw_rad': np.pad(teacher_yaw[start:end], (0, seq_len - win_len)),
        })
        if end >= total:
            break
    return windows


def summarize_sequence_records(sequence_records):
    gate_vals = np.concatenate([np.asarray(rec['gate_targets'], dtype=np.float32) for rec in sequence_records], axis=0) if sequence_records else np.zeros((0,), dtype=np.float32)
    selector_weight = np.concatenate([np.asarray(rec['selector_weight'], dtype=np.float32) for rec in sequence_records], axis=0) if sequence_records else np.zeros((0,), dtype=np.float32)
    gate_adv = np.concatenate([np.asarray(rec['gate_advantage'], dtype=np.float32) for rec in sequence_records], axis=0) if sequence_records else np.zeros((0,), dtype=np.float32)
    proposal_gap = np.concatenate([np.asarray(rec['proposal_gap_deg'], dtype=np.float32) for rec in sequence_records], axis=0) if sequence_records else np.zeros((0,), dtype=np.float32)
    selector_margin = np.concatenate([np.asarray(rec['selector_target_margin'], dtype=np.float32) for rec in sequence_records], axis=0) if sequence_records else np.zeros((0,), dtype=np.float32)
    initial_hist = Counter('{:.6f}'.format(float(rec['initial_yaw_deg'])) for rec in sequence_records)
    return {
        'num_sequences': int(len(sequence_records)),
        'gate_positive_rate': float(np.mean(gate_vals)) if gate_vals.size else 0.0,
        'selector_positive_rate': float(np.mean(selector_weight > 0.0)) if selector_weight.size else 0.0,
        'selector_weight_mean': float(np.mean(selector_weight)) if selector_weight.size else 0.0,
        'gate_advantage_mean': float(np.mean(gate_adv)) if gate_adv.size else 0.0,
        'proposal_gap_deg_mean': float(np.mean(proposal_gap)) if proposal_gap.size else 0.0,
        'selector_target_margin_mean': float(np.mean(selector_margin)) if selector_margin.size else 0.0,
        'initial_yaw_hist': {str(k): int(v) for k, v in sorted(initial_hist.items())},
    }


def build_dataset_from_simulator(
    sim_payload,
    seq_len=32,
    stride=8,
    initial_yaw_choices_deg=(-90.0, 0.0, 90.0),
    target_horizon_steps=3,
    target_horizon_decay=0.7,
    gate_adv_min=0.08,
    gate_proposal_gap_min_deg=20.0,
    selector_non_silence_weight=1.0,
):
    action_values_deg = selector_action_values_from_sim_meta(sim_payload['meta'])
    train_sequences = []
    val_sequences = []
    feature_names = None
    for split_name, file_ids, sink in [
        ('train', sim_payload.get('train_file_ids', []), train_sequences),
        ('val', sim_payload.get('val_file_ids', []), val_sequences),
    ]:
        for file_id in file_ids:
            file_payload = sim_payload['files'][file_id]
            for initial_yaw_deg in list(initial_yaw_choices_deg):
                seq = build_teacher_forced_file_sequence(
                    file_id,
                    file_payload,
                    action_values_deg=action_values_deg,
                    initial_yaw_deg=float(initial_yaw_deg),
                    target_horizon_steps=int(target_horizon_steps),
                    target_horizon_decay=float(target_horizon_decay),
                    gate_adv_min=float(gate_adv_min),
                    gate_proposal_gap_min_deg=float(gate_proposal_gap_min_deg),
                    selector_non_silence_weight=float(selector_non_silence_weight),
                )
                if feature_names is None:
                    feature_names = feature_name_list(int(seq['features'].shape[1] - 8 - 17), 8)
                sink.append(seq)

    scaler = compute_feature_scaler(train_sequences)
    train_sequences = apply_scaler_to_sequences(train_sequences, scaler['mean'], scaler['std'])
    val_sequences = apply_scaler_to_sequences(val_sequences, scaler['mean'], scaler['std'])
    train_windows = []
    val_windows = []
    for seq in train_sequences:
        train_windows.extend(sequence_to_windows(seq, seq_len=seq_len, stride=stride))
    for seq in val_sequences:
        val_windows.extend(sequence_to_windows(seq, seq_len=seq_len, stride=stride))

    payload = {
        'meta': {
            'seq_len': int(seq_len),
            'stride': int(stride),
            'input_dim': int(train_sequences[0]['features'].shape[1] if train_sequences else val_sequences[0]['features'].shape[1]),
            'selector_action_values_deg': list(action_values_deg),
            'initial_yaw_choices_deg': [float(v) for v in initial_yaw_choices_deg],
            'target_horizon_steps': int(target_horizon_steps),
            'target_horizon_decay': float(target_horizon_decay),
            'gate_adv_min': float(gate_adv_min),
            'gate_proposal_gap_min_deg': float(gate_proposal_gap_min_deg),
            'selector_non_silence_weight': float(selector_non_silence_weight),
            'feature_names': list(feature_names or []),
            'teacher_source': sim_payload.get('teacher_source', sim_payload.get('meta', {}).get('teacher_source', 'unknown')),
            'strong_teacher_yaw_deg': list(sim_payload.get('strong_teacher_yaw_deg', sim_payload.get('meta', {}).get('strong_teacher_yaw_deg', []))),
            'simulator_teacher_task_id': str(sim_payload.get('teacher_task_id', '612')),
            'simulator_meta': dict(sim_payload.get('meta', {})),
            'train_file_ids': list(sim_payload.get('train_file_ids', [])),
            'val_file_ids': list(sim_payload.get('val_file_ids', [])),
        },
        'scaler': {
            'mean': scaler['mean'],
            'std': scaler['std'],
        },
        'train_windows': train_windows,
        'val_windows': val_windows,
        'train_sequences_summary': summarize_sequence_records(train_sequences),
        'val_sequences_summary': summarize_sequence_records(val_sequences),
    }
    return payload


def build_dataset_from_dual_teacher(
    sim_payload,
    teacher_payload,
    seq_len=32,
    stride=8,
    initial_yaw_choices_deg=(-90.0, 0.0, 90.0),
    selector_gate_positive_weight=1.0,
    selector_non_gate_weight=0.25,
):
    action_values_deg = tuple(float(v) for v in teacher_payload.get('selector_action_yaw_deg_nonhold', selector_action_values_from_sim_meta(sim_payload['meta'])))
    teacher_files = teacher_payload['files']
    train_sequences = []
    val_sequences = []
    feature_names = None

    for split_name, file_ids, sink in [
        ('train', sim_payload.get('train_file_ids', []), train_sequences),
        ('val', sim_payload.get('val_file_ids', []), val_sequences),
    ]:
        for file_id in file_ids:
            if file_id not in teacher_files:
                continue
            sim_file_payload = sim_payload['files'][file_id]
            teacher_file_payload = teacher_files[file_id]
            for initial_yaw_deg in list(initial_yaw_choices_deg):
                seq = build_distilled_file_sequence(
                    file_id,
                    sim_file_payload,
                    teacher_file_payload,
                    action_values_deg=action_values_deg,
                    initial_yaw_deg=float(initial_yaw_deg),
                    selector_gate_positive_weight=float(selector_gate_positive_weight),
                    selector_non_gate_weight=float(selector_non_gate_weight),
                )
                if feature_names is None:
                    feature_names = feature_name_list(int(seq['features'].shape[1] - 8 - 17), 8)
                sink.append(seq)

    scaler = compute_feature_scaler(train_sequences)
    train_sequences = apply_scaler_to_sequences(train_sequences, scaler['mean'], scaler['std'])
    val_sequences = apply_scaler_to_sequences(val_sequences, scaler['mean'], scaler['std'])
    train_windows = []
    val_windows = []
    for seq in train_sequences:
        train_windows.extend(sequence_to_windows(seq, seq_len=seq_len, stride=stride))
    for seq in val_sequences:
        val_windows.extend(sequence_to_windows(seq, seq_len=seq_len, stride=stride))

    payload = {
        'meta': {
            'dataset_mode': 'dual_teacher_distill',
            'seq_len': int(seq_len),
            'stride': int(stride),
            'input_dim': int(train_sequences[0]['features'].shape[1] if train_sequences else val_sequences[0]['features'].shape[1]),
            'selector_action_values_deg': list(action_values_deg),
            'initial_yaw_choices_deg': [float(v) for v in initial_yaw_choices_deg],
            'selector_gate_positive_weight': float(selector_gate_positive_weight),
            'selector_non_gate_weight': float(selector_non_gate_weight),
            'feature_names': list(feature_names or []),
            'teacher_source': teacher_payload.get('teacher_source', 'dual_teacher'),
            'simulator_teacher_task_id': str(sim_payload.get('teacher_task_id', '612')),
            'simulator_meta': dict(sim_payload.get('meta', {})),
            'train_file_ids': list(sim_payload.get('train_file_ids', [])),
            'val_file_ids': list(sim_payload.get('val_file_ids', [])),
            'dual_teacher_path': teacher_payload.get('task', 'task850_dual_oracle_teacher'),
        },
        'scaler': {
            'mean': scaler['mean'],
            'std': scaler['std'],
        },
        'train_windows': train_windows,
        'val_windows': val_windows,
        'train_sequences_summary': summarize_sequence_records(train_sequences),
        'val_sequences_summary': summarize_sequence_records(val_sequences),
    }
    return payload


def save_dataset_payload(path, payload):
    torch.save(payload, path)
