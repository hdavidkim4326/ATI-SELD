import argparse
import csv
import json
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from build_task63_dataset import pick_device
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
    parse_initial_yaw_choices_deg,
    read_ref_summary,
    resolve_initial_yaw_for_eval,
    set_seed,
    wrap_angle_rad,
    write_fixed_rollout_csv,
    yaw_deg_to_bin,
)
from task850_features import (
    build_step_feature,
    selector_action_label,
    standardize_feature_matrix,
)
from task851_selector_dataset import (
    build_selector_dataset_from_dual_teacher,
    save_selector_dataset_payload,
)
from task851_selector_model import Task851SelectorModel


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def default_strong_simulator_path(run_mode="smallval", teacher_task_id="612"):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        repo_root,
        f"results_l2/task650_simulator/task650_{run_mode}_t{teacher_task_id}_strongabs/simulator.pt",
    )


def default_dual_teacher_path(run_mode="smallval", teacher_task_id="612"):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        repo_root,
        f"results_l2/task850_dual_teacher/task850_{run_mode}_dual_oracle_t{teacher_task_id}/teacher.pt",
    )


def parse_split_list(text, default="smallval"):
    raw = str(text or default).strip()
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(part)
    if not values:
        values = [default]
    out = []
    seen = set()
    for split in values:
        if split in seen:
            continue
        seen.add(split)
        out.append(split)
    return out


def load_selector_dataset_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_dual_teacher_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Task851SelectorDataset(Dataset):
    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            "features": torch.from_numpy(np.asarray(sample["features"], dtype=np.float32)),
            "selector_target": torch.tensor(int(sample["selector_target"]), dtype=torch.long),
            "selector_soft_target": torch.from_numpy(np.asarray(sample["selector_soft_target"], dtype=np.float32)),
            "selector_weight": torch.tensor(float(sample["selector_weight"]), dtype=torch.float32),
            "selector_target_yaw_rad": torch.tensor(float(sample["selector_target_yaw_rad"]), dtype=torch.float32),
        }


def compute_class_weight_tensor(samples, action_dim, gamma=0.5):
    gamma = float(gamma)
    if gamma <= 0.0:
        return None
    hist = Counter(int(sample["selector_target"]) for sample in samples)
    counts = np.asarray([max(hist.get(idx, 0), 1) for idx in range(int(action_dim))], dtype=np.float32)
    mean_count = float(np.mean(counts))
    weights = np.power(np.clip(mean_count / counts, 1e-6, None), gamma)
    weights = weights / np.clip(np.mean(weights), 1e-6, None)
    return torch.tensor(weights, dtype=torch.float32)


def weighted_selector_hard_ce(logits, targets, sample_weight, class_weight=None):
    loss = F.cross_entropy(logits, targets, reduction="none", weight=class_weight)
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(loss * sample_weight) / denom


def weighted_selector_soft_kl(logits, soft_targets, sample_weight, temperature=1.0):
    temp = max(float(temperature), 1e-6)
    log_prob = F.log_softmax(logits / temp, dim=-1)
    target_prob = torch.clamp(soft_targets, min=0.0)
    target_prob = target_prob / torch.clamp(target_prob.sum(dim=-1, keepdim=True), min=1e-6)
    kl = torch.sum(target_prob * (torch.log(torch.clamp(target_prob, min=1e-6)) - log_prob), dim=-1)
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(kl * sample_weight) / denom


def weighted_selector_angle_loss(model, logits, soft_targets, sample_weight):
    aux = model.expected_yaw_components(logits)
    pred_yaw = torch.atan2(aux["exp_sin"], aux["exp_cos"])
    target_prob = torch.clamp(soft_targets, min=0.0)
    target_prob = target_prob / torch.clamp(target_prob.sum(dim=-1, keepdim=True), min=1e-6)
    target_sin = torch.sum(target_prob * model.action_values_sin.view(1, -1), dim=-1)
    target_cos = torch.sum(target_prob * model.action_values_cos.view(1, -1), dim=-1)
    target_yaw = torch.atan2(target_sin, target_cos)
    loss = 1.0 - torch.cos(pred_yaw - target_yaw)
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(loss * sample_weight) / denom


def compute_selector_stats(pred_idx, target_idx, target_yaw_rad, action_values_deg):
    pred_idx = np.asarray(pred_idx, dtype=np.int64)
    target_idx = np.asarray(target_idx, dtype=np.int64)
    target_yaw_rad = np.asarray(target_yaw_rad, dtype=np.float32)
    if pred_idx.size == 0:
        return {
            "accuracy": 0.0,
            "yaw_mae_deg": 0.0,
            "count": 0,
        }
    pred_deg = np.asarray([float(action_values_deg[int(idx)]) for idx in pred_idx], dtype=np.float32)
    yaw_mae_deg = np.asarray(
        [
            abs(math.degrees(angular_distance_rad(math.radians(float(pred_deg_i)), float(target_yaw_i))))
            for pred_deg_i, target_yaw_i in zip(pred_deg, target_yaw_rad)
        ],
        dtype=np.float32,
    )
    return {
        "accuracy": float(np.mean(pred_idx == target_idx)),
        "yaw_mae_deg": float(np.mean(yaw_mae_deg)) if yaw_mae_deg.size else 0.0,
        "count": int(pred_idx.size),
    }


def evaluate_selector_teacher_forced(model, loader, action_values_deg, device="cpu"):
    model.eval()
    pred_idx_all = []
    target_idx_all = []
    target_yaw_all = []
    total_hard = 0.0
    total_soft = 0.0
    total_angle = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            target_idx = batch["selector_target"].to(device)
            soft_target = batch["selector_soft_target"].to(device)
            sample_weight = batch["selector_weight"].to(device)
            target_yaw_rad = batch["selector_target_yaw_rad"].to(device)
            out = model(x)
            logits = out["selector_logits"]
            hard_loss = weighted_selector_hard_ce(logits, target_idx, sample_weight)
            soft_loss = weighted_selector_soft_kl(logits, soft_target, sample_weight)
            angle_loss = weighted_selector_angle_loss(model, logits, soft_target, sample_weight)
            total_hard += float(hard_loss.detach().cpu().item())
            total_soft += float(soft_loss.detach().cpu().item())
            total_angle += float(angle_loss.detach().cpu().item())
            batches += 1
            pred_idx_all.append(torch.argmax(logits, dim=-1).detach().cpu().numpy())
            target_idx_all.append(target_idx.detach().cpu().numpy())
            target_yaw_all.append(target_yaw_rad.detach().cpu().numpy())
    stats = compute_selector_stats(
        np.concatenate(pred_idx_all, axis=0) if pred_idx_all else np.zeros((0,), dtype=np.int64),
        np.concatenate(target_idx_all, axis=0) if target_idx_all else np.zeros((0,), dtype=np.int64),
        np.concatenate(target_yaw_all, axis=0) if target_yaw_all else np.zeros((0,), dtype=np.float32),
        action_values_deg,
    )
    stats.update(
        {
            "hard_loss": float(total_hard / max(batches, 1)),
            "soft_loss": float(total_soft / max(batches, 1)),
            "angle_loss": float(total_angle / max(batches, 1)),
        }
    )
    return stats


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
            hold_flags.append(1 if str(label) == "hold" else 0)
        if len(labels) > 1:
            switch_flags.extend([1 if labels[i] != labels[i - 1] else 0 for i in range(1, len(labels))])
        prev = np.concatenate(
            (np.asarray([math.radians(float(initial_yaw_deg))], dtype=np.float32), yaw_schedule[:-1]),
            axis=0,
        )
        yaw_changes.extend(
            [
                abs(math.degrees(wrap_angle_rad(float(cur) - float(prev_yaw))))
                for cur, prev_yaw in zip(yaw_schedule, prev)
            ]
        )
        prefix = " ".join(labels[:3])
        prefixes[prefix] = int(prefixes.get(prefix, 0)) + 1
    dominant_prefix = None
    dominant_rate = 0.0
    if prefixes:
        dominant_prefix = max(prefixes.items(), key=lambda kv: kv[1])[0]
        dominant_rate = float(max(prefixes.values()) / max(len(action_label_sequences), 1))
    return {
        "action_histogram": dict(sorted(action_counts.items())),
        "hold_ratio": float(np.mean(hold_flags)) if hold_flags else 0.0,
        "update_rate": float(1.0 - np.mean(hold_flags)) if hold_flags else 0.0,
        "switch_rate": float(np.mean(switch_flags)) if switch_flags else 0.0,
        "avg_yaw_change_deg": float(np.mean(yaw_changes)) if yaw_changes else 0.0,
        "dominant_first_three_prefix": dominant_prefix,
        "dominant_first_three_prefix_rate": dominant_rate,
        "first_three_prefix_histogram": dict(sorted(prefixes.items())),
        "initial_yaw_hist": {
            str(k): int(v) for k, v in sorted(Counter("{:.6f}".format(v) for v in initial_yaw_degs).items())
        },
    }


def oracle_alignment_score(yaw_rad, target_yaw_rad):
    return float(1.0 - (angular_distance_rad(float(yaw_rad), float(target_yaw_rad)) / math.pi))


def compute_rollout_teacher_metrics(file_payload, yaw_schedule_rad, action_values_deg):
    teacher_yaw = np.asarray(file_payload["teacher_yaw_rad"], dtype=np.float32)
    duration = np.asarray(file_payload["duration_frames"], dtype=np.float32)
    weight_sum = float(np.clip(np.sum(duration), EPS, None))
    policy_align = float(
        np.sum(
            duration
            * np.asarray([oracle_alignment_score(y, t) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)
        )
        / weight_sum
    )
    mae_deg = float(
        np.sum(
            duration
            * np.asarray(
                [abs(math.degrees(angular_distance_rad(y, t))) for y, t in zip(yaw_schedule_rad, teacher_yaw)],
                dtype=np.float32,
            )
        )
        / weight_sum
    )
    static_aligns = []
    teacher_rollout = np.asarray(file_payload["teacher_yaw_rad"], dtype=np.float32)
    for yaw_deg in action_values_deg:
        yaw_rad = math.radians(float(yaw_deg))
        static_aligns.append(
            float(
                np.sum(
                    duration * np.asarray([oracle_alignment_score(yaw_rad, t) for t in teacher_rollout], dtype=np.float32)
                )
                / weight_sum
            )
        )
    best_static_alignment = float(max(static_aligns)) if static_aligns else 0.0
    return {
        "mean_oracle_alignment": policy_align,
        "mean_target_yaw_mae_deg": mae_deg,
        "best_static_oracle_alignment": best_static_alignment,
        "static_advantage": float(policy_align - best_static_alignment),
    }


def rollout_student_selector_with_oracle_gate(
    sim_payload,
    dual_teacher_payload,
    file_ids,
    model,
    scaler,
    action_values_deg,
    rollout_dir=None,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name="eval",
    device="cpu",
):
    if rollout_dir:
        ensure_dir(rollout_dir)
    model.eval()
    scaler_mean = np.asarray(scaler["mean"], dtype=np.float32)
    scaler_std = np.asarray(scaler["std"], dtype=np.float32)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    oracle_gate_positive = []
    for file_id in file_ids:
        if file_id not in dual_teacher_payload["files"]:
            continue
        sim_file_payload = sim_payload["files"][file_id]
        teacher_file_payload = dual_teacher_payload["files"][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        file_action_labels = []
        file_yaw_schedule = []
        csv_writer = None
        csv_handle = None
        meta = sim_payload["meta"]
        if rollout_dir:
            csv_path = os.path.join(rollout_dir, f"{file_id}.csv")
            csv_handle = open(csv_path, "w", encoding="utf-8", newline="")
            csv_writer = csv.writer(csv_handle)
            csv_writer.writerow(
                [
                    "file_id",
                    "segment_idx",
                    "start_label_frame",
                    "start_time_s",
                    "duration_frames",
                    "initial_yaw_deg",
                    "yaw_rad",
                    "yaw_deg",
                    "yaw_bin",
                    "oracle_mode",
                    "oracle_update_frames",
                    "oracle_slew_deg_per_sec",
                ]
            )
        try:
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            for local_seg_idx in range(num_segments):
                feat, aux = build_step_feature(sim_file_payload, local_seg_idx, current_yaw, prev_gate_flag=0.0)
                prev_idx = int(aux["prev_idx"])
                feat = standardize_feature_matrix(feat[np.newaxis, :], scaler_mean, scaler_std)[0]
                x = torch.from_numpy(feat).unsqueeze(0).to(device)
                with torch.no_grad():
                    out = model(x)
                    pred_idx = int(torch.argmax(out["selector_logits"], dim=-1)[0].detach().cpu().item())
                proposed_yaw_deg = float(action_values_deg[pred_idx])
                proposed_yaw_rad = math.radians(proposed_yaw_deg)
                gate = int(np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)[local_seg_idx, prev_idx])
                oracle_gate_positive.append(gate)
                changed = bool(gate > 0 and angular_distance_rad(float(current_yaw), float(proposed_yaw_rad)) > 1e-6)
                if gate > 0:
                    current_yaw = float(proposed_yaw_rad)
                label = selector_action_label(pred_idx, action_values_deg) if changed else "hold"
                file_action_labels.append(label)
                file_yaw_schedule.append(float(current_yaw))
                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            file_id,
                            int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64)[local_seg_idx]),
                            int(np.asarray(sim_file_payload["start_label_frame"], dtype=np.int64)[local_seg_idx]),
                            f"{float(np.asarray(sim_file_payload['start_time_s'], dtype=np.float32)[local_seg_idx]):.3f}",
                            int(np.asarray(sim_file_payload["duration_frames"], dtype=np.int64)[local_seg_idx]),
                            f"{float(initial_yaw_deg):.3f}",
                            f"{float(current_yaw):.6f}",
                            f"{float(math.degrees(current_yaw)):.3f}",
                            int(yaw_deg_to_bin(math.degrees(current_yaw), meta["bin_step_deg"], meta["nb_bins"])),
                            "task851_selector_oracle_gate",
                            int(meta["update_frames"]),
                            0.0,
                        ]
                    )
        finally:
            if csv_handle is not None:
                csv_handle.close()
        action_label_sequences.append(file_action_labels)
        yaw_arr = np.asarray(file_yaw_schedule, dtype=np.float32)
        yaw_sequences.append(yaw_arr)
        initial_yaw_degs.append(float(initial_yaw_deg))
        teacher_metrics = compute_rollout_teacher_metrics(sim_file_payload, yaw_arr, action_values_deg)
        oracle_align_vals.append(float(teacher_metrics["mean_oracle_alignment"]))
        oracle_mae_vals.append(float(teacher_metrics["mean_target_yaw_mae_deg"]))
        static_adv_vals.append(float(teacher_metrics["static_advantage"]))
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats["mean_oracle_alignment"] = mean_or_zero(oracle_align_vals)
    stats["mean_target_yaw_mae_deg"] = mean_or_zero(oracle_mae_vals)
    stats["mean_static_advantage"] = mean_or_zero(static_adv_vals)
    stats["oracle_gate_positive_rate"] = float(np.mean(np.asarray(oracle_gate_positive, dtype=np.float32))) if oracle_gate_positive else 0.0
    return stats


def rollout_dual_teacher_on_files(
    sim_payload,
    dual_teacher_payload,
    file_ids,
    action_values_deg,
    rollout_dir=None,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name="eval",
):
    if rollout_dir:
        ensure_dir(rollout_dir)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    oracle_gate_positive = []
    for file_id in file_ids:
        if file_id not in dual_teacher_payload["files"]:
            continue
        sim_file_payload = sim_payload["files"][file_id]
        teacher_file_payload = dual_teacher_payload["files"][file_id]
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        file_action_labels = []
        file_yaw_schedule = []
        csv_writer = None
        csv_handle = None
        meta = sim_payload["meta"]
        if rollout_dir:
            csv_path = os.path.join(rollout_dir, f"{file_id}.csv")
            csv_handle = open(csv_path, "w", encoding="utf-8", newline="")
            csv_writer = csv.writer(csv_handle)
            csv_writer.writerow(
                [
                    "file_id",
                    "segment_idx",
                    "start_label_frame",
                    "start_time_s",
                    "duration_frames",
                    "initial_yaw_deg",
                    "yaw_rad",
                    "yaw_deg",
                    "yaw_bin",
                    "oracle_mode",
                    "oracle_update_frames",
                    "oracle_slew_deg_per_sec",
                ]
            )
        try:
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            prev_yaws = np.asarray(sim_file_payload["task640_prev_yaw_rad"], dtype=np.float32)
            gate_label = np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)
            top1_yaw = np.asarray(teacher_file_payload["selector_top1_yaw_rad"], dtype=np.float32)
            for local_seg_idx in range(num_segments):
                prev_idx = int(np.argmin(np.abs(prev_yaws - float(current_yaw))))
                gate = int(gate_label[local_seg_idx, prev_idx])
                oracle_gate_positive.append(gate)
                proposed_yaw_rad = float(top1_yaw[local_seg_idx, prev_idx])
                changed = bool(gate > 0 and angular_distance_rad(float(current_yaw), float(proposed_yaw_rad)) > 1e-6)
                if gate > 0:
                    current_yaw = float(proposed_yaw_rad)
                if changed:
                    pred_idx = int(np.argmin(np.abs(np.asarray(action_values_deg, dtype=np.float32) - math.degrees(float(current_yaw)))))
                    label = selector_action_label(pred_idx, action_values_deg)
                else:
                    label = "hold"
                file_action_labels.append(label)
                file_yaw_schedule.append(float(current_yaw))
                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            file_id,
                            int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64)[local_seg_idx]),
                            int(np.asarray(sim_file_payload["start_label_frame"], dtype=np.int64)[local_seg_idx]),
                            f"{float(np.asarray(sim_file_payload['start_time_s'], dtype=np.float32)[local_seg_idx]):.3f}",
                            int(np.asarray(sim_file_payload["duration_frames"], dtype=np.int64)[local_seg_idx]),
                            f"{float(initial_yaw_deg):.3f}",
                            f"{float(current_yaw):.6f}",
                            f"{float(math.degrees(current_yaw)):.3f}",
                            int(yaw_deg_to_bin(math.degrees(current_yaw), meta["bin_step_deg"], meta["nb_bins"])),
                            "task851_dual_teacher",
                            int(meta["update_frames"]),
                            0.0,
                        ]
                    )
        finally:
            if csv_handle is not None:
                csv_handle.close()
        action_label_sequences.append(file_action_labels)
        yaw_arr = np.asarray(file_yaw_schedule, dtype=np.float32)
        yaw_sequences.append(yaw_arr)
        initial_yaw_degs.append(float(initial_yaw_deg))
        teacher_metrics = compute_rollout_teacher_metrics(sim_file_payload, yaw_arr, action_values_deg)
        oracle_align_vals.append(float(teacher_metrics["mean_oracle_alignment"]))
        oracle_mae_vals.append(float(teacher_metrics["mean_target_yaw_mae_deg"]))
        static_adv_vals.append(float(teacher_metrics["static_advantage"]))
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats["mean_oracle_alignment"] = mean_or_zero(oracle_align_vals)
    stats["mean_target_yaw_mae_deg"] = mean_or_zero(oracle_mae_vals)
    stats["mean_static_advantage"] = mean_or_zero(static_adv_vals)
    stats["oracle_gate_positive_rate"] = float(np.mean(np.asarray(oracle_gate_positive, dtype=np.float32))) if oracle_gate_positive else 0.0
    return stats


def write_summary_md(path, summary):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Task851 Summary\n\n")
        for key, val in summary.items():
            if isinstance(val, (dict, list)):
                f.write(f"## {key}\n")
                f.write("```json\n")
                f.write(json.dumps(val, ensure_ascii=False, indent=2))
                f.write("\n```\n\n")
            else:
                f.write(f"- {key}: `{val}`\n")


def build_dataset_cmd(args):
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    payload = build_selector_dataset_from_dual_teacher(
        sim_payload,
        dual_teacher_payload,
        selector_gate_positive_weight=args.selector_gate_positive_weight,
        selector_non_gate_weight=args.selector_non_gate_weight,
        selector_min_gain=args.selector_min_gain,
        gain_scale=args.gain_scale,
        margin_scale=args.margin_scale,
        top1_prob_scale=args.top1_prob_scale,
        selector_min_margin=args.selector_min_margin,
        selector_min_top1_prob=args.selector_min_top1_prob,
        selector_max_entropy=args.selector_max_entropy,
        selector_drop_non_gate=bool(args.selector_drop_non_gate),
    )
    ensure_dir(os.path.dirname(args.output_path))
    save_selector_dataset_payload(args.output_path, payload)
    summary = {
        "output_path": args.output_path,
        "dataset_mode": payload["meta"]["dataset_mode"],
        "input_dim": int(payload["meta"]["input_dim"]),
        "num_train_samples": int(len(payload["train_samples"])),
        "num_val_samples": int(len(payload["val_samples"])),
        "selector_action_values_deg": list(payload["meta"]["selector_action_values_deg"]),
        "train_summary": payload["train_summary"],
        "val_summary": payload["val_summary"],
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def train_cmd(args):
    set_seed(args.seed)
    dataset_payload = load_selector_dataset_payload(args.dataset_path)
    action_values_deg = tuple(float(v) for v in dataset_payload["meta"]["selector_action_values_deg"])
    train_ds = Task851SelectorDataset(dataset_payload["train_samples"])
    val_ds = Task851SelectorDataset(dataset_payload["val_samples"])
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    device = pick_device(args.device)
    model = Task851SelectorModel(
        input_dim=int(dataset_payload["meta"]["input_dim"]),
        action_dim=len(action_values_deg),
        action_values_deg=action_values_deg,
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    class_weight = compute_class_weight_tensor(
        dataset_payload["train_samples"],
        action_dim=len(action_values_deg),
        gamma=float(args.class_balance_gamma),
    )
    if class_weight is not None:
        class_weight = class_weight.to(device)
    scaler = dataset_payload["scaler"]
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    initial_yaw_choices_deg = parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)
    train_rows = []
    best_metric = None
    best_state = None

    for epoch in range(int(args.max_epochs)):
        model.train()
        train_hard = 0.0
        train_soft = 0.0
        train_angle = 0.0
        batches = 0
        for batch in train_loader:
            x = batch["features"].to(device)
            target_idx = batch["selector_target"].to(device)
            soft_target = batch["selector_soft_target"].to(device)
            sample_weight = batch["selector_weight"].to(device)
            out = model(x)
            logits = out["selector_logits"]
            hard_loss = weighted_selector_hard_ce(logits, target_idx, sample_weight, class_weight=class_weight)
            soft_loss = weighted_selector_soft_kl(
                logits,
                soft_target,
                sample_weight,
                temperature=args.selector_soft_temperature,
            )
            angle_loss = weighted_selector_angle_loss(model, logits, soft_target, sample_weight)
            loss = (
                float(args.selector_hard_loss_weight) * hard_loss
                + float(args.selector_soft_loss_weight) * soft_loss
                + float(args.selector_angle_loss_weight) * angle_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            train_hard += float(hard_loss.detach().cpu().item())
            train_soft += float(soft_loss.detach().cpu().item())
            train_angle += float(angle_loss.detach().cpu().item())
            batches += 1

        val_selector = evaluate_selector_teacher_forced(model, val_loader, action_values_deg, device=device)
        val_rollout = rollout_student_selector_with_oracle_gate(
            sim_payload,
            dual_teacher_payload,
            sim_payload.get("val_file_ids", []),
            model,
            scaler,
            action_values_deg,
            rollout_dir=None,
            initial_yaw_mode=args.initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=int(args.seed) + 11,
            split_name="val_eval",
            device=device,
        )
        metric = (
            float(val_rollout["mean_static_advantage"]),
            float(val_rollout["mean_oracle_alignment"]),
            float(val_selector["accuracy"]),
        )
        row = {
            "epoch": int(epoch),
            "train_hard_loss": float(train_hard / max(batches, 1)),
            "train_soft_loss": float(train_soft / max(batches, 1)),
            "train_angle_loss": float(train_angle / max(batches, 1)),
            "val_hard_loss": float(val_selector["hard_loss"]),
            "val_soft_loss": float(val_selector["soft_loss"]),
            "val_angle_loss": float(val_selector["angle_loss"]),
            "val_selector_acc": float(val_selector["accuracy"]),
            "val_selector_yaw_mae_deg": float(val_selector["yaw_mae_deg"]),
            "val_rollout_oracle_alignment": float(val_rollout["mean_oracle_alignment"]),
            "val_rollout_target_yaw_mae_deg": float(val_rollout["mean_target_yaw_mae_deg"]),
            "val_rollout_static_advantage": float(val_rollout["mean_static_advantage"]),
            "val_rollout_hold_ratio": float(val_rollout["hold_ratio"]),
            "val_rollout_update_rate": float(val_rollout["update_rate"]),
            "val_rollout_oracle_gate_positive_rate": float(val_rollout["oracle_gate_positive_rate"]),
            "val_rollout_dominant_prefix": val_rollout.get("dominant_first_three_prefix"),
        }
        train_rows.append(row)
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_state = {
                "epoch": int(epoch),
                "state_dict": model.state_dict(),
                "input_dim": int(dataset_payload["meta"]["input_dim"]),
                "action_dim": len(action_values_deg),
                "hidden_dim": int(args.hidden_dim),
                "dropout": float(args.dropout),
                "selector_action_values_deg": list(action_values_deg),
                "scaler": {
                    "mean": np.asarray(scaler["mean"], dtype=np.float32),
                    "std": np.asarray(scaler["std"], dtype=np.float32),
                },
                "simulator_path": args.simulator_path,
                "dual_teacher_path": args.dual_teacher_path,
                "teacher_task_id": str(args.teacher_task_id),
                "evaluator_job_id": str(args.evaluator_job_id),
                "initial_yaw_mode": str(args.initial_yaw_mode),
                "initial_yaw_choices_deg": list(initial_yaw_choices_deg),
                "train_config": {
                    "selector_hard_loss_weight": float(args.selector_hard_loss_weight),
                    "selector_soft_loss_weight": float(args.selector_soft_loss_weight),
                    "selector_angle_loss_weight": float(args.selector_angle_loss_weight),
                    "selector_soft_temperature": float(args.selector_soft_temperature),
                    "class_balance_gamma": float(args.class_balance_gamma),
                    "dataset_mode": str(dataset_payload["meta"]["dataset_mode"]),
                },
                "best_metric_name": "val_rollout_static_advantage_then_oracle_alignment_then_selector_acc",
                "best_metric_value": {
                    "val_rollout_static_advantage": float(best_metric[0]),
                    "val_rollout_oracle_alignment": float(best_metric[1]),
                    "val_selector_acc": float(best_metric[2]),
                },
            }
            ensure_dir(os.path.dirname(args.checkpoint_path))
            torch.save(best_state, args.checkpoint_path)

    if args.train_csv:
        ensure_dir(os.path.dirname(args.train_csv))
        with open(args.train_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()) if train_rows else ["epoch"])
            writer.writeheader()
            for row in train_rows:
                writer.writerow(row)
    summary = {
        "checkpoint_path": args.checkpoint_path,
        "best_metric_name": "val_rollout_static_advantage_then_oracle_alignment_then_selector_acc",
        "best_metric_value": None
        if best_metric is None
        else {
            "val_rollout_static_advantage": float(best_metric[0]),
            "val_rollout_oracle_alignment": float(best_metric[1]),
            "val_selector_acc": float(best_metric[2]),
        },
        "best_epoch": None if best_state is None else int(best_state["epoch"]),
        "dataset_mode": str(dataset_payload["meta"]["dataset_mode"]),
        "train_summary": dataset_payload["train_summary"],
        "val_summary": dataset_payload["val_summary"],
        "num_train_samples": int(len(dataset_payload["train_samples"])),
        "num_val_samples": int(len(dataset_payload["val_samples"])),
        "last_epoch": train_rows[-1] if train_rows else {},
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(args.summary_json))
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.summary_md:
        write_summary_md(args.summary_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Task851SelectorModel(
        input_dim=int(ckpt["input_dim"]),
        action_dim=int(ckpt["action_dim"]),
        action_values_deg=list(ckpt["selector_action_values_deg"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ckpt, model


def eval_cmd(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    ckpt, model = load_checkpoint(args.checkpoint_path, device=device)
    scaler = ckpt["scaler"]
    action_values_deg = tuple(float(v) for v in ckpt["selector_action_values_deg"])
    initial_yaw_mode = str(ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = tuple(float(v) for v in ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG)))
    split_names = parse_split_list(args.eval_splits, default="smallval")
    rows = []
    summaries = {}
    for split_name in split_names:
        simulator_path = getattr(args, f"{split_name}_simulator_path", "") or default_strong_simulator_path(split_name, args.teacher_task_id)
        dual_teacher_path = getattr(args, f"{split_name}_dual_teacher_path", "") or default_dual_teacher_path(split_name, args.teacher_task_id)
        if not os.path.exists(simulator_path):
            raise FileNotFoundError(simulator_path)
        if not os.path.exists(dual_teacher_path):
            raise FileNotFoundError(dual_teacher_path)
        sim_payload = load_simulator(simulator_path)
        dual_teacher_payload = load_dual_teacher_payload(dual_teacher_path)
        file_ids = list(sim_payload.get("val_file_ids", []))
        rl_rollout_dir = os.path.join(args.eval_root, split_name, "oracle_gate_student_selector_rollouts")
        fixed_rollout_dir = os.path.join(args.eval_root, split_name, "fixed_yaw0_rollouts")
        teacher_rollout_dir = os.path.join(args.eval_root, split_name, "dual_teacher_rollouts")
        feat_cache_root = os.path.join(args.eval_root, split_name, "_feat_label_cache")
        rl_stats = rollout_student_selector_with_oracle_gate(
            sim_payload,
            dual_teacher_payload,
            file_ids,
            model,
            scaler,
            action_values_deg,
            rollout_dir=rl_rollout_dir,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
            device=device,
        )
        fixed_stats = write_fixed_rollout_csv(
            sim_payload,
            file_ids,
            fixed_rollout_dir,
            action_values_deg,
            action_mode="absolute",
            yaw_deg=0.0,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
        )
        teacher_stats = rollout_dual_teacher_on_files(
            sim_payload,
            dual_teacher_payload,
            file_ids,
            action_values_deg,
            rollout_dir=teacher_rollout_dir,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
        )
        rl_induced = evaluate_induced_seld_local(
            rollout_dir=rl_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task851_{split_name}",
            oracle_suffix_tag=f"task851_selector_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "rl_induced"),
            feat_label_root=feat_cache_root,
        )
        fixed_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task851_{split_name}",
            oracle_suffix_tag=f"task851_fixed_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "fixed_induced"),
            feat_label_root=feat_cache_root,
        )
        teacher_induced = evaluate_induced_seld_local(
            rollout_dir=teacher_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task851_{split_name}",
            oracle_suffix_tag=f"task851_dual_teacher_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "dual_teacher_induced"),
            feat_label_root=feat_cache_root,
        )
        refs = task800_default_paths(split_name, args.teacher_task_id)
        task640_ref = read_ref_summary(refs["task640v2_ref"])
        task702_ref = read_ref_summary(refs["task702_ref"])
        task640_seld = extract_seld_scalar(task640_ref)
        task702_seld = extract_seld_scalar(task702_ref)
        row = {
            "split": split_name,
            "rl_seld": float(rl_induced["SELD"]),
            "fixed_yaw0_seld": float(fixed_induced["SELD"]),
            "dual_teacher_seld": float(teacher_induced["SELD"]),
            "gap_vs_fixed_yaw0": float(rl_induced["SELD"] - fixed_induced["SELD"]),
            "gap_vs_dual_teacher": float(rl_induced["SELD"] - teacher_induced["SELD"]),
            "task640v2_both_seld": task640_seld,
            "gap_vs_task640v2_both": None if task640_seld is None else float(rl_induced["SELD"] - task640_seld),
            "task702_best_seld": task702_seld,
            "gap_vs_task702_best": None if task702_seld is None else float(rl_induced["SELD"] - task702_seld),
            "hold_ratio": float(rl_stats["hold_ratio"]),
            "update_rate": float(rl_stats["update_rate"]),
            "switch_rate": float(rl_stats["switch_rate"]),
            "oracle_gate_positive_rate": float(rl_stats["oracle_gate_positive_rate"]),
            "avg_yaw_change_deg": float(rl_stats["avg_yaw_change_deg"]),
            "rl_oracle_alignment": float(rl_stats["mean_oracle_alignment"]),
            "rl_target_yaw_mae_deg": float(rl_stats["mean_target_yaw_mae_deg"]),
            "rl_static_advantage": float(rl_stats["mean_static_advantage"]),
            "dual_teacher_oracle_alignment": float(teacher_stats["mean_oracle_alignment"]),
            "dual_teacher_static_advantage": float(teacher_stats["mean_static_advantage"]),
            "fixed_oracle_alignment": float(fixed_stats.get("mean_oracle_alignment", 0.0)),
            "dominant_first_three_prefix": rl_stats.get("dominant_first_three_prefix"),
            "dominant_first_three_prefix_rate": float(rl_stats.get("dominant_first_three_prefix_rate", 0.0)),
            "action_histogram": rl_stats["action_histogram"],
        }
        rows.append(row)
        summaries[split_name] = {
            "rl_induced": rl_induced,
            "fixed_induced": fixed_induced,
            "dual_teacher_induced": teacher_induced,
            "rl_rollout_stats": rl_stats,
            "fixed_rollout_stats": fixed_stats,
            "dual_teacher_rollout_stats": teacher_stats,
            "task640v2_ref": task640_ref,
            "task702_ref": task702_ref,
            "comparison_row": row,
        }
    summary = {
        "checkpoint_path": args.checkpoint_path,
        "comparison_rows": rows,
        "summaries": summaries,
    }
    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.summary_md:
        write_summary_md(args.summary_md, summary)
    if args.results_csv:
        ensure_dir(os.path.dirname(args.results_csv))
        with open(args.results_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["split"])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    print(json.dumps({"summary_json": args.summary_json, "splits": split_names, "rows": len(rows)}, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description="Task851 selector-only distill v2 pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-dataset")
    p_build.add_argument("--simulator-path", required=True)
    p_build.add_argument("--dual-teacher-path", required=True)
    p_build.add_argument("--output-path", required=True)
    p_build.add_argument("--summary-json", default="")
    p_build.add_argument("--selector-gate-positive-weight", type=float, default=1.5)
    p_build.add_argument("--selector-non-gate-weight", type=float, default=0.25)
    p_build.add_argument("--selector-min-gain", type=float, default=0.0)
    p_build.add_argument("--gain-scale", type=float, default=20.0)
    p_build.add_argument("--margin-scale", type=float, default=20.0)
    p_build.add_argument("--top1-prob-scale", type=float, default=0.0)
    p_build.add_argument("--selector-min-margin", type=float, default=0.0)
    p_build.add_argument("--selector-min-top1-prob", type=float, default=0.0)
    p_build.add_argument("--selector-max-entropy", type=float, default=1.0)
    p_build.add_argument("--selector-drop-non-gate", type=int, default=0)

    p_train = sub.add_parser("train")
    p_train.add_argument("--dataset-path", required=True)
    p_train.add_argument("--simulator-path", required=True)
    p_train.add_argument("--dual-teacher-path", required=True)
    p_train.add_argument("--teacher-task-id", default="612")
    p_train.add_argument("--evaluator-job-id", default="oracle612")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--hidden-dim", type=int, default=256)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--max-epochs", type=int, default=20)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--selector-hard-loss-weight", type=float, default=0.5)
    p_train.add_argument("--selector-soft-loss-weight", type=float, default=1.0)
    p_train.add_argument("--selector-angle-loss-weight", type=float, default=0.5)
    p_train.add_argument("--selector-soft-temperature", type=float, default=1.0)
    p_train.add_argument("--class-balance-gamma", type=float, default=0.5)
    p_train.add_argument("--initial-yaw-mode", type=str, default="random")
    p_train.add_argument("--initial-yaw-choices-deg", type=str, default="-90,0,90")
    p_train.add_argument("--checkpoint-path", required=True)
    p_train.add_argument("--summary-json", required=True)
    p_train.add_argument("--summary-md", default="")
    p_train.add_argument("--train-csv", default="")
    p_train.add_argument("--seed", type=int, default=7)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--checkpoint-path", required=True)
    p_eval.add_argument("--teacher-task-id", default="612")
    p_eval.add_argument("--evaluator-job-id", default="oracle612")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--eval-root", required=True)
    p_eval.add_argument("--summary-json", required=True)
    p_eval.add_argument("--summary-md", default="")
    p_eval.add_argument("--results-csv", default="")
    p_eval.add_argument("--eval-splits", default="smallval")
    p_eval.add_argument("--smallval-simulator-path", default="")
    p_eval.add_argument("--smoke-simulator-path", default="")
    p_eval.add_argument("--smallval-dual-teacher-path", default="")
    p_eval.add_argument("--smoke-dual-teacher-path", default="")
    p_eval.add_argument("--seed", type=int, default=7)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "build-dataset":
        build_dataset_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    else:
        raise ValueError(f"unsupported cmd {args.cmd}")


if __name__ == "__main__":
    main()
