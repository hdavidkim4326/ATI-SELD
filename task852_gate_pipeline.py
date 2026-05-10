import argparse
import csv
import json
import math
import os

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
from task850_features import build_step_feature, selector_action_label, standardize_feature_matrix
from task851_selector_model import Task851SelectorModel
from task851_selector_pipeline import (
    default_dual_teacher_path,
    default_strong_simulator_path,
    rollout_dual_teacher_on_files,
    rollout_student_selector_with_oracle_gate,
)
from task852_gate_dataset import (
    build_gate_dataset_from_selector,
    build_gate_feature_vector,
    save_gate_dataset_payload,
)
from task852_gate_model import Task852GateModel


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def parse_threshold_values(text, fallback=0.5):
    raw = str(text or "").strip()
    if not raw:
        return [float(fallback)]
    vals = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if not vals:
        vals = [float(fallback)]
    seen = set()
    out = []
    for val in vals:
        key = round(float(val), 6)
        if key in seen:
            continue
        seen.add(key)
        out.append(float(val))
    return out


def parse_split_list(text, default="smallval"):
    raw = str(text or default).strip()
    vals = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(part)
    if not vals:
        vals = [default]
    out = []
    seen = set()
    for split in vals:
        if split in seen:
            continue
        seen.add(split)
        out.append(split)
    return out


def load_dataset_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_dual_teacher_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_selector_checkpoint(path, device):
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


class Task852GateDataset(Dataset):
    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            "features": torch.from_numpy(np.asarray(sample["features"], dtype=np.float32)),
            "gate_target": torch.tensor(float(sample["gate_target"]), dtype=torch.float32),
            "gate_gain": torch.tensor(float(sample["gate_gain"]), dtype=torch.float32),
            "sample_weight": torch.tensor(float(sample["sample_weight"]), dtype=torch.float32),
        }


def masked_bce_with_logits(logits, targets, sample_weight, pos_weight=None, focal_gamma=0.0):
    pos_weight_tensor = None if pos_weight is None else torch.as_tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none", pos_weight=pos_weight_tensor)
    if float(focal_gamma) > 0.0:
        prob = torch.sigmoid(logits.float())
        pt = targets.float() * prob + (1.0 - targets.float()) * (1.0 - prob)
        loss = loss * torch.pow(torch.clamp(1.0 - pt, min=0.0), float(focal_gamma))
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(loss * sample_weight.float()) / denom


def positive_gain_regression_loss(pred, target, gate_target, sample_weight):
    mask = (gate_target.float() > 0.5).float() * sample_weight.float()
    if float(mask.sum().detach().cpu().item()) <= 0.0:
        return pred.new_tensor(0.0)
    loss = F.smooth_l1_loss(pred.float(), target.float(), reduction="none")
    denom = torch.clamp(mask.sum(), min=1.0)
    return torch.sum(loss * mask) / denom


def compute_gate_stats(prob, target, threshold=0.5):
    prob = np.asarray(prob, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    pred = prob >= float(threshold)
    truth = target >= 0.5
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum((~pred) & truth))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float((2.0 * precision * recall) / max(precision + recall, EPS))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_rate": float(np.mean(pred)) if pred.size else 0.0,
        "target_positive_rate": float(np.mean(truth)) if truth.size else 0.0,
    }


def evaluate_gate_teacher_forced(model, loader, threshold=0.5, device="cpu"):
    model.eval()
    prob_all = []
    target_all = []
    gain_pred_all = []
    gain_target_all = []
    total_gate_loss = 0.0
    total_gain_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            gate_target = batch["gate_target"].to(device)
            gate_gain = batch["gate_gain"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out["gate_logits"], gate_target, sample_weight)
            gain_loss = positive_gain_regression_loss(out["gain_pred"], gate_gain, gate_target, sample_weight)
            total_gate_loss += float(gate_loss.detach().cpu().item())
            total_gain_loss += float(gain_loss.detach().cpu().item())
            batches += 1
            prob_all.append(torch.sigmoid(out["gate_logits"]).detach().cpu().numpy())
            target_all.append(gate_target.detach().cpu().numpy())
            gain_pred_all.append(out["gain_pred"].detach().cpu().numpy())
            gain_target_all.append(gate_gain.detach().cpu().numpy())
    prob = np.concatenate(prob_all, axis=0) if prob_all else np.zeros((0,), dtype=np.float32)
    target = np.concatenate(target_all, axis=0) if target_all else np.zeros((0,), dtype=np.float32)
    gain_pred = np.concatenate(gain_pred_all, axis=0) if gain_pred_all else np.zeros((0,), dtype=np.float32)
    gain_target = np.concatenate(gain_target_all, axis=0) if gain_target_all else np.zeros((0,), dtype=np.float32)
    stats = compute_gate_stats(prob, target, threshold=threshold)
    pos_mask = target >= 0.5
    gain_mae = float(np.mean(np.abs(gain_pred[pos_mask] - gain_target[pos_mask]))) if np.any(pos_mask) else 0.0
    stats.update(
        {
            "gate_loss": float(total_gate_loss / max(batches, 1)),
            "gain_loss": float(total_gain_loss / max(batches, 1)),
            "gain_mae_pos": gain_mae,
            "mean_gate_prob": float(np.mean(prob)) if prob.size else 0.0,
        }
    )
    return stats


def action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs):
    from collections import Counter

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
        prev = np.concatenate((np.asarray([math.radians(float(initial_yaw_deg))], dtype=np.float32), yaw_schedule[:-1]), axis=0)
        yaw_changes.extend([abs(math.degrees(wrap_angle_rad(float(cur) - float(prev_yaw)))) for cur, prev_yaw in zip(yaw_schedule, prev)])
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
        "initial_yaw_hist": {str(k): int(v) for k, v in sorted(Counter("{:.6f}".format(v) for v in initial_yaw_degs).items())},
    }


def oracle_alignment_score(yaw_rad, target_yaw_rad):
    return float(1.0 - (angular_distance_rad(float(yaw_rad), float(target_yaw_rad)) / math.pi))


def compute_rollout_teacher_metrics(file_payload, yaw_schedule_rad, action_values_deg):
    teacher_yaw = np.asarray(file_payload["teacher_yaw_rad"], dtype=np.float32)
    duration = np.asarray(file_payload["duration_frames"], dtype=np.float32)
    weight_sum = float(np.clip(np.sum(duration), EPS, None))
    policy_align = float(np.sum(duration * np.asarray([oracle_alignment_score(y, t) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)) / weight_sum)
    mae_deg = float(np.sum(duration * np.asarray([abs(math.degrees(angular_distance_rad(y, t))) for y, t in zip(yaw_schedule_rad, teacher_yaw)], dtype=np.float32)) / weight_sum)
    static_aligns = []
    for yaw_deg in action_values_deg:
        yaw_rad = math.radians(float(yaw_deg))
        static_aligns.append(float(np.sum(duration * np.asarray([oracle_alignment_score(yaw_rad, t) for t in teacher_yaw], dtype=np.float32)) / weight_sum))
    best_static_alignment = float(max(static_aligns)) if static_aligns else 0.0
    return {
        "mean_oracle_alignment": policy_align,
        "mean_target_yaw_mae_deg": mae_deg,
        "best_static_oracle_alignment": best_static_alignment,
        "static_advantage": float(policy_align - best_static_alignment),
    }


def rollout_student_gate_with_frozen_selector(
    sim_payload,
    dual_teacher_payload,
    selector_ckpt,
    selector_model,
    gate_model,
    gate_scaler,
    file_ids,
    rollout_dir=None,
    gate_threshold=0.5,
    cooldown_steps=1,
    gate_proposal_gap_min_deg=20.0,
    initial_yaw_mode=DEFAULT_INITIAL_YAW_MODE,
    initial_yaw_choices_deg=DEFAULT_INITIAL_YAW_CHOICES_DEG,
    seed=7,
    split_name="eval",
    device="cpu",
):
    if rollout_dir:
        ensure_dir(rollout_dir)
    gate_model.eval()
    selector_model.eval()
    selector_mean = np.asarray(selector_ckpt["scaler"]["mean"], dtype=np.float32)
    selector_std = np.asarray(selector_ckpt["scaler"]["std"], dtype=np.float32)
    gate_mean = np.asarray(gate_scaler["mean"], dtype=np.float32)
    gate_std = np.asarray(gate_scaler["std"], dtype=np.float32)
    action_values_deg = tuple(float(v) for v in selector_ckpt["selector_action_values_deg"])
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    gate_probs = []
    oracle_gate_positive = []
    for file_id in file_ids:
        if file_id not in dual_teacher_payload["files"]:
            continue
        sim_file_payload = sim_payload["files"][file_id]
        teacher_file_payload = dual_teacher_payload["files"][file_id]
        prev_yaws = np.asarray(sim_file_payload["task640_prev_yaw_rad"], dtype=np.float32)
        gate_label_teacher = np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)
        initial_yaw_deg = resolve_initial_yaw_for_eval(file_id, initial_yaw_mode, initial_yaw_choices_deg, seed=seed, split_name=split_name)
        current_yaw = math.radians(float(initial_yaw_deg))
        cooldown = 0
        file_action_labels = []
        file_yaw_schedule = []
        csv_writer = None
        csv_handle = None
        meta = sim_payload["meta"]
        if rollout_dir:
            csv_path = os.path.join(rollout_dir, f"{file_id}.csv")
            csv_handle = open(csv_path, "w", encoding="utf-8", newline="")
            csv_writer = csv.writer(csv_handle)
            csv_writer.writerow(["file_id","segment_idx","start_label_frame","start_time_s","duration_frames","initial_yaw_deg","yaw_rad","yaw_deg","yaw_bin","oracle_mode","oracle_update_frames","oracle_slew_deg_per_sec"])
        try:
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            for local_seg_idx in range(num_segments):
                base_feat_raw, aux = build_step_feature(sim_file_payload, local_seg_idx, current_yaw, prev_gate_flag=0.0)
                prev_idx = int(aux["prev_idx"])
                selector_x = standardize_feature_matrix(np.asarray(base_feat_raw, dtype=np.float32)[np.newaxis, :], selector_mean, selector_std)[0]
                x_sel = torch.from_numpy(selector_x).unsqueeze(0).to(device)
                with torch.no_grad():
                    selector_out = selector_model(x_sel)
                    selector_logits = selector_out["selector_logits"][0].detach().cpu().numpy()
                gate_feat_raw, gate_meta = build_gate_feature_vector(selector_x, float(current_yaw), selector_logits, action_values_deg)
                gate_x = standardize_feature_matrix(np.asarray(gate_feat_raw, dtype=np.float32)[np.newaxis, :], gate_mean, gate_std)[0]
                x_gate = torch.from_numpy(gate_x).unsqueeze(0).to(device)
                with torch.no_grad():
                    gate_out = gate_model(x_gate)
                    gate_prob = float(torch.sigmoid(gate_out["gate_logits"])[0].detach().cpu().item())
                gate_probs.append(gate_prob)
                proposal_gap_deg = float(gate_meta["proposal_gap_deg"])
                update = bool((gate_prob >= float(gate_threshold)) and (cooldown <= 0) and (proposal_gap_deg >= float(gate_proposal_gap_min_deg)))
                if update:
                    current_yaw = float(gate_meta["proposal_yaw_rad"])
                    pred_idx = int(gate_meta["proposal_idx"])
                    label = selector_action_label(pred_idx, action_values_deg)
                    cooldown = int(cooldown_steps)
                else:
                    label = "hold"
                    cooldown = max(int(cooldown) - 1, 0)
                oracle_gate_positive.append(int(gate_label_teacher[local_seg_idx, prev_idx]))
                file_action_labels.append(label)
                file_yaw_schedule.append(float(current_yaw))
                if csv_writer is not None:
                    csv_writer.writerow([
                        file_id,
                        int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64)[local_seg_idx]),
                        int(np.asarray(sim_file_payload["start_label_frame"], dtype=np.int64)[local_seg_idx]),
                        f"{float(np.asarray(sim_file_payload['start_time_s'], dtype=np.float32)[local_seg_idx]):.3f}",
                        int(np.asarray(sim_file_payload["duration_frames"], dtype=np.int64)[local_seg_idx]),
                        f"{float(initial_yaw_deg):.3f}",
                        f"{float(current_yaw):.6f}",
                        f"{float(math.degrees(current_yaw)):.3f}",
                        int(yaw_deg_to_bin(math.degrees(current_yaw), meta["bin_step_deg"], meta["nb_bins"])),
                        "task852_gate",
                        int(meta["update_frames"]),
                        0.0,
                    ])
        finally:
            if csv_handle is not None:
                csv_handle.close()
        yaw_arr = np.asarray(file_yaw_schedule, dtype=np.float32)
        action_label_sequences.append(file_action_labels)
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
    stats["mean_gate_prob"] = mean_or_zero(gate_probs)
    stats["oracle_gate_positive_rate"] = float(np.mean(np.asarray(oracle_gate_positive, dtype=np.float32))) if oracle_gate_positive else 0.0
    return stats


def write_summary_md(path, summary):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Task852 Summary\n\n")
        for key, val in summary.items():
            if isinstance(val, (dict, list)):
                f.write(f"## {key}\n")
                f.write("```json\n")
                f.write(json.dumps(val, ensure_ascii=False, indent=2))
                f.write("\n```\n\n")
            else:
                f.write(f"- {key}: `{val}`\n")


def build_dataset_cmd(args):
    device = pick_device(args.device)
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    selector_ckpt, selector_model = load_selector_checkpoint(args.selector_checkpoint_path, device=device)
    payload = build_gate_dataset_from_selector(
        sim_payload,
        dual_teacher_payload,
        selector_model=selector_model,
        selector_scaler=selector_ckpt["scaler"],
        action_values_deg=selector_ckpt["selector_action_values_deg"],
        pos_weight=args.pos_sample_weight,
        neg_weight=args.neg_sample_weight,
        gain_scale=args.gain_scale,
        device=device,
    )
    payload["meta"]["selector_checkpoint_path"] = str(args.selector_checkpoint_path)
    ensure_dir(os.path.dirname(args.output_path))
    save_gate_dataset_payload(args.output_path, payload)
    summary = {
        "output_path": args.output_path,
        "dataset_mode": payload["meta"]["dataset_mode"],
        "input_dim": int(payload["meta"]["input_dim"]),
        "num_train_samples": int(len(payload["train_samples"])),
        "num_val_samples": int(len(payload["val_samples"])),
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
    dataset_payload = load_dataset_payload(args.dataset_path)
    selector_ckpt, selector_model = load_selector_checkpoint(args.selector_checkpoint_path, device=pick_device(args.device))
    action_values_deg = tuple(float(v) for v in selector_ckpt["selector_action_values_deg"])
    train_ds = Task852GateDataset(dataset_payload["train_samples"])
    val_ds = Task852GateDataset(dataset_payload["val_samples"])
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    device = pick_device(args.device)
    selector_model.to(device).eval()
    model = Task852GateModel(
        input_dim=int(dataset_payload["meta"]["input_dim"]),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    train_pos = float(dataset_payload["train_summary"].get("gate_positive_rate", 0.0))
    pos_weight = float((1.0 - train_pos) / max(train_pos, 1e-6)) if train_pos > 0 else 1.0
    threshold_candidates = parse_threshold_values(args.gate_threshold_values, fallback=args.gate_threshold)
    gate_scaler = dataset_payload["scaler"]
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    initial_yaw_choices_deg = parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)
    train_rows = []
    best_metric = None
    best_state = None
    for epoch in range(int(args.max_epochs)):
        model.train()
        train_gate_loss = 0.0
        train_gain_loss = 0.0
        batches = 0
        for batch in train_loader:
            x = batch["features"].to(device)
            gate_target = batch["gate_target"].to(device)
            gate_gain = batch["gate_gain"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out["gate_logits"], gate_target, sample_weight, pos_weight=pos_weight, focal_gamma=args.gate_focal_gamma)
            gain_loss = positive_gain_regression_loss(out["gain_pred"], gate_gain, gate_target, sample_weight)
            loss = float(args.gate_loss_weight) * gate_loss + float(args.gain_loss_weight) * gain_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            train_gate_loss += float(gate_loss.detach().cpu().item())
            train_gain_loss += float(gain_loss.detach().cpu().item())
            batches += 1

        best_threshold = None
        best_threshold_stats = None
        best_key = None
        for threshold in threshold_candidates:
            rl_stats = rollout_student_gate_with_frozen_selector(
                sim_payload,
                dual_teacher_payload,
                selector_ckpt,
                selector_model,
                model,
                gate_scaler,
                sim_payload.get("val_file_ids", []),
                rollout_dir=None,
                gate_threshold=threshold,
                cooldown_steps=args.cooldown_steps,
                gate_proposal_gap_min_deg=args.gate_proposal_gap_min_deg,
                initial_yaw_mode=args.initial_yaw_mode,
                initial_yaw_choices_deg=initial_yaw_choices_deg,
                seed=int(args.seed) + 29,
                split_name="val_eval",
                device=device,
            )
            oracle_rate = float(rl_stats.get("oracle_gate_positive_rate", 0.0))
            update_rate = float(rl_stats.get("update_rate", 0.0))
            key = (
                float(rl_stats.get("mean_static_advantage", 0.0)),
                float(rl_stats.get("mean_oracle_alignment", 0.0)),
                -abs(update_rate - oracle_rate),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_threshold = float(threshold)
                best_threshold_stats = rl_stats

        teacher_forced = evaluate_gate_teacher_forced(model, val_loader, threshold=best_threshold, device=device)
        rl_stats = best_threshold_stats or {}
        metric = (
            float(rl_stats.get("mean_static_advantage", 0.0)),
            float(rl_stats.get("mean_oracle_alignment", 0.0)),
            -abs(float(rl_stats.get("update_rate", 0.0)) - float(rl_stats.get("oracle_gate_positive_rate", 0.0))),
        )
        row = {
            "epoch": int(epoch),
            "train_gate_loss": float(train_gate_loss / max(batches, 1)),
            "train_gain_loss": float(train_gain_loss / max(batches, 1)),
            "val_gate_loss": float(teacher_forced["gate_loss"]),
            "val_gain_loss": float(teacher_forced["gain_loss"]),
            "val_gate_precision": float(teacher_forced["precision"]),
            "val_gate_recall": float(teacher_forced["recall"]),
            "val_gate_f1": float(teacher_forced["f1"]),
            "val_gain_mae_pos": float(teacher_forced["gain_mae_pos"]),
            "val_threshold": float(best_threshold),
            "val_rollout_static_advantage": float(rl_stats.get("mean_static_advantage", 0.0)),
            "val_rollout_oracle_alignment": float(rl_stats.get("mean_oracle_alignment", 0.0)),
            "val_rollout_target_yaw_mae_deg": float(rl_stats.get("mean_target_yaw_mae_deg", 0.0)),
            "val_rollout_hold_ratio": float(rl_stats.get("hold_ratio", 0.0)),
            "val_rollout_update_rate": float(rl_stats.get("update_rate", 0.0)),
            "val_rollout_oracle_gate_positive_rate": float(rl_stats.get("oracle_gate_positive_rate", 0.0)),
            "val_rollout_mean_gate_prob": float(rl_stats.get("mean_gate_prob", 0.0)),
            "val_rollout_dominant_prefix": rl_stats.get("dominant_first_three_prefix"),
        }
        train_rows.append(row)
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_state = {
                "epoch": int(epoch),
                "state_dict": model.state_dict(),
                "input_dim": int(dataset_payload["meta"]["input_dim"]),
                "hidden_dim": int(args.hidden_dim),
                "dropout": float(args.dropout),
                "selector_checkpoint_path": str(args.selector_checkpoint_path),
                "selector_action_values_deg": list(action_values_deg),
                "simulator_path": str(args.simulator_path),
                "dual_teacher_path": str(args.dual_teacher_path),
                "teacher_task_id": str(args.teacher_task_id),
                "evaluator_job_id": str(args.evaluator_job_id),
                "gate_scaler": {
                    "mean": np.asarray(gate_scaler["mean"], dtype=np.float32),
                    "std": np.asarray(gate_scaler["std"], dtype=np.float32),
                },
                "gate_threshold": float(best_threshold),
                "gate_threshold_values": list(threshold_candidates),
                "cooldown_steps": int(args.cooldown_steps),
                "gate_proposal_gap_min_deg": float(args.gate_proposal_gap_min_deg),
                "initial_yaw_mode": str(args.initial_yaw_mode),
                "initial_yaw_choices_deg": list(initial_yaw_choices_deg),
                "best_metric_name": "val_rollout_static_advantage_then_oracle_alignment_then_update_rate_match",
                "best_metric_value": {
                    "val_rollout_static_advantage": float(best_metric[0]),
                    "val_rollout_oracle_alignment": float(best_metric[1]),
                    "val_rollout_update_rate_gap": float(best_metric[2]),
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
        "best_metric_name": "val_rollout_static_advantage_then_oracle_alignment_then_update_rate_match",
        "best_metric_value": None if best_metric is None else {
            "val_rollout_static_advantage": float(best_metric[0]),
            "val_rollout_oracle_alignment": float(best_metric[1]),
            "val_rollout_update_rate_gap": float(best_metric[2]),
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


def load_gate_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Task852GateModel(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ckpt, model


def eval_cmd(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    gate_ckpt, gate_model = load_gate_checkpoint(args.checkpoint_path, device=device)
    selector_ckpt, selector_model = load_selector_checkpoint(gate_ckpt["selector_checkpoint_path"], device=device)
    gate_scaler = gate_ckpt["gate_scaler"]
    split_names = parse_split_list(args.eval_splits, default="smallval")
    rows = []
    summaries = {}
    for split_name in split_names:
        simulator_path = getattr(args, f"{split_name}_simulator_path", "") or default_strong_simulator_path(split_name, args.teacher_task_id)
        dual_teacher_path = getattr(args, f"{split_name}_dual_teacher_path", "") or default_dual_teacher_path(split_name, args.teacher_task_id)
        sim_payload = load_simulator(simulator_path)
        dual_teacher_payload = load_dual_teacher_payload(dual_teacher_path)
        file_ids = list(sim_payload.get("val_file_ids", []))
        rl_rollout_dir = os.path.join(args.eval_root, split_name, "student_gate_selector_rollouts")
        oracle_gate_rollout_dir = os.path.join(args.eval_root, split_name, "oracle_gate_selector_rollouts")
        teacher_rollout_dir = os.path.join(args.eval_root, split_name, "dual_teacher_rollouts")
        fixed_rollout_dir = os.path.join(args.eval_root, split_name, "fixed_yaw0_rollouts")
        feat_cache_root = os.path.join(args.eval_root, split_name, "_feat_label_cache")
        rl_stats = rollout_student_gate_with_frozen_selector(
            sim_payload,
            dual_teacher_payload,
            selector_ckpt,
            selector_model,
            gate_model,
            gate_scaler,
            file_ids,
            rollout_dir=rl_rollout_dir,
            gate_threshold=float(gate_ckpt.get("gate_threshold", 0.5)),
            cooldown_steps=int(gate_ckpt.get("cooldown_steps", 1)),
            gate_proposal_gap_min_deg=float(gate_ckpt.get("gate_proposal_gap_min_deg", 20.0)),
            initial_yaw_mode=str(gate_ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE)),
            initial_yaw_choices_deg=tuple(float(v) for v in gate_ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG))),
            seed=args.seed,
            split_name=split_name,
            device=device,
        )
        oracle_gate_stats = rollout_student_selector_with_oracle_gate(
            sim_payload,
            dual_teacher_payload,
            file_ids,
            selector_model,
            selector_ckpt["scaler"],
            selector_ckpt["selector_action_values_deg"],
            rollout_dir=oracle_gate_rollout_dir,
            initial_yaw_mode=str(gate_ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE)),
            initial_yaw_choices_deg=tuple(float(v) for v in gate_ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG))),
            seed=args.seed,
            split_name=split_name,
            device=device,
        )
        teacher_stats = rollout_dual_teacher_on_files(
            sim_payload,
            dual_teacher_payload,
            file_ids,
            selector_ckpt["selector_action_values_deg"],
            rollout_dir=teacher_rollout_dir,
            initial_yaw_mode=str(gate_ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE)),
            initial_yaw_choices_deg=tuple(float(v) for v in gate_ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG))),
            seed=args.seed,
            split_name=split_name,
        )
        fixed_stats = write_fixed_rollout_csv(
            sim_payload,
            file_ids,
            fixed_rollout_dir,
            selector_ckpt["selector_action_values_deg"],
            action_mode="absolute",
            yaw_deg=0.0,
            initial_yaw_mode=str(gate_ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE)),
            initial_yaw_choices_deg=tuple(float(v) for v in gate_ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG))),
            seed=args.seed,
            split_name=split_name,
        )
        rl_induced = evaluate_induced_seld_local(
            rollout_dir=rl_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task852_{split_name}",
            oracle_suffix_tag=f"task852_student_gate_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "rl_induced"),
            feat_label_root=feat_cache_root,
        )
        oracle_gate_induced = evaluate_induced_seld_local(
            rollout_dir=oracle_gate_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task852_{split_name}",
            oracle_suffix_tag=f"task852_oracle_gate_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "oracle_gate_induced"),
            feat_label_root=feat_cache_root,
        )
        teacher_induced = evaluate_induced_seld_local(
            rollout_dir=teacher_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task852_{split_name}",
            oracle_suffix_tag=f"task852_dual_teacher_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "dual_teacher_induced"),
            feat_label_root=feat_cache_root,
        )
        fixed_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task852_{split_name}",
            oracle_suffix_tag=f"task852_fixed_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "fixed_induced"),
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
            "oracle_gate_selector_seld": float(oracle_gate_induced["SELD"]),
            "dual_teacher_seld": float(teacher_induced["SELD"]),
            "fixed_yaw0_seld": float(fixed_induced["SELD"]),
            "gap_vs_fixed_yaw0": float(rl_induced["SELD"] - fixed_induced["SELD"]),
            "gap_vs_oracle_gate_selector": float(rl_induced["SELD"] - oracle_gate_induced["SELD"]),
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
            "oracle_gate_selector_alignment": float(oracle_gate_stats["mean_oracle_alignment"]),
            "dual_teacher_alignment": float(teacher_stats["mean_oracle_alignment"]),
            "fixed_oracle_alignment": float(fixed_stats.get("mean_oracle_alignment", 0.0)),
            "dominant_first_three_prefix": rl_stats.get("dominant_first_three_prefix"),
            "dominant_first_three_prefix_rate": float(rl_stats.get("dominant_first_three_prefix_rate", 0.0)),
            "action_histogram": rl_stats["action_histogram"],
        }
        rows.append(row)
        summaries[split_name] = {
            "rl_induced": rl_induced,
            "oracle_gate_selector_induced": oracle_gate_induced,
            "dual_teacher_induced": teacher_induced,
            "fixed_induced": fixed_induced,
            "rl_rollout_stats": rl_stats,
            "oracle_gate_selector_rollout_stats": oracle_gate_stats,
            "dual_teacher_rollout_stats": teacher_stats,
            "fixed_rollout_stats": fixed_stats,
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
    parser = argparse.ArgumentParser(description="Task852 gate-only distill pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-dataset")
    p_build.add_argument("--simulator-path", required=True)
    p_build.add_argument("--dual-teacher-path", required=True)
    p_build.add_argument("--selector-checkpoint-path", required=True)
    p_build.add_argument("--output-path", required=True)
    p_build.add_argument("--summary-json", default="")
    p_build.add_argument("--device", default="cpu")
    p_build.add_argument("--pos-sample-weight", type=float, default=4.0)
    p_build.add_argument("--neg-sample-weight", type=float, default=1.0)
    p_build.add_argument("--gain-scale", type=float, default=50.0)

    p_train = sub.add_parser("train")
    p_train.add_argument("--dataset-path", required=True)
    p_train.add_argument("--simulator-path", required=True)
    p_train.add_argument("--dual-teacher-path", required=True)
    p_train.add_argument("--selector-checkpoint-path", required=True)
    p_train.add_argument("--teacher-task-id", default="612")
    p_train.add_argument("--evaluator-job-id", default="oracle612")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--hidden-dim", type=int, default=128)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--max-epochs", type=int, default=20)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--gate-loss-weight", type=float, default=1.0)
    p_train.add_argument("--gain-loss-weight", type=float, default=0.5)
    p_train.add_argument("--gate-focal-gamma", type=float, default=2.0)
    p_train.add_argument("--gate-threshold", type=float, default=0.5)
    p_train.add_argument("--gate-threshold-values", type=str, default="0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7")
    p_train.add_argument("--cooldown-steps", type=int, default=1)
    p_train.add_argument("--gate-proposal-gap-min-deg", type=float, default=20.0)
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
