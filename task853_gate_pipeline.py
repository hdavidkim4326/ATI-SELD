import argparse
import csv
import json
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
    evaluate_induced_seld_local,
    extract_seld_scalar,
    load_simulator,
    parse_initial_yaw_choices_deg,
    read_ref_summary,
    resolve_initial_yaw_for_eval,
    set_seed,
    write_fixed_rollout_csv,
)
from task851_selector_pipeline import (
    default_dual_teacher_path,
    default_strong_simulator_path,
    load_dual_teacher_payload,
    load_checkpoint as load_selector_checkpoint,
    rollout_dual_teacher_on_files,
    rollout_student_selector_with_oracle_gate,
    write_summary_md,
)
from task852_gate_dataset import build_gate_feature_vector
from task852_gate_pipeline import (
    action_sequence_stats,
    compute_rollout_teacher_metrics,
    ensure_dir,
    parse_split_list,
    parse_threshold_values,
)
from task850_features import build_step_feature, standardize_feature_matrix
from task853_gate_dataset import (
    build_no_regret_gate_dataset_from_selector,
    save_no_regret_gate_dataset_payload,
)
from task853_gate_model import Task853NoRegretGateModel


class Task853GateDataset(Dataset):
    def __init__(self, samples):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            "features": torch.from_numpy(np.asarray(sample["features"], dtype=np.float32)),
            "gate_target": torch.tensor(float(sample["gate_target"]), dtype=torch.float32),
            "proposal_advantage": torch.tensor(float(sample["proposal_advantage"]), dtype=torch.float32),
            "sample_weight": torch.tensor(float(sample["sample_weight"]), dtype=torch.float32),
        }


def load_dataset_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def masked_bce_with_logits(logits, targets, sample_weight, pos_weight=None, focal_gamma=0.0):
    pos_weight_tensor = None if pos_weight is None else torch.as_tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none", pos_weight=pos_weight_tensor)
    if float(focal_gamma) > 0.0:
        prob = torch.sigmoid(logits.float())
        pt = targets.float() * prob + (1.0 - targets.float()) * (1.0 - prob)
        loss = loss * torch.pow(torch.clamp(1.0 - pt, min=0.0), float(focal_gamma))
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(loss * sample_weight.float()) / denom


def weighted_adv_regression_loss(pred, target, sample_weight):
    loss = F.smooth_l1_loss(pred.float(), target.float(), reduction="none")
    denom = torch.clamp(sample_weight.sum(), min=1.0)
    return torch.sum(loss * sample_weight.float()) / denom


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


def evaluate_teacher_forced(model, loader, threshold=0.0, device="cpu"):
    model.eval()
    prob_all = []
    target_all = []
    adv_pred_all = []
    adv_target_all = []
    total_gate_loss = 0.0
    total_adv_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            gate_target = batch["gate_target"].to(device)
            adv_target = batch["proposal_advantage"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out["gate_logits"], gate_target, sample_weight)
            adv_loss = weighted_adv_regression_loss(out["adv_pred"], adv_target, sample_weight)
            total_gate_loss += float(gate_loss.detach().cpu().item())
            total_adv_loss += float(adv_loss.detach().cpu().item())
            batches += 1
            prob_all.append(torch.sigmoid(out["gate_logits"]).detach().cpu().numpy())
            target_all.append(gate_target.detach().cpu().numpy())
            adv_pred_all.append(out["adv_pred"].detach().cpu().numpy())
            adv_target_all.append(adv_target.detach().cpu().numpy())
    prob = np.concatenate(prob_all, axis=0) if prob_all else np.zeros((0,), dtype=np.float32)
    target = np.concatenate(target_all, axis=0) if target_all else np.zeros((0,), dtype=np.float32)
    adv_pred = np.concatenate(adv_pred_all, axis=0) if adv_pred_all else np.zeros((0,), dtype=np.float32)
    adv_target = np.concatenate(adv_target_all, axis=0) if adv_target_all else np.zeros((0,), dtype=np.float32)
    stats = compute_gate_stats(prob, target, threshold=0.5)
    mae = float(np.mean(np.abs(adv_pred - adv_target))) if adv_pred.size else 0.0
    pos_mask = target >= 0.5
    pos_mae = float(np.mean(np.abs(adv_pred[pos_mask] - adv_target[pos_mask]))) if np.any(pos_mask) else 0.0
    pred_positive_rate = float(np.mean(adv_pred >= float(threshold))) if adv_pred.size else 0.0
    stats.update(
        {
            "gate_loss": float(total_gate_loss / max(batches, 1)),
            "adv_loss": float(total_adv_loss / max(batches, 1)),
            "adv_mae": mae,
            "adv_mae_pos": pos_mae,
            "mean_gate_prob": float(np.mean(prob)) if prob.size else 0.0,
            "mean_adv_pred": float(np.mean(adv_pred)) if adv_pred.size else 0.0,
            "mean_adv_target": float(np.mean(adv_target)) if adv_target.size else 0.0,
            "pred_positive_rate_at_threshold": pred_positive_rate,
        }
    )
    return stats


def rollout_student_no_regret_gate_with_frozen_selector(
    sim_payload,
    dual_teacher_payload,
    selector_ckpt,
    selector_model,
    gate_model,
    gate_scaler,
    file_ids,
    rollout_dir=None,
    gate_threshold=0.0,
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
    action_ids_nonhold = np.asarray(dual_teacher_payload["selector_action_ids_nonhold"], dtype=np.int64)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    gate_probs = []
    pred_adv_vals = []
    oracle_gate_positive = []
    for file_id in file_ids:
        if file_id not in dual_teacher_payload["files"]:
            continue
        sim_file_payload = sim_payload["files"][file_id]
        teacher_file_payload = dual_teacher_payload["files"][file_id]
        prev_yaws = np.asarray(sim_file_payload["task640_prev_yaw_rad"], dtype=np.float32)
        utility_full = np.asarray(sim_file_payload["task640_action_utilities_raw"], dtype=np.float32)
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
        )
        current_yaw = np.deg2rad(initial_yaw_deg)
        cooldown = 0
        file_action_labels = []
        file_yaw_schedule = []
        num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
        for local_seg_idx in range(num_segments):
            base_feat_raw, aux = build_step_feature(sim_file_payload, local_seg_idx, float(current_yaw), prev_gate_flag=0.0)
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
                pred_adv = float(gate_out["adv_pred"][0].detach().cpu().item())
            gate_probs.append(gate_prob)
            pred_adv_vals.append(pred_adv)
            proposal_gap_deg = float(gate_meta["proposal_gap_deg"])
            update = bool((pred_adv >= float(gate_threshold)) and (cooldown <= 0) and (proposal_gap_deg >= float(gate_proposal_gap_min_deg)))
            if update:
                current_yaw = float(gate_meta["proposal_yaw_rad"])
                pred_idx = int(gate_meta["proposal_idx"])
                label = f"yaw{action_values_deg[pred_idx]:+g}"
                cooldown = int(cooldown_steps)
            else:
                label = "hold"
                cooldown = max(int(cooldown) - 1, 0)
            proposal_action_id = int(action_ids_nonhold[int(gate_meta["proposal_idx"])])
            hold_value = float(utility_full[local_seg_idx, prev_idx, 0])
            proposal_value = float(utility_full[local_seg_idx, prev_idx, proposal_action_id])
            oracle_gate_positive.append(1 if (proposal_value - hold_value) >= float(gate_threshold) else 0)
            file_action_labels.append(label)
            file_yaw_schedule.append(float(current_yaw))
        yaw_arr = np.asarray(file_yaw_schedule, dtype=np.float32)
        action_label_sequences.append(file_action_labels)
        yaw_sequences.append(yaw_arr)
        initial_yaw_degs.append(float(initial_yaw_deg))
        teacher_metrics = compute_rollout_teacher_metrics(sim_file_payload, yaw_arr, action_values_deg)
        oracle_align_vals.append(float(teacher_metrics["mean_oracle_alignment"]))
        oracle_mae_vals.append(float(teacher_metrics["mean_target_yaw_mae_deg"]))
        static_adv_vals.append(float(teacher_metrics["static_advantage"]))
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats["mean_oracle_alignment"] = float(np.mean(oracle_align_vals)) if oracle_align_vals else 0.0
    stats["mean_target_yaw_mae_deg"] = float(np.mean(oracle_mae_vals)) if oracle_mae_vals else 0.0
    stats["mean_static_advantage"] = float(np.mean(static_adv_vals)) if static_adv_vals else 0.0
    stats["mean_gate_prob"] = float(np.mean(gate_probs)) if gate_probs else 0.0
    stats["mean_pred_advantage"] = float(np.mean(pred_adv_vals)) if pred_adv_vals else 0.0
    stats["oracle_gate_positive_rate"] = float(np.mean(np.asarray(oracle_gate_positive, dtype=np.float32))) if oracle_gate_positive else 0.0
    return stats


def build_dataset_cmd(args):
    device = pick_device(args.device)
    sim_payload = load_simulator(args.simulator_path)
    dual_teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    selector_ckpt, selector_model = load_selector_checkpoint(args.selector_checkpoint_path, device=device)
    payload = build_no_regret_gate_dataset_from_selector(
        sim_payload,
        dual_teacher_payload,
        selector_model=selector_model,
        selector_scaler=selector_ckpt["scaler"],
        action_values_deg=selector_ckpt["selector_action_values_deg"],
        action_ids_nonhold=dual_teacher_payload["selector_action_ids_nonhold"],
        pos_weight=args.pos_sample_weight,
        neg_weight=args.neg_sample_weight,
        gain_scale=args.gain_scale,
        margin_scale=args.margin_scale,
        top1_prob_scale=args.top1_prob_scale,
        adv_threshold=args.adv_threshold,
        device=device,
    )
    payload["meta"]["selector_checkpoint_path"] = str(args.selector_checkpoint_path)
    ensure_dir(os.path.dirname(args.output_path))
    save_no_regret_gate_dataset_payload(args.output_path, payload)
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
    device = pick_device(args.device)
    selector_ckpt, selector_model = load_selector_checkpoint(args.selector_checkpoint_path, device=device)
    action_values_deg = tuple(float(v) for v in selector_ckpt["selector_action_values_deg"])
    train_ds = Task853GateDataset(dataset_payload["train_samples"])
    val_ds = Task853GateDataset(dataset_payload["val_samples"])
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    selector_model.to(device).eval()
    model = Task853NoRegretGateModel(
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
        train_adv_loss = 0.0
        batches = 0
        for batch in train_loader:
            x = batch["features"].to(device)
            gate_target = batch["gate_target"].to(device)
            adv_target = batch["proposal_advantage"].to(device)
            sample_weight = batch["sample_weight"].to(device)
            out = model(x)
            gate_loss = masked_bce_with_logits(out["gate_logits"], gate_target, sample_weight, pos_weight=pos_weight, focal_gamma=args.gate_focal_gamma)
            adv_loss = weighted_adv_regression_loss(out["adv_pred"], adv_target, sample_weight)
            loss = float(args.gate_loss_weight) * gate_loss + float(args.adv_loss_weight) * adv_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            optimizer.step()
            train_gate_loss += float(gate_loss.detach().cpu().item())
            train_adv_loss += float(adv_loss.detach().cpu().item())
            batches += 1

        best_threshold = None
        best_threshold_stats = None
        best_key = None
        for threshold in threshold_candidates:
            rl_stats = rollout_student_no_regret_gate_with_frozen_selector(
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

        teacher_forced = evaluate_teacher_forced(model, val_loader, threshold=best_threshold, device=device)
        rl_stats = best_threshold_stats or {}
        metric = (
            float(rl_stats.get("mean_static_advantage", 0.0)),
            float(rl_stats.get("mean_oracle_alignment", 0.0)),
            -abs(float(rl_stats.get("update_rate", 0.0)) - float(rl_stats.get("oracle_gate_positive_rate", 0.0))),
        )
        row = {
            "epoch": int(epoch),
            "train_gate_loss": float(train_gate_loss / max(batches, 1)),
            "train_adv_loss": float(train_adv_loss / max(batches, 1)),
            "val_gate_loss": float(teacher_forced["gate_loss"]),
            "val_adv_loss": float(teacher_forced["adv_loss"]),
            "val_gate_precision": float(teacher_forced["precision"]),
            "val_gate_recall": float(teacher_forced["recall"]),
            "val_gate_f1": float(teacher_forced["f1"]),
            "val_adv_mae": float(teacher_forced["adv_mae"]),
            "val_adv_mae_pos": float(teacher_forced["adv_mae_pos"]),
            "val_threshold": float(best_threshold),
            "val_rollout_static_advantage": float(rl_stats.get("mean_static_advantage", 0.0)),
            "val_rollout_oracle_alignment": float(rl_stats.get("mean_oracle_alignment", 0.0)),
            "val_rollout_target_yaw_mae_deg": float(rl_stats.get("mean_target_yaw_mae_deg", 0.0)),
            "val_rollout_hold_ratio": float(rl_stats.get("hold_ratio", 0.0)),
            "val_rollout_update_rate": float(rl_stats.get("update_rate", 0.0)),
            "val_rollout_oracle_gate_positive_rate": float(rl_stats.get("oracle_gate_positive_rate", 0.0)),
            "val_rollout_mean_gate_prob": float(rl_stats.get("mean_gate_prob", 0.0)),
            "val_rollout_mean_pred_advantage": float(rl_stats.get("mean_pred_advantage", 0.0)),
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
                "selector_action_ids_nonhold": list(dataset_payload["meta"]["selector_action_ids_nonhold"]),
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
    model = Task853NoRegretGateModel(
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
        rl_rollout_dir = os.path.join(args.eval_root, split_name, "student_noregret_gate_selector_rollouts")
        oracle_gate_rollout_dir = os.path.join(args.eval_root, split_name, "oracle_gate_selector_rollouts")
        teacher_rollout_dir = os.path.join(args.eval_root, split_name, "dual_teacher_rollouts")
        fixed_rollout_dir = os.path.join(args.eval_root, split_name, "fixed_yaw0_rollouts")
        feat_cache_root = os.path.join(args.eval_root, split_name, "_feat_label_cache")
        rl_stats = rollout_student_no_regret_gate_with_frozen_selector(
            sim_payload,
            dual_teacher_payload,
            selector_ckpt,
            selector_model,
            gate_model,
            gate_scaler,
            file_ids,
            rollout_dir=rl_rollout_dir,
            gate_threshold=float(gate_ckpt.get("gate_threshold", 0.0)),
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
            subset_tag=f"task853_{split_name}",
            oracle_suffix_tag=f"task853_student_gate_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "rl_induced"),
            feat_label_root=feat_cache_root,
        )
        oracle_gate_induced = evaluate_induced_seld_local(
            rollout_dir=oracle_gate_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task853_{split_name}",
            oracle_suffix_tag=f"task853_oracle_gate_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "oracle_gate_induced"),
            feat_label_root=feat_cache_root,
        )
        teacher_induced = evaluate_induced_seld_local(
            rollout_dir=teacher_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task853_{split_name}",
            oracle_suffix_tag=f"task853_dual_teacher_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "dual_teacher_induced"),
            feat_label_root=feat_cache_root,
        )
        fixed_induced = evaluate_induced_seld_local(
            rollout_dir=fixed_rollout_dir,
            evaluator_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            subset_file_ids=file_ids,
            subset_tag=f"task853_{split_name}",
            oracle_suffix_tag=f"task853_fixed_{split_name}",
            induced_output_dir=os.path.join(args.eval_root, split_name, "fixed_induced"),
            feat_label_root=feat_cache_root,
        )
        refs = {
            "task640v2_ref": os.path.join(os.path.dirname(os.path.abspath(__file__)), f"results_l2/task640_imitation/task640v2_both_{split_name}_t{args.teacher_task_id}/summary.json"),
            "task702_ref": os.path.join(os.path.dirname(os.path.abspath(__file__)), f"results_l2/task702_eval/task702_{split_name}_t{args.teacher_task_id}/summary.json"),
        }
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
            "rl_pred_advantage_mean": float(rl_stats["mean_pred_advantage"]),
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
    summary = {"checkpoint_path": args.checkpoint_path, "comparison_rows": rows, "summaries": summaries}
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
    parser = argparse.ArgumentParser(description="Task853 no-regret gate pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-dataset")
    p_build.add_argument("--simulator-path", required=True)
    p_build.add_argument("--dual-teacher-path", required=True)
    p_build.add_argument("--selector-checkpoint-path", required=True)
    p_build.add_argument("--output-path", required=True)
    p_build.add_argument("--summary-json", default="")
    p_build.add_argument("--device", default="cpu")
    p_build.add_argument("--pos-sample-weight", type=float, default=3.0)
    p_build.add_argument("--neg-sample-weight", type=float, default=1.0)
    p_build.add_argument("--gain-scale", type=float, default=50.0)
    p_build.add_argument("--margin-scale", type=float, default=10.0)
    p_build.add_argument("--top1-prob-scale", type=float, default=5.0)
    p_build.add_argument("--adv-threshold", type=float, default=0.002)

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
    p_train.add_argument("--adv-loss-weight", type=float, default=1.0)
    p_train.add_argument("--gate-focal-gamma", type=float, default=2.0)
    p_train.add_argument("--gate-threshold", type=float, default=0.0)
    p_train.add_argument("--gate-threshold-values", type=str, default="-0.02,-0.01,-0.005,0.0,0.002,0.005,0.01,0.02,0.03")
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
