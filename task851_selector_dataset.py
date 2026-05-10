import math
from collections import Counter

import numpy as np
import torch

from task850_dataset import load_dual_teacher_payload
from task850_features import build_step_feature, feature_name_list, standardize_feature_matrix


def build_selector_state_sample(
    file_id,
    sim_file_payload,
    teacher_file_payload,
    seg_idx,
    prev_idx,
    current_yaw_rad,
    action_values_deg,
    selector_gate_positive_weight=1.5,
    selector_non_gate_weight=0.25,
    selector_min_gain=0.0,
    gain_scale=20.0,
    margin_scale=20.0,
    top1_prob_scale=0.0,
    selector_min_margin=0.0,
    selector_min_top1_prob=0.0,
    selector_max_entropy=1.0,
    selector_drop_non_gate=False,
):
    seg_idx = int(seg_idx)
    prev_idx = int(prev_idx)
    silence_hold = int(np.asarray(teacher_file_payload["teacher_is_silence_hold"], dtype=np.int64)[seg_idx])
    if silence_hold:
        return None
    gate_label = int(np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)[seg_idx, prev_idx])
    gate_gain = float(np.asarray(teacher_file_payload["gate_best_switch_gain"], dtype=np.float32)[seg_idx, prev_idx])
    if gate_label <= 0 and gate_gain <= float(selector_min_gain):
        return None

    feat, _ = build_step_feature(sim_file_payload, seg_idx, float(current_yaw_rad), prev_gate_flag=0.0)
    soft_target = np.asarray(teacher_file_payload["selector_soft_target"], dtype=np.float32)[seg_idx, prev_idx]
    soft_sum = float(np.sum(soft_target))
    if soft_sum > 0.0:
        soft_target = soft_target / soft_sum
    else:
        soft_target = np.full((len(action_values_deg),), 1.0 / max(len(action_values_deg), 1), dtype=np.float32)
    hard_target = int(np.asarray(teacher_file_payload["selector_top1_nonhold_idx"], dtype=np.int64)[seg_idx, prev_idx])
    target_yaw_rad = float(np.asarray(teacher_file_payload["selector_top1_yaw_rad"], dtype=np.float32)[seg_idx, prev_idx])
    selector_margin = float(np.asarray(teacher_file_payload["selector_top1_margin"], dtype=np.float32)[seg_idx, prev_idx])
    selector_entropy = float(np.asarray(teacher_file_payload["selector_entropy"], dtype=np.float32)[seg_idx, prev_idx])
    selector_top1_prob = float(np.max(soft_target)) if soft_target.size else 0.0

    if gate_label > 0:
        if (
            gate_gain < float(selector_min_gain)
            or selector_margin < float(selector_min_margin)
            or selector_top1_prob < float(selector_min_top1_prob)
            or selector_entropy > float(selector_max_entropy)
        ):
            return None
    elif bool(selector_drop_non_gate):
        return None

    weight = float(selector_gate_positive_weight if gate_label > 0 else selector_non_gate_weight)
    weight *= 1.0 + float(gain_scale) * max(gate_gain, 0.0)
    weight *= 1.0 + float(margin_scale) * max(selector_margin, 0.0)
    weight *= 1.0 + float(top1_prob_scale) * max(selector_top1_prob - float(selector_min_top1_prob), 0.0)

    return {
        "file_id": str(file_id),
        "split": str(sim_file_payload["split"]),
        "segment_idx": int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64)[seg_idx]),
        "local_seg_idx": int(seg_idx),
        "prev_idx": int(prev_idx),
        "current_yaw_rad": float(current_yaw_rad),
        "current_yaw_deg": float(math.degrees(float(current_yaw_rad))),
        "features": np.asarray(feat, dtype=np.float32),
        "selector_target": int(hard_target),
        "selector_soft_target": np.asarray(soft_target, dtype=np.float32),
        "selector_weight": float(weight),
        "teacher_gate_label": int(gate_label),
        "teacher_gate_gain": float(gate_gain),
        "selector_target_yaw_rad": float(target_yaw_rad),
        "selector_target_yaw_deg": float(math.degrees(float(target_yaw_rad))),
        "selector_target_margin": float(selector_margin),
        "selector_top1_prob": float(selector_top1_prob),
        "selector_entropy": float(selector_entropy),
    }


def compute_feature_scaler(samples):
    mats = [np.asarray(sample["features"], dtype=np.float32) for sample in samples if np.asarray(sample["features"]).size]
    if not mats:
        raise RuntimeError("no training selector samples available to compute scaler")
    mat = np.stack(mats, axis=0)
    return {
        "mean": np.asarray(np.mean(mat, axis=0), dtype=np.float32),
        "std": np.asarray(np.std(mat, axis=0), dtype=np.float32),
    }


def apply_scaler_to_samples(samples, mean, std):
    out = []
    for sample in samples:
        cloned = dict(sample)
        cloned["features"] = standardize_feature_matrix(np.asarray(sample["features"], dtype=np.float32)[np.newaxis, :], mean, std)[0]
        out.append(cloned)
    return out


def summarize_selector_samples(samples, action_values_deg):
    hard_targets = np.asarray([int(s["selector_target"]) for s in samples], dtype=np.int64) if samples else np.zeros((0,), dtype=np.int64)
    weights = np.asarray([float(s["selector_weight"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    gate_labels = np.asarray([int(s["teacher_gate_label"]) for s in samples], dtype=np.int64) if samples else np.zeros((0,), dtype=np.int64)
    gate_gain = np.asarray([float(s["teacher_gate_gain"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    margin = np.asarray([float(s["selector_target_margin"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    top1_prob = np.asarray([float(s["selector_top1_prob"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    entropy = np.asarray([float(s["selector_entropy"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    current_hist = Counter(f"{float(s['current_yaw_deg']):.1f}" for s in samples)
    class_hist = Counter(int(x) for x in hard_targets.tolist())
    class_hist_named = {}
    for idx, count in sorted(class_hist.items()):
        yaw_deg = float(action_values_deg[int(idx)])
        class_hist_named[f"{idx}:{yaw_deg:+.1f}"] = int(count)
    return {
        "num_samples": int(len(samples)),
        "gate_positive_rate": float(np.mean(gate_labels > 0)) if gate_labels.size else 0.0,
        "mean_weight": float(np.mean(weights)) if weights.size else 0.0,
        "mean_gate_gain": float(np.mean(gate_gain)) if gate_gain.size else 0.0,
        "mean_selector_margin": float(np.mean(margin)) if margin.size else 0.0,
        "p90_selector_margin": float(np.quantile(margin, 0.9)) if margin.size else 0.0,
        "mean_selector_top1_prob": float(np.mean(top1_prob)) if top1_prob.size else 0.0,
        "mean_selector_entropy": float(np.mean(entropy)) if entropy.size else 0.0,
        "class_histogram": class_hist_named,
        "current_yaw_hist": {str(k): int(v) for k, v in sorted(current_hist.items())},
    }


def build_selector_dataset_from_dual_teacher(
    sim_payload,
    teacher_payload,
    selector_gate_positive_weight=1.5,
    selector_non_gate_weight=0.25,
    selector_min_gain=0.0,
    gain_scale=20.0,
    margin_scale=20.0,
    top1_prob_scale=0.0,
    selector_min_margin=0.0,
    selector_min_top1_prob=0.0,
    selector_max_entropy=1.0,
    selector_drop_non_gate=False,
):
    action_values_deg = tuple(float(v) for v in teacher_payload.get("selector_action_yaw_deg_nonhold", []))
    if not action_values_deg:
        raise RuntimeError("dual teacher payload missing selector_action_yaw_deg_nonhold")
    teacher_files = teacher_payload["files"]
    train_samples = []
    val_samples = []
    feature_names = None

    for split_name, file_ids, sink in [
        ("train", sim_payload.get("train_file_ids", []), train_samples),
        ("val", sim_payload.get("val_file_ids", []), val_samples),
    ]:
        for file_id in file_ids:
            if file_id not in teacher_files:
                continue
            sim_file_payload = sim_payload["files"][file_id]
            teacher_file_payload = teacher_files[file_id]
            prev_yaws = np.asarray(sim_file_payload["task640_prev_yaw_rad"], dtype=np.float32)
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            for seg_idx in range(num_segments):
                for prev_idx, current_yaw_rad in enumerate(prev_yaws.tolist()):
                    sample = build_selector_state_sample(
                        file_id,
                        sim_file_payload,
                        teacher_file_payload,
                        seg_idx=seg_idx,
                        prev_idx=prev_idx,
                        current_yaw_rad=float(current_yaw_rad),
                        action_values_deg=action_values_deg,
                        selector_gate_positive_weight=float(selector_gate_positive_weight),
                        selector_non_gate_weight=float(selector_non_gate_weight),
                        selector_min_gain=float(selector_min_gain),
                        gain_scale=float(gain_scale),
                        margin_scale=float(margin_scale),
                        top1_prob_scale=float(top1_prob_scale),
                        selector_min_margin=float(selector_min_margin),
                        selector_min_top1_prob=float(selector_min_top1_prob),
                        selector_max_entropy=float(selector_max_entropy),
                        selector_drop_non_gate=bool(selector_drop_non_gate),
                    )
                    if sample is None:
                        continue
                    if feature_names is None:
                        context_dim = int(np.asarray(sim_file_payload["context_table"], dtype=np.float32).shape[-1])
                        score_dim = int(np.asarray(sim_file_payload["score_table"], dtype=np.float32).shape[-1])
                        feature_names = feature_name_list(context_dim, score_dim)
                    sink.append(sample)

    scaler = compute_feature_scaler(train_samples)
    train_samples = apply_scaler_to_samples(train_samples, scaler["mean"], scaler["std"])
    val_samples = apply_scaler_to_samples(val_samples, scaler["mean"], scaler["std"])

    payload = {
        "meta": {
            "dataset_mode": "selector_only_distill_v2",
            "input_dim": int(train_samples[0]["features"].shape[0] if train_samples else val_samples[0]["features"].shape[0]),
            "selector_action_values_deg": list(action_values_deg),
            "feature_names": list(feature_names or []),
            "teacher_source": teacher_payload.get("teacher_source", "dual_teacher"),
            "simulator_teacher_task_id": str(sim_payload.get("teacher_task_id", "612")),
            "simulator_meta": dict(sim_payload.get("meta", {})),
            "train_file_ids": list(sim_payload.get("train_file_ids", [])),
            "val_file_ids": list(sim_payload.get("val_file_ids", [])),
            "selector_gate_positive_weight": float(selector_gate_positive_weight),
            "selector_non_gate_weight": float(selector_non_gate_weight),
            "selector_min_gain": float(selector_min_gain),
            "gain_scale": float(gain_scale),
            "margin_scale": float(margin_scale),
            "top1_prob_scale": float(top1_prob_scale),
            "selector_min_margin": float(selector_min_margin),
            "selector_min_top1_prob": float(selector_min_top1_prob),
            "selector_max_entropy": float(selector_max_entropy),
            "selector_drop_non_gate": bool(selector_drop_non_gate),
        },
        "scaler": {
            "mean": scaler["mean"],
            "std": scaler["std"],
        },
        "train_samples": train_samples,
        "val_samples": val_samples,
        "train_summary": summarize_selector_samples(train_samples, action_values_deg),
        "val_summary": summarize_selector_samples(val_samples, action_values_deg),
    }
    return payload


def save_selector_dataset_payload(path, payload):
    torch.save(payload, path)
