import math
from collections import Counter

import numpy as np
import torch

from task850_features import build_step_feature, standardize_feature_matrix


def softmax_np(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    z = x - float(np.max(x))
    exp = np.exp(z)
    return exp / np.clip(np.sum(exp), 1e-6, None)


def build_gate_feature_vector(base_feature_std, current_yaw_rad, selector_logits, action_values_deg):
    logits = np.asarray(selector_logits, dtype=np.float32)
    prob = softmax_np(logits)
    top_order = np.argsort(prob)[::-1]
    top1_idx = int(top_order[0]) if top_order.size else 0
    top1_prob = float(prob[top1_idx]) if prob.size else 0.0
    top2_prob = float(prob[top_order[1]]) if top_order.size > 1 else top1_prob
    margin = float(top1_prob - top2_prob)
    entropy = (
        float(-(prob * np.log(np.clip(prob, 1e-6, None))).sum() / max(math.log(max(int(prob.shape[0]), 2)), 1e-6))
        if prob.size
        else 0.0
    )
    proposal_yaw_deg = float(action_values_deg[top1_idx])
    proposal_yaw_rad = float(math.radians(proposal_yaw_deg))
    exp_sin = float(np.sum(prob * np.sin(np.radians(np.asarray(action_values_deg, dtype=np.float32))))) if prob.size else 0.0
    exp_cos = float(np.sum(prob * np.cos(np.radians(np.asarray(action_values_deg, dtype=np.float32))))) if prob.size else 1.0
    cur_deg = float(math.degrees(float(current_yaw_rad)))
    proposal_gap_deg = abs(cur_deg - proposal_yaw_deg)
    while proposal_gap_deg > 180.0:
        proposal_gap_deg -= 360.0
    proposal_gap_deg = abs(proposal_gap_deg)
    extras = np.asarray(
        [
            math.sin(proposal_yaw_rad),
            math.cos(proposal_yaw_rad),
            exp_sin,
            exp_cos,
            top1_prob,
            margin,
            entropy,
            proposal_gap_deg / 180.0,
        ],
        dtype=np.float32,
    )
    feat = np.concatenate([np.asarray(base_feature_std, dtype=np.float32), extras], axis=0).astype(np.float32, copy=False)
    meta = {
        "proposal_idx": int(top1_idx),
        "proposal_yaw_rad": float(proposal_yaw_rad),
        "proposal_yaw_deg": float(proposal_yaw_deg),
        "selector_top1_prob": float(top1_prob),
        "selector_margin": float(margin),
        "selector_entropy": float(entropy),
        "proposal_gap_deg": float(proposal_gap_deg),
    }
    return feat, meta


def compute_feature_scaler(samples):
    mats = [np.asarray(sample["features"], dtype=np.float32) for sample in samples if np.asarray(sample["features"]).size]
    if not mats:
        raise RuntimeError("no training gate samples available to compute scaler")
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


def summarize_gate_samples(samples):
    gate = np.asarray([float(s["gate_target"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    gain = np.asarray([float(s["gate_gain"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    weight = np.asarray([float(s["sample_weight"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    proposal_gap = np.asarray([float(s["proposal_gap_deg"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    proposal_hist = Counter(f"{float(s['proposal_yaw_deg']):+.1f}" for s in samples)
    current_hist = Counter(f"{float(s['current_yaw_deg']):+.1f}" for s in samples)
    return {
        "num_samples": int(len(samples)),
        "gate_positive_rate": float(np.mean(gate > 0.5)) if gate.size else 0.0,
        "mean_gate_gain": float(np.mean(gain)) if gain.size else 0.0,
        "p90_gate_gain": float(np.quantile(gain, 0.9)) if gain.size else 0.0,
        "mean_weight": float(np.mean(weight)) if weight.size else 0.0,
        "mean_proposal_gap_deg": float(np.mean(proposal_gap)) if proposal_gap.size else 0.0,
        "proposal_yaw_hist": {str(k): int(v) for k, v in sorted(proposal_hist.items())},
        "current_yaw_hist": {str(k): int(v) for k, v in sorted(current_hist.items())},
    }


def build_gate_dataset_from_selector(
    sim_payload,
    dual_teacher_payload,
    selector_model,
    selector_scaler,
    action_values_deg,
    pos_weight=4.0,
    neg_weight=1.0,
    gain_scale=50.0,
    device="cpu",
):
    selector_model.eval()
    selector_mean = np.asarray(selector_scaler["mean"], dtype=np.float32)
    selector_std = np.asarray(selector_scaler["std"], dtype=np.float32)
    train_samples = []
    val_samples = []
    sink_by_split = {
        "train": train_samples,
        "val": val_samples,
    }
    for split_name, file_ids in [
        ("train", list(sim_payload.get("train_file_ids", []))),
        ("val", list(sim_payload.get("val_file_ids", []))),
    ]:
        for file_id in file_ids:
            if file_id not in dual_teacher_payload["files"]:
                continue
            sim_file_payload = sim_payload["files"][file_id]
            teacher_file_payload = dual_teacher_payload["files"][file_id]
            prev_yaws = np.asarray(sim_file_payload["task640_prev_yaw_rad"], dtype=np.float32)
            gate_label = np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)
            gate_gain = np.asarray(teacher_file_payload["gate_best_switch_gain"], dtype=np.float32)
            silence_hold = np.asarray(teacher_file_payload["teacher_is_silence_hold"], dtype=np.int64)
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            for seg_idx in range(num_segments):
                for prev_idx, current_yaw_rad in enumerate(prev_yaws.tolist()):
                    base_feat_raw, _ = build_step_feature(sim_file_payload, seg_idx, float(current_yaw_rad), prev_gate_flag=0.0)
                    base_feat_std = standardize_feature_matrix(np.asarray(base_feat_raw, dtype=np.float32)[np.newaxis, :], selector_mean, selector_std)[0]
                    x = torch.from_numpy(base_feat_std).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = selector_model(x)
                        selector_logits = out["selector_logits"][0].detach().cpu().numpy()
                    feat, meta = build_gate_feature_vector(base_feat_std, float(current_yaw_rad), selector_logits, action_values_deg)
                    target = float(gate_label[seg_idx, prev_idx])
                    gain = float(max(gate_gain[seg_idx, prev_idx], 0.0))
                    weight = float(pos_weight if target > 0.5 else neg_weight)
                    weight *= 1.0 + float(gain_scale) * float(gain)
                    sink_by_split[split_name].append(
                        {
                            "file_id": str(file_id),
                            "split": split_name,
                            "segment_idx": int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64)[seg_idx]),
                            "local_seg_idx": int(seg_idx),
                            "prev_idx": int(prev_idx),
                            "current_yaw_rad": float(current_yaw_rad),
                            "current_yaw_deg": float(math.degrees(float(current_yaw_rad))),
                            "features": feat,
                            "gate_target": float(target),
                            "gate_gain": float(gain),
                            "sample_weight": float(weight),
                            "teacher_is_silence_hold": int(silence_hold[seg_idx]),
                            "proposal_idx": int(meta["proposal_idx"]),
                            "proposal_yaw_rad": float(meta["proposal_yaw_rad"]),
                            "proposal_yaw_deg": float(meta["proposal_yaw_deg"]),
                            "selector_top1_prob": float(meta["selector_top1_prob"]),
                            "selector_margin": float(meta["selector_margin"]),
                            "selector_entropy": float(meta["selector_entropy"]),
                            "proposal_gap_deg": float(meta["proposal_gap_deg"]),
                        }
                    )
    scaler = compute_feature_scaler(train_samples)
    train_samples = apply_scaler_to_samples(train_samples, scaler["mean"], scaler["std"])
    val_samples = apply_scaler_to_samples(val_samples, scaler["mean"], scaler["std"])
    payload = {
        "meta": {
            "dataset_mode": "gate_only_distill_v1",
            "input_dim": int(train_samples[0]["features"].shape[0] if train_samples else val_samples[0]["features"].shape[0]),
            "selector_action_values_deg": [float(v) for v in action_values_deg],
            "selector_checkpoint_path": "",
            "teacher_source": str(dual_teacher_payload.get("teacher_source", "dual_teacher_v1")),
            "simulator_teacher_task_id": str(sim_payload.get("teacher_task_id", "612")),
            "train_file_ids": list(sim_payload.get("train_file_ids", [])),
            "val_file_ids": list(sim_payload.get("val_file_ids", [])),
            "pos_weight": float(pos_weight),
            "neg_weight": float(neg_weight),
            "gain_scale": float(gain_scale),
        },
        "scaler": {
            "mean": scaler["mean"],
            "std": scaler["std"],
        },
        "train_samples": train_samples,
        "val_samples": val_samples,
        "train_summary": summarize_gate_samples(train_samples),
        "val_summary": summarize_gate_samples(val_samples),
    }
    return payload


def save_gate_dataset_payload(path, payload):
    torch.save(payload, path)
