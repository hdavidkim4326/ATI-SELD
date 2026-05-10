import math
from collections import Counter

import numpy as np
import torch

from task850_features import build_step_feature, standardize_feature_matrix
from task852_gate_dataset import build_gate_feature_vector


def compute_feature_scaler(samples):
    mats = [np.asarray(sample["features"], dtype=np.float32) for sample in samples if np.asarray(sample["features"]).size]
    if not mats:
        raise RuntimeError("no training hard-pruned gate samples available to compute scaler")
    mat = np.stack(mats, axis=0)
    return {
        "mean": np.asarray(np.mean(mat, axis=0), dtype=np.float32),
        "std": np.asarray(np.std(mat, axis=0), dtype=np.float32),
    }


def apply_scaler_to_samples(samples, mean, std):
    out = []
    for sample in samples:
        cloned = dict(sample)
        cloned["features"] = standardize_feature_matrix(
            np.asarray(sample["features"], dtype=np.float32)[np.newaxis, :], mean, std
        )[0]
        out.append(cloned)
    return out


def summarize_hard_pruned_gate_samples(samples):
    target = np.asarray([float(s["gate_target"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    proposal_adv = np.asarray([float(s["proposal_advantage"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    gate_gain = np.asarray([float(s["gate_gain"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    selector_margin = np.asarray([float(s["selector_margin"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    selector_top1_prob = np.asarray([float(s["selector_top1_prob"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    selector_entropy = np.asarray([float(s["selector_entropy"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    proposal_gap = np.asarray([float(s["proposal_gap_deg"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    weight = np.asarray([float(s["sample_weight"]) for s in samples], dtype=np.float32) if samples else np.zeros((0,), dtype=np.float32)
    proposal_hist = Counter(f"{float(s['proposal_yaw_deg']):+.1f}" for s in samples)
    current_hist = Counter(f"{float(s['current_yaw_deg']):+.1f}" for s in samples)
    return {
        "num_samples": int(len(samples)),
        "gate_positive_rate": float(np.mean(target > 0.5)) if target.size else 0.0,
        "mean_proposal_advantage": float(np.mean(proposal_adv)) if proposal_adv.size else 0.0,
        "p90_proposal_advantage": float(np.quantile(proposal_adv, 0.9)) if proposal_adv.size else 0.0,
        "mean_gate_gain": float(np.mean(gate_gain)) if gate_gain.size else 0.0,
        "mean_selector_margin": float(np.mean(selector_margin)) if selector_margin.size else 0.0,
        "mean_selector_top1_prob": float(np.mean(selector_top1_prob)) if selector_top1_prob.size else 0.0,
        "mean_selector_entropy": float(np.mean(selector_entropy)) if selector_entropy.size else 0.0,
        "mean_proposal_gap_deg": float(np.mean(proposal_gap)) if proposal_gap.size else 0.0,
        "mean_weight": float(np.mean(weight)) if weight.size else 0.0,
        "proposal_yaw_hist": {str(k): int(v) for k, v in sorted(proposal_hist.items())},
        "current_yaw_hist": {str(k): int(v) for k, v in sorted(current_hist.items())},
    }


def build_hard_pruned_gate_dataset_from_selector(
    sim_payload,
    dual_teacher_payload,
    selector_model,
    selector_scaler,
    action_values_deg,
    action_ids_nonhold,
    pos_sample_weight=4.0,
    neg_sample_weight=1.0,
    gain_scale=50.0,
    margin_scale=10.0,
    top1_prob_scale=10.0,
    pos_adv_min=0.01,
    pos_prob_min=0.55,
    pos_margin_min=0.01,
    pos_entropy_max=0.75,
    neg_adv_max=0.0,
    device="cpu",
):
    selector_model.eval()
    selector_mean = np.asarray(selector_scaler["mean"], dtype=np.float32)
    selector_std = np.asarray(selector_scaler["std"], dtype=np.float32)
    action_ids_nonhold = np.asarray(action_ids_nonhold, dtype=np.int64)
    train_samples = []
    val_samples = []
    sink_by_split = {"train": train_samples, "val": val_samples}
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
            utility_full = np.asarray(sim_file_payload["task640_action_utilities_raw"], dtype=np.float32)
            teacher_gate = np.asarray(teacher_file_payload["gate_label"], dtype=np.int64)
            teacher_gain = np.asarray(teacher_file_payload["gate_best_switch_gain"], dtype=np.float32)
            silence_hold = np.asarray(teacher_file_payload["teacher_is_silence_hold"], dtype=np.int64)
            num_segments = int(np.asarray(sim_file_payload["segment_idx"], dtype=np.int64).shape[0])
            for seg_idx in range(num_segments):
                for prev_idx, current_yaw_rad in enumerate(prev_yaws.tolist()):
                    base_feat_raw, _ = build_step_feature(sim_file_payload, seg_idx, float(current_yaw_rad), prev_gate_flag=0.0)
                    base_feat_std = standardize_feature_matrix(
                        np.asarray(base_feat_raw, dtype=np.float32)[np.newaxis, :], selector_mean, selector_std
                    )[0]
                    x = torch.from_numpy(base_feat_std).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = selector_model(x)
                        selector_logits = out["selector_logits"][0].detach().cpu().numpy()
                    feat, meta = build_gate_feature_vector(base_feat_std, float(current_yaw_rad), selector_logits, action_values_deg)
                    proposal_idx = int(meta["proposal_idx"])
                    proposal_action_id = int(action_ids_nonhold[proposal_idx])
                    hold_value = float(utility_full[seg_idx, prev_idx, 0])
                    proposal_value = float(utility_full[seg_idx, prev_idx, proposal_action_id])
                    proposal_advantage = float(proposal_value - hold_value)
                    is_positive = (
                        int(silence_hold[seg_idx]) == 0
                        and int(teacher_gate[seg_idx, prev_idx]) > 0
                        and proposal_advantage >= float(pos_adv_min)
                        and float(meta["selector_top1_prob"]) >= float(pos_prob_min)
                        and float(meta["selector_margin"]) >= float(pos_margin_min)
                        and float(meta["selector_entropy"]) <= float(pos_entropy_max)
                    )
                    is_negative = (
                        int(teacher_gate[seg_idx, prev_idx]) == 0
                        and proposal_advantage <= float(neg_adv_max)
                    )
                    if not is_positive and not is_negative:
                        continue
                    target = 1.0 if is_positive else 0.0
                    aux_gain = float(max(max(proposal_advantage, 0.0), float(teacher_gain[seg_idx, prev_idx]) if is_positive else 0.0))
                    weight = float(pos_sample_weight if is_positive else neg_sample_weight)
                    weight *= 1.0 + float(gain_scale) * max(proposal_advantage, 0.0)
                    weight *= 1.0 + float(margin_scale) * max(float(meta["selector_margin"]), 0.0)
                    weight *= 1.0 + float(top1_prob_scale) * max(float(meta["selector_top1_prob"]) - float(pos_prob_min), 0.0)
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
                            "gate_gain": float(aux_gain),
                            "proposal_advantage": float(proposal_advantage),
                            "sample_weight": float(weight),
                            "teacher_is_silence_hold": int(silence_hold[seg_idx]),
                            "proposal_idx": int(proposal_idx),
                            "proposal_action_id": int(proposal_action_id),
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
            "dataset_mode": "hard_pruned_gate_distill_v1",
            "input_dim": int(train_samples[0]["features"].shape[0] if train_samples else val_samples[0]["features"].shape[0]),
            "selector_action_values_deg": [float(v) for v in action_values_deg],
            "selector_action_ids_nonhold": [int(v) for v in action_ids_nonhold.tolist()],
            "selector_checkpoint_path": "",
            "teacher_source": str(dual_teacher_payload.get("teacher_source", "dual_teacher_v1")),
            "simulator_teacher_task_id": str(sim_payload.get("teacher_task_id", "612")),
            "train_file_ids": list(sim_payload.get("train_file_ids", [])),
            "val_file_ids": list(sim_payload.get("val_file_ids", [])),
            "pos_sample_weight": float(pos_sample_weight),
            "neg_sample_weight": float(neg_sample_weight),
            "gain_scale": float(gain_scale),
            "margin_scale": float(margin_scale),
            "top1_prob_scale": float(top1_prob_scale),
            "pos_adv_min": float(pos_adv_min),
            "pos_prob_min": float(pos_prob_min),
            "pos_margin_min": float(pos_margin_min),
            "pos_entropy_max": float(pos_entropy_max),
            "neg_adv_max": float(neg_adv_max),
        },
        "scaler": {"mean": scaler["mean"], "std": scaler["std"]},
        "train_samples": train_samples,
        "val_samples": val_samples,
        "train_summary": summarize_hard_pruned_gate_samples(train_samples),
        "val_summary": summarize_hard_pruned_gate_samples(val_samples),
    }
    return payload
