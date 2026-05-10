#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from collections import Counter

import numpy as np
import torch

from build_task63_dataset import pick_device
from task800_pipeline import (
    DEFAULT_INITIAL_YAW_CHOICES_DEG,
    DEFAULT_INITIAL_YAW_MODE,
    parse_initial_yaw_choices_deg,
    resolve_initial_yaw_for_eval,
)
from task850_features import build_step_feature, standardize_feature_matrix
from task851_selector_model import Task851SelectorModel


EPS = 1e-8


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def default_selector_checkpoint_path(teacher_task_id="612"):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    preferred = os.path.join(
        repo_root,
        f"results_l2/task851_selector_models/task851_selector_smallval_dualv1distill_t{teacher_task_id}/best.pt",
    )
    if os.path.exists(preferred):
        return preferred
    return os.path.join(
        repo_root,
        f"results_l2/task851_selector_models/task851_selector_smallval_dualv1distill_v3_t{teacher_task_id}/best.pt",
    )


def default_strong_simulator_path(run_mode="smallval", teacher_task_id="612"):
    repo_root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(
        repo_root,
        f"results_l2/task650_simulator/task650_{run_mode}_t{teacher_task_id}_strongabs/simulator.pt",
    )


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


def load_simulator(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def parse_split_names(text):
    values = []
    for token in str(text or "train,val").split(","):
        token = token.strip().lower()
        if token:
            values.append(token)
    if not values:
        values = ["train", "val"]
    out = []
    seen = set()
    for token in values:
        if token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def softmax_np(logits):
    logits = np.asarray(logits, dtype=np.float32)
    logits = logits - float(np.max(logits))
    prob = np.exp(logits)
    prob = prob / max(float(np.sum(prob)), EPS)
    return prob.astype(np.float32, copy=False)


def posterior_summary(prob, action_values_deg):
    prob = np.asarray(prob, dtype=np.float32)
    action_values_deg = np.asarray(action_values_deg, dtype=np.float32)
    yaw_rad = np.deg2rad(action_values_deg)
    exp_sin = float(np.sum(prob * np.sin(yaw_rad)))
    exp_cos = float(np.sum(prob * np.cos(yaw_rad)))
    expected_yaw_rad = float(math.atan2(exp_sin, exp_cos))
    entropy = float(-(prob * np.log(np.clip(prob, EPS, None))).sum())
    entropy_norm = float(entropy / max(math.log(max(int(prob.shape[0]), 2)), EPS))
    sort_idx = np.argsort(-prob)
    top1 = float(prob[sort_idx[0]]) if sort_idx.size else 0.0
    top2 = float(prob[sort_idx[1]]) if sort_idx.size > 1 else 0.0
    return {
        "expected_yaw_rad": expected_yaw_rad,
        "expected_yaw_deg": float(np.rad2deg(expected_yaw_rad)),
        "entropy_norm": float(np.clip(entropy_norm, 0.0, 1.0)),
        "top1_prob": top1,
        "top1_margin": top1 - top2,
        "sort_idx": sort_idx,
    }


def export_selector_l2(args):
    device = pick_device(args.device)
    ckpt, model = load_selector_checkpoint(args.selector_checkpoint_path, device=device)
    sim_payload = load_simulator(args.simulator_path)
    scaler_mean = np.asarray(ckpt["scaler"]["mean"], dtype=np.float32)
    scaler_std = np.asarray(ckpt["scaler"]["std"], dtype=np.float32)
    action_values_deg = tuple(float(v) for v in ckpt["selector_action_values_deg"])
    topk = max(1, min(int(args.topk), len(action_values_deg)))
    initial_yaw_mode = str(args.initial_yaw_mode or ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = tuple(
        float(v) for v in (
            parse_initial_yaw_choices_deg(args.initial_yaw_choices_deg)
            if args.initial_yaw_choices_deg
            else ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG))
        )
    )
    output_dir = os.path.abspath(args.output_dir)
    ensure_dir(output_dir)

    split_names = parse_split_names(args.splits)
    file_ids = []
    for split_name in split_names:
        if split_name == "train":
            file_ids.extend(sim_payload.get("train_file_ids", []))
        elif split_name == "val":
            file_ids.extend(sim_payload.get("val_file_ids", []))
        else:
            raise ValueError("unsupported split: {}".format(split_name))
    file_ids = sorted(set(str(file_id) for file_id in file_ids))

    top1_probs = []
    entropies = []
    margins = []
    expected_yaw_degs = []
    action_hist = Counter()
    split_hist = Counter()

    for file_id in file_ids:
        file_payload = sim_payload["files"][file_id]
        split_name = str(file_payload.get("split", "unknown"))
        split_hist[split_name] += 1
        csv_path = os.path.join(output_dir, f"{file_id}.csv")
        initial_yaw_deg = resolve_initial_yaw_for_eval(
            file_id,
            initial_yaw_mode,
            initial_yaw_choices_deg,
            seed=int(args.seed),
            split_name=split_name,
        )
        current_yaw = math.radians(float(initial_yaw_deg))
        with open(csv_path, "w", encoding="utf-8", newline="") as fid:
            writer = csv.writer(fid)
            header = [
                "file_id",
                "segment_idx",
                "start_label_frame",
                "start_time_s",
                "duration_frames",
                "split",
                "initial_yaw_deg",
                "current_yaw_in_deg",
                "expected_yaw_rad",
                "expected_yaw_deg",
                "top1_prob",
                "top1_margin",
                "entropy_norm",
                "topk_mass",
            ]
            for k_idx in range(1, topk + 1):
                header.extend([f"yaw_rad_{k_idx}", f"yaw_deg_{k_idx}", f"weight_{k_idx}"])
            writer.writerow(header)
            num_segments = int(np.asarray(file_payload["segment_idx"], dtype=np.int64).shape[0])
            for seg_idx in range(num_segments):
                feat, _ = build_step_feature(file_payload, seg_idx, current_yaw, prev_gate_flag=0.0)
                feat = standardize_feature_matrix(feat[np.newaxis, :], scaler_mean, scaler_std)[0]
                x = torch.from_numpy(feat).unsqueeze(0).to(device)
                with torch.no_grad():
                    out = model(x)
                    logits = out["selector_logits"][0].detach().cpu().numpy().astype(np.float32)
                prob = softmax_np(logits / max(float(args.posterior_temperature), EPS))
                summary = posterior_summary(prob, action_values_deg)
                sort_idx = summary["sort_idx"][:topk]
                topk_prob = np.asarray(prob[sort_idx], dtype=np.float32)
                topk_mass = float(np.sum(topk_prob))
                if topk_mass <= EPS:
                    topk_prob = np.zeros_like(topk_prob)
                    topk_prob[0] = 1.0
                    topk_mass = 1.0
                topk_weight = topk_prob / topk_mass
                row = [
                    file_id,
                    int(np.asarray(file_payload["segment_idx"], dtype=np.int64)[seg_idx]),
                    int(np.asarray(file_payload["start_label_frame"], dtype=np.int64)[seg_idx]),
                    f"{float(np.asarray(file_payload['start_time_s'], dtype=np.float32)[seg_idx]):.3f}",
                    int(np.asarray(file_payload["duration_frames"], dtype=np.int64)[seg_idx]),
                    split_name,
                    f"{float(initial_yaw_deg):.3f}",
                    f"{float(math.degrees(current_yaw)):.3f}",
                    f"{float(summary['expected_yaw_rad']):.6f}",
                    f"{float(summary['expected_yaw_deg']):.3f}",
                    f"{float(summary['top1_prob']):.6f}",
                    f"{float(summary['top1_margin']):.6f}",
                    f"{float(summary['entropy_norm']):.6f}",
                    f"{float(topk_mass):.6f}",
                ]
                for local_rank, action_idx in enumerate(sort_idx.tolist()):
                    yaw_deg = float(action_values_deg[int(action_idx)])
                    row.extend([
                        f"{float(math.radians(yaw_deg)):.6f}",
                        f"{yaw_deg:.3f}",
                        f"{float(topk_weight[local_rank]):.6f}",
                    ])
                while len(row) < len(header):
                    row.extend(["", "", ""])
                writer.writerow(row)

                expected_yaw_degs.append(float(summary["expected_yaw_deg"]))
                top1_probs.append(float(summary["top1_prob"]))
                entropies.append(float(summary["entropy_norm"]))
                margins.append(float(summary["top1_margin"]))
                action_hist[str(int(action_values_deg[int(sort_idx[0])]))] += 1
                if str(args.current_yaw_update_mode).strip().lower() == "top1":
                    current_yaw = math.radians(float(action_values_deg[int(sort_idx[0])]))
                else:
                    current_yaw = float(summary["expected_yaw_rad"])

    summary = {
        "selector_checkpoint_path": os.path.abspath(args.selector_checkpoint_path),
        "simulator_path": os.path.abspath(args.simulator_path),
        "output_dir": output_dir,
        "splits": split_names,
        "num_files": len(file_ids),
        "topk": int(topk),
        "posterior_temperature": float(args.posterior_temperature),
        "current_yaw_update_mode": str(args.current_yaw_update_mode),
        "initial_yaw_mode": str(initial_yaw_mode),
        "initial_yaw_choices_deg": list(initial_yaw_choices_deg),
        "avg_top1_prob": float(np.mean(top1_probs)) if top1_probs else 0.0,
        "avg_entropy_norm": float(np.mean(entropies)) if entropies else 0.0,
        "avg_top1_margin": float(np.mean(margins)) if margins else 0.0,
        "avg_expected_abs_yaw_deg": float(np.mean(np.abs(expected_yaw_degs))) if expected_yaw_degs else 0.0,
        "proposal_action_histogram_deg": dict(sorted(action_hist.items())),
        "file_split_histogram": dict(sorted(split_hist.items())),
    }
    if args.summary_json:
        ensure_dir(os.path.dirname(os.path.abspath(args.summary_json)))
        with open(args.summary_json, "w", encoding="utf-8") as fid:
            json.dump(summary, fid, ensure_ascii=False, indent=2)
    if args.summary_md:
        ensure_dir(os.path.dirname(os.path.abspath(args.summary_md)))
        with open(args.summary_md, "w", encoding="utf-8") as fid:
            fid.write("# Task860 Selector L2 Export\n\n")
            for key, value in summary.items():
                fid.write(f"- {key}: `{value}`\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_argparser():
    parser = argparse.ArgumentParser(description="Task860 selector posterior L2 exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export")
    p_export.add_argument("--selector-checkpoint-path", default="")
    p_export.add_argument("--simulator-path", default="")
    p_export.add_argument("--run-mode", default="smallval")
    p_export.add_argument("--teacher-task-id", default="612")
    p_export.add_argument("--output-dir", required=True)
    p_export.add_argument("--summary-json", default="")
    p_export.add_argument("--summary-md", default="")
    p_export.add_argument("--topk", type=int, default=2)
    p_export.add_argument("--posterior-temperature", type=float, default=1.0)
    p_export.add_argument("--current-yaw-update-mode", choices=("expected", "top1"), default="expected")
    p_export.add_argument("--initial-yaw-mode", default="")
    p_export.add_argument("--initial-yaw-choices-deg", default="")
    p_export.add_argument("--splits", default="train,val")
    p_export.add_argument("--device", default="auto")
    p_export.add_argument("--seed", type=int, default=7)
    p_export.set_defaults(func=cmd_export)
    return parser


def cmd_export(args):
    if not args.selector_checkpoint_path:
        args.selector_checkpoint_path = default_selector_checkpoint_path(args.teacher_task_id)
    if not args.simulator_path:
        args.simulator_path = default_strong_simulator_path(args.run_mode, args.teacher_task_id)
    if not os.path.exists(args.selector_checkpoint_path):
        raise FileNotFoundError(args.selector_checkpoint_path)
    if not os.path.exists(args.simulator_path):
        raise FileNotFoundError(args.simulator_path)
    export_selector_l2(args)


def main():
    parser = build_argparser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
