import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from build_task63_dataset import pick_device
from task800_pipeline import (
    DEFAULT_INITIAL_YAW_CHOICES_DEG,
    DEFAULT_INITIAL_YAW_MODE,
    load_simulator,
    normalize_initial_yaw_mode,
    parse_initial_yaw_choices_deg,
    resolve_initial_yaw_for_eval,
    wrap_angle_rad,
    yaw_deg_to_bin,
)
from task850_dataset import load_dual_teacher_payload
from task850_features import build_step_feature, selector_action_label, standardize_feature_matrix
from task850_pipeline import (
    action_sequence_stats,
    compute_rollout_teacher_metrics,
    ensure_dir,
    load_checkpoint,
)


def parse_float_list(text):
    raw = str(text or "").strip()
    if not raw:
        return []
    vals = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    return vals


def default_baseline_eval_summary(checkpoint_path):
    ckpt_path = Path(checkpoint_path)
    job_id = ckpt_path.parent.name
    repo_root = Path(__file__).resolve().parent
    return str(repo_root / "results_l2" / "task850_eval" / job_id / "summary.json")


def default_dual_teacher_eval_summary(dual_teacher_path):
    p = Path(dual_teacher_path)
    return str(p.parent / "eval" / "summary.json")


def write_schedule_rollout_csv(sim_payload, file_id, yaw_schedule_rad, labels, initial_yaw_deg, rollout_dir):
    ensure_dir(rollout_dir)
    file_payload = sim_payload["files"][file_id]
    meta = sim_payload["meta"]
    csv_path = os.path.join(rollout_dir, f"{file_id}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file_id", "segment_idx", "start_label_frame", "start_time_s", "duration_frames",
            "initial_yaw_deg", "yaw_rad", "yaw_deg", "yaw_bin", "oracle_mode",
            "oracle_update_frames", "oracle_slew_deg_per_sec",
        ])
        for local_idx, seg_idx in enumerate(np.asarray(file_payload["segment_idx"], dtype=np.int64).tolist()):
            cur = float(yaw_schedule_rad[local_idx])
            writer.writerow([
                file_id,
                int(seg_idx),
                int(file_payload["start_label_frame"][local_idx]),
                f"{float(file_payload['start_time_s'][local_idx]):.3f}",
                int(file_payload["duration_frames"][local_idx]),
                f"{float(initial_yaw_deg):.3f}",
                f"{cur:.6f}",
                f"{float(math.degrees(cur)):.3f}",
                int(yaw_deg_to_bin(math.degrees(cur), meta["bin_step_deg"], meta["nb_bins"])),
                "task850_diag",
                int(meta["update_frames"]),
                0.0,
            ])


def summarise_rollouts(action_label_sequences, yaw_sequences, initial_yaw_degs, teacher_metric_rows):
    stats = action_sequence_stats(action_label_sequences, yaw_sequences, initial_yaw_degs)
    stats["mean_oracle_alignment"] = float(np.mean([m["mean_oracle_alignment"] for m in teacher_metric_rows])) if teacher_metric_rows else 0.0
    stats["mean_target_yaw_mae_deg"] = float(np.mean([m["mean_target_yaw_mae_deg"] for m in teacher_metric_rows])) if teacher_metric_rows else 0.0
    stats["mean_static_advantage"] = float(np.mean([m["static_advantage"] for m in teacher_metric_rows])) if teacher_metric_rows else 0.0
    return stats


def run_mixed_rollout(
    sim_payload,
    teacher_payload,
    file_ids,
    model,
    scaler,
    action_values_deg,
    gate_source,
    selector_source,
    gate_threshold,
    cooldown_steps,
    gate_proposal_gap_min_deg,
    initial_yaw_mode,
    initial_yaw_choices_deg,
    seed,
    split_name,
    device,
    rollout_dir=None,
):
    model.eval()
    scaler_mean = np.asarray(scaler["mean"], dtype=np.float32)
    scaler_std = np.asarray(scaler["std"], dtype=np.float32)
    action_label_sequences = []
    yaw_sequences = []
    initial_yaw_degs = []
    teacher_metric_rows = []

    if rollout_dir:
        ensure_dir(rollout_dir)

    for file_id in file_ids:
        file_payload = sim_payload["files"][file_id]
        teacher_file = teacher_payload["files"][file_id]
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
        labels = []
        yaw_schedule = []

        for local_idx, _seg_idx in enumerate(np.asarray(file_payload["segment_idx"], dtype=np.int64).tolist()):
            feat, aux = build_step_feature(file_payload, int(local_idx), current_yaw, prev_gate_flag=prev_gate_flag)
            prev_idx = int(aux["prev_idx"])
            feat = standardize_feature_matrix(feat[np.newaxis, :], scaler_mean, scaler_std)[0]
            inp = torch.from_numpy(feat).unsqueeze(0).to(device)
            out = model.forward_step(inp, hidden=hidden)
            hidden = out["hidden"]

            if selector_source == "student":
                selector_idx = int(torch.argmax(out["selector_logits"], dim=-1)[0].detach().cpu().item())
                proposal_yaw_rad = math.radians(float(action_values_deg[selector_idx]))
            else:
                selector_idx = int(np.asarray(teacher_file["selector_top1_nonhold_idx"], dtype=np.int64)[local_idx, prev_idx])
                proposal_yaw_rad = float(np.asarray(teacher_file["selector_top1_yaw_rad"], dtype=np.float32)[local_idx, prev_idx])

            proposal_gap_deg = abs(math.degrees(wrap_angle_rad(float(proposal_yaw_rad) - float(current_yaw))))

            if gate_source == "student":
                if selector_source == "student":
                    gate_prob = float(torch.sigmoid(out["gate_logits"])[0].detach().cpu().item())
                else:
                    shared = out["features"].unsqueeze(1)
                    custom_logits = torch.full((1, 1, len(action_values_deg)), -8.0, device=device, dtype=shared.dtype)
                    custom_logits[0, 0, selector_idx] = 8.0
                    gate_input, _ = model.build_gate_input(shared, custom_logits)
                    gate_prob = float(torch.sigmoid(model.gate_head(gate_input).squeeze(-1))[0, 0].detach().cpu().item())
                update = bool(
                    (gate_prob >= float(gate_threshold))
                    and (cooldown <= 0)
                    and (proposal_gap_deg >= float(gate_proposal_gap_min_deg))
                )
                if update:
                    cooldown = int(cooldown_steps)
                else:
                    cooldown = max(int(cooldown) - 1, 0)
            else:
                update = bool(int(np.asarray(teacher_file["gate_label"], dtype=np.int64)[local_idx, prev_idx]) == 1)
                gate_prob = 1.0 if update else 0.0

            if update:
                current_yaw = float(proposal_yaw_rad)
                label = selector_action_label(selector_idx, action_values_deg)
            else:
                label = "hold"

            prev_gate_flag = 1.0 if update else 0.0
            labels.append(label)
            yaw_schedule.append(float(current_yaw))

        yaw_schedule = np.asarray(yaw_schedule, dtype=np.float32)
        if rollout_dir:
            write_schedule_rollout_csv(sim_payload, file_id, yaw_schedule, labels, initial_yaw_deg, rollout_dir)
        action_label_sequences.append(labels)
        yaw_sequences.append(yaw_schedule)
        initial_yaw_degs.append(float(initial_yaw_deg))
        teacher_metric_rows.append(compute_rollout_teacher_metrics(file_payload, yaw_schedule, action_values_deg))

    return summarise_rollouts(action_label_sequences, yaw_sequences, initial_yaw_degs, teacher_metric_rows)


def choose_budget_threshold(
    sim_payload,
    teacher_payload,
    file_ids,
    model,
    scaler,
    action_values_deg,
    target_update_rate,
    gate_proposal_gap_min_deg,
    initial_yaw_mode,
    initial_yaw_choices_deg,
    seed,
    split_name,
    device,
):
    best = None
    for thr in np.linspace(0.0, 0.8, 81):
        stats = run_mixed_rollout(
            sim_payload=sim_payload,
            teacher_payload=teacher_payload,
            file_ids=file_ids,
            model=model,
            scaler=scaler,
            action_values_deg=action_values_deg,
            gate_source="student",
            selector_source="student",
            gate_threshold=float(thr),
            cooldown_steps=1,
            gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=seed,
            split_name=split_name,
            device=device,
            rollout_dir=None,
        )
        key = (
            -abs(float(stats["update_rate"]) - float(target_update_rate)),
            float(stats["mean_oracle_alignment"]),
            float(stats["mean_static_advantage"]),
        )
        if best is None or key > best[0]:
            best = (key, float(thr), stats)
    return best[1], best[2]


def load_baseline_rows(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for row in data.get("comparison_rows", []):
        rows.append(dict(row))
    return rows


def load_dual_teacher_upper_bound(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for row in data.get("comparison_rows", []):
        if row.get("policy_name") == "dual_oracle_teacher":
            out = dict(row)
            out["diagnostic_name"] = "dual_teacher_upper_bound"
            return out
    return None


def build_parser():
    p = argparse.ArgumentParser(description="Task850 distillation diagnostics")
    p.add_argument("--checkpoint-path", required=True)
    p.add_argument("--dual-teacher-path", required=True)
    p.add_argument("--simulator-path", required=True)
    p.add_argument("--teacher-task-id", default="612")
    p.add_argument("--evaluator-job-id", default="oracle612")
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-root", required=True)
    p.add_argument("--summary-json", required=True)
    p.add_argument("--summary-md", default="")
    p.add_argument("--results-csv", default="")
    p.add_argument("--split-name", default="smallval")
    p.add_argument("--budget-targets", default="0.05,0.10,0.20")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--baseline-eval-summary", default="")
    p.add_argument("--dual-teacher-eval-summary", default="")
    return p


def main():
    args = build_parser().parse_args()
    ensure_dir(args.eval_root)
    device = pick_device(args.device)
    ckpt, model = load_checkpoint(args.checkpoint_path, device=device)
    sim_payload = load_simulator(args.simulator_path)
    teacher_payload = load_dual_teacher_payload(args.dual_teacher_path)
    file_ids = list(sim_payload.get("val_file_ids", []))
    action_values_deg = tuple(float(x) for x in ckpt["selector_action_values_deg"])
    scaler = ckpt["scaler"]
    gate_threshold = float(ckpt.get("gate_threshold", 0.5))
    cooldown_steps = int(ckpt.get("cooldown_steps", 1))
    gate_proposal_gap_min_deg = float(ckpt.get("gate_proposal_gap_min_deg", 20.0))
    initial_yaw_mode = normalize_initial_yaw_mode(ckpt.get("initial_yaw_mode", DEFAULT_INITIAL_YAW_MODE))
    initial_yaw_choices_deg = tuple(float(x) for x in ckpt.get("initial_yaw_choices_deg", list(DEFAULT_INITIAL_YAW_CHOICES_DEG)))

    rows = []

    # 1) Oracle gate + student selector
    og_ss_stats = run_mixed_rollout(
        sim_payload, teacher_payload, file_ids, model, scaler, action_values_deg,
        gate_source="teacher", selector_source="student",
        gate_threshold=0.0, cooldown_steps=0,
        gate_proposal_gap_min_deg=0.0,
        initial_yaw_mode=initial_yaw_mode, initial_yaw_choices_deg=initial_yaw_choices_deg,
        seed=args.seed, split_name=args.split_name, device=device, rollout_dir=None,
    )
    rows.append({
        "diagnostic_name": "oracle_gate_student_selector",
        "gate_source": "teacher",
        "selector_source": "student",
        "gate_threshold": None,
        "target_update_rate": None,
        "rl_seld": None,
        "hold_ratio": float(og_ss_stats["hold_ratio"]),
        "update_rate": float(og_ss_stats["update_rate"]),
        "switch_rate": float(og_ss_stats["switch_rate"]),
        "avg_yaw_change_deg": float(og_ss_stats["avg_yaw_change_deg"]),
        "oracle_alignment": float(og_ss_stats["mean_oracle_alignment"]),
        "target_yaw_mae_deg": float(og_ss_stats["mean_target_yaw_mae_deg"]),
        "static_advantage": float(og_ss_stats["mean_static_advantage"]),
        "dominant_first_three_prefix": og_ss_stats.get("dominant_first_three_prefix"),
        "dominant_first_three_prefix_rate": float(og_ss_stats.get("dominant_first_three_prefix_rate", 0.0)),
    })

    # 2) Student gate + oracle selector
    sg_os_stats = run_mixed_rollout(
        sim_payload, teacher_payload, file_ids, model, scaler, action_values_deg,
        gate_source="student", selector_source="teacher",
        gate_threshold=gate_threshold, cooldown_steps=cooldown_steps,
        gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
        initial_yaw_mode=initial_yaw_mode, initial_yaw_choices_deg=initial_yaw_choices_deg,
        seed=args.seed, split_name=args.split_name, device=device, rollout_dir=None,
    )
    rows.append({
        "diagnostic_name": "student_gate_oracle_selector",
        "gate_source": "student",
        "selector_source": "teacher",
        "gate_threshold": gate_threshold,
        "target_update_rate": None,
        "rl_seld": None,
        "hold_ratio": float(sg_os_stats["hold_ratio"]),
        "update_rate": float(sg_os_stats["update_rate"]),
        "switch_rate": float(sg_os_stats["switch_rate"]),
        "avg_yaw_change_deg": float(sg_os_stats["avg_yaw_change_deg"]),
        "oracle_alignment": float(sg_os_stats["mean_oracle_alignment"]),
        "target_yaw_mae_deg": float(sg_os_stats["mean_target_yaw_mae_deg"]),
        "static_advantage": float(sg_os_stats["mean_static_advantage"]),
        "dominant_first_three_prefix": sg_os_stats.get("dominant_first_three_prefix"),
        "dominant_first_three_prefix_rate": float(sg_os_stats.get("dominant_first_three_prefix_rate", 0.0)),
    })

    # 3) Update-budget sweep
    for target in parse_float_list(args.budget_targets):
        threshold, _preview = choose_budget_threshold(
            sim_payload, teacher_payload, file_ids, model, scaler, action_values_deg,
            target_update_rate=target,
            gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
            initial_yaw_mode=initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=args.split_name,
            device=device,
        )
        name = f"student_budget_{str(target).replace('.', 'p')}"
        stats = run_mixed_rollout(
            sim_payload, teacher_payload, file_ids, model, scaler, action_values_deg,
            gate_source="student", selector_source="student",
            gate_threshold=threshold, cooldown_steps=cooldown_steps,
            gate_proposal_gap_min_deg=gate_proposal_gap_min_deg,
            initial_yaw_mode=initial_yaw_mode, initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed, split_name=args.split_name, device=device, rollout_dir=None,
        )
        rows.append({
            "diagnostic_name": name,
            "gate_source": "student",
            "selector_source": "student",
            "gate_threshold": float(threshold),
            "target_update_rate": float(target),
            "rl_seld": None,
            "hold_ratio": float(stats["hold_ratio"]),
            "update_rate": float(stats["update_rate"]),
            "switch_rate": float(stats["switch_rate"]),
            "avg_yaw_change_deg": float(stats["avg_yaw_change_deg"]),
            "oracle_alignment": float(stats["mean_oracle_alignment"]),
            "target_yaw_mae_deg": float(stats["mean_target_yaw_mae_deg"]),
            "static_advantage": float(stats["mean_static_advantage"]),
            "dominant_first_three_prefix": stats.get("dominant_first_three_prefix"),
            "dominant_first_three_prefix_rate": float(stats.get("dominant_first_three_prefix_rate", 0.0)),
        })

    baseline_rows = load_baseline_rows(args.baseline_eval_summary or default_baseline_eval_summary(args.checkpoint_path))
    dual_teacher_row = load_dual_teacher_upper_bound(args.dual_teacher_eval_summary or default_dual_teacher_eval_summary(args.dual_teacher_path))

    summary = {
        "checkpoint_path": args.checkpoint_path,
        "dual_teacher_path": args.dual_teacher_path,
        "simulator_path": args.simulator_path,
        "split_name": args.split_name,
        "rows": rows,
        "baseline_rows": baseline_rows,
        "dual_teacher_upper_bound": dual_teacher_row,
    }

    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.results_csv:
        ensure_dir(os.path.dirname(args.results_csv))
        with open(args.results_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["diagnostic_name"])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    if args.summary_md:
        with open(args.summary_md, "w", encoding="utf-8") as f:
            f.write("# Task850 Distillation Diagnostics\n\n")
            f.write("## Rows\n\n```json\n")
            f.write(json.dumps(rows, ensure_ascii=False, indent=2))
            f.write("\n```\n\n")
            if dual_teacher_row is not None:
                f.write("## Dual Teacher Upper Bound\n\n```json\n")
                f.write(json.dumps(dual_teacher_row, ensure_ascii=False, indent=2))
                f.write("\n```\n")
    print(json.dumps({"summary_json": args.summary_json, "num_rows": len(rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
