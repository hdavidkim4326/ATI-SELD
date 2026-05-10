#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
from itertools import product

import numpy as np

from build_task63_dataset import pick_device
from task800_pipeline import (
    ensure_dir,
    evaluate_induced_seld_local,
    load_simulator,
)
from task850_dual_oracle_teacher import (
    action_name_sequence_stats,
    build_dual_teacher_payload,
    compute_oracle_rollout_metrics,
    dual_teacher_rollout,
    infer_run_mode,
    to_jsonable,
    write_schedule_rollout_csv,
)


def parse_csv_floats(text):
    return [float(x) for x in str(text or "").split(",") if str(x).strip()]


def candidate_tag(discount, switch_cost, yaw_penalty, gate_thr):
    return "d{:.2f}_sc{:.3f}_yp{:.3f}_gt{:.3f}".format(
        float(discount), float(switch_cost), float(yaw_penalty), float(gate_thr)
    ).replace("-", "m").replace(".", "p")


def rollout_stats_only(sim_payload, teacher_payload, gate_threshold, initial_yaw_mode, initial_yaw_choices_deg, seed, split_name):
    file_ids = list(sim_payload.get("val_file_ids", []))
    yaw_by_file, action_by_file, initial_map, _ = dual_teacher_rollout(
        sim_payload,
        teacher_payload,
        file_ids,
        gate_adv_threshold=float(gate_threshold),
        initial_yaw_mode=initial_yaw_mode,
        initial_yaw_choices_deg=tuple(initial_yaw_choices_deg),
        seed=seed,
        split_name=split_name,
    )
    action_name_sequences = []
    yaw_sequences = []
    initial_list = []
    oracle_align_vals = []
    oracle_mae_vals = []
    static_adv_vals = []
    candidate_yaws_rad = np.asarray(sim_payload["meta"]["task640_prev_yaw_rad"], dtype=np.float32)
    for file_id in file_ids:
        file_payload = sim_payload["files"][file_id]
        yaw_schedule = np.asarray(yaw_by_file[file_id], dtype=np.float32)
        action_name_sequences.append(list(action_by_file[file_id]))
        yaw_sequences.append(yaw_schedule)
        initial_list.append(float(initial_map[file_id]))
        metric = compute_oracle_rollout_metrics(file_payload, yaw_schedule, candidate_yaws_rad)
        oracle_align_vals.append(float(metric["mean_oracle_alignment"]))
        oracle_mae_vals.append(float(metric["mean_target_yaw_mae_deg"]))
        static_adv_vals.append(float(metric["static_advantage"]))
    stats = action_name_sequence_stats(action_name_sequences, yaw_sequences, initial_list)
    stats["mean_oracle_alignment"] = float(np.mean(oracle_align_vals)) if oracle_align_vals else 0.0
    stats["mean_target_yaw_mae_deg"] = float(np.mean(oracle_mae_vals)) if oracle_mae_vals else 0.0
    stats["static_advantage"] = float(np.mean(static_adv_vals)) if static_adv_vals else 0.0
    return stats, yaw_by_file, action_by_file, initial_map


def proxy_objective(stats, target_update_rate, update_tolerance):
    update_rate = float(stats["update_rate"])
    static_adv = float(stats["static_advantage"])
    oracle_align = float(stats["mean_oracle_alignment"])
    mae_deg = float(stats["mean_target_yaw_mae_deg"])
    update_penalty = abs(update_rate - float(target_update_rate))
    outside_penalty = max(0.0, update_penalty - float(update_tolerance))
    return (
        static_adv
        + 0.15 * oracle_align
        - 0.02 * (mae_deg / 10.0)
        - 0.50 * outside_penalty
        - 0.15 * update_penalty
    )


def run_induced_eval(
    sim_payload,
    yaw_by_file,
    action_by_file,
    initial_map,
    teacher_task_id,
    evaluator_job_id,
    device,
    eval_root,
    feat_label_root,
    oracle_suffix_tag,
):
    file_ids = list(sim_payload.get("val_file_ids", []))
    split_name = "smallval" if infer_run_mode(sim_payload.get("subset_tag", "smallval")) == "smallval" else "smoke"
    rollout_dir = os.path.join(eval_root, split_name, "dual_teacher_rollouts")
    stats = write_schedule_rollout_csv(
        sim_payload,
        file_ids,
        rollout_dir,
        yaw_by_file,
        action_by_file,
        initial_map,
        oracle_mode="dual_oracle_teacher",
    )
    induced = evaluate_induced_seld_local(
        rollout_dir=rollout_dir,
        evaluator_task_id=teacher_task_id,
        evaluator_job_id=evaluator_job_id,
        device=device,
        subset_file_ids=file_ids,
        subset_tag=sim_payload.get("subset_tag", split_name),
        oracle_suffix_tag=oracle_suffix_tag,
        induced_output_dir=os.path.join(eval_root, split_name, "dual_teacher_induced"),
        feat_label_root=feat_label_root,
    )
    return stats, induced


def main():
    parser = argparse.ArgumentParser(description="Search calibrated task850 dual oracle teacher settings.")
    parser.add_argument("--simulator-path", required=True)
    parser.add_argument("--teacher-task-id", default="612")
    parser.add_argument("--evaluator-job-id", default="oracle612")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--summary-md", required=True)
    parser.add_argument("--selector-temperature", type=float, default=0.35)
    parser.add_argument("--gate-margin-threshold", type=float, default=0.0)
    parser.add_argument("--discounts", default="0.55,0.70,0.85")
    parser.add_argument("--switch-costs", default="0.005,0.010,0.020,0.040")
    parser.add_argument("--yaw-change-penalties", default="0.000,0.010,0.020")
    parser.add_argument("--gate-thresholds", default="0.002,0.005,0.010,0.020")
    parser.add_argument("--initial-yaw-mode", default="fixed")
    parser.add_argument("--initial-yaw-choices-deg", default="0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--target-update-rate", type=float, default=0.24)
    parser.add_argument("--update-tolerance", type=float, default=0.12)
    parser.add_argument("--topk-induced", type=int, default=3)
    args = parser.parse_args()

    sim_payload = load_simulator(args.simulator_path)
    sim_payload["simulator_path"] = args.simulator_path
    split_name = "smallval" if infer_run_mode(sim_payload.get("subset_tag", "smallval")) == "smallval" else "smoke"
    initial_yaw_choices_deg = tuple(parse_csv_floats(args.initial_yaw_choices_deg))
    ensure_dir(args.out_root)

    proxy_rows = []
    grid = product(
        parse_csv_floats(args.discounts),
        parse_csv_floats(args.switch_costs),
        parse_csv_floats(args.yaw_change_penalties),
        parse_csv_floats(args.gate_thresholds),
    )
    for discount, switch_cost, yaw_penalty, gate_thr in grid:
        teacher_payload = build_dual_teacher_payload(
            sim_payload,
            selector_temperature=float(args.selector_temperature),
            gate_adv_threshold=float(gate_thr),
            gate_margin_threshold=float(args.gate_margin_threshold),
            discount=float(discount),
            switch_cost=float(switch_cost),
            yaw_change_penalty=float(yaw_penalty),
        )
        stats, yaw_by_file, action_by_file, initial_map = rollout_stats_only(
            sim_payload,
            teacher_payload,
            gate_threshold=float(gate_thr),
            initial_yaw_mode=args.initial_yaw_mode,
            initial_yaw_choices_deg=initial_yaw_choices_deg,
            seed=args.seed,
            split_name=split_name,
        )
        row = {
            "discount": float(discount),
            "switch_cost": float(switch_cost),
            "yaw_change_penalty": float(yaw_penalty),
            "gate_threshold": float(gate_thr),
            "gate_positive_rate": float(teacher_payload["summary"]["val"]["gate_positive_rate"]),
            "gate_positive_rate_non_silence": float(teacher_payload["summary"]["val"]["gate_positive_rate_non_silence"]),
            "mean_switch_advantage": float(teacher_payload["summary"]["val"]["mean_switch_advantage"]),
            "hold_near_best_ratio": float(teacher_payload["summary"]["val"]["hold_near_best_ratio"]),
            "proxy_static_advantage": float(stats["static_advantage"]),
            "proxy_oracle_alignment": float(stats["mean_oracle_alignment"]),
            "proxy_target_yaw_mae_deg": float(stats["mean_target_yaw_mae_deg"]),
            "proxy_hold_ratio": float(stats["hold_ratio"]),
            "proxy_update_rate": float(stats["update_rate"]),
            "proxy_switch_rate": float(stats["switch_rate"]),
            "proxy_avg_yaw_change_deg": float(stats["avg_yaw_change_deg"]),
            "proxy_dominant_prefix": stats["dominant_first_three_prefix"],
            "proxy_score": float(
                proxy_objective(
                    stats,
                    target_update_rate=float(args.target_update_rate),
                    update_tolerance=float(args.update_tolerance),
                )
            ),
            "_teacher_payload": teacher_payload,
            "_yaw_by_file": yaw_by_file,
            "_action_by_file": action_by_file,
            "_initial_map": initial_map,
        }
        proxy_rows.append(row)

    proxy_rows.sort(key=lambda r: (float(r["proxy_score"]), float(r["proxy_static_advantage"]), float(r["proxy_oracle_alignment"])), reverse=True)

    device = pick_device(args.device)
    induced_rows = []
    feat_cache_root = os.path.join(args.out_root, "_feat_label_cache")
    for rank, row in enumerate(proxy_rows[: max(int(args.topk_induced), 0)], start=1):
        tag = candidate_tag(row["discount"], row["switch_cost"], row["yaw_change_penalty"], row["gate_threshold"])
        eval_root = os.path.join(args.out_root, "candidates", "rank{:02d}_{}".format(rank, tag))
        stats, induced = run_induced_eval(
            sim_payload=sim_payload,
            yaw_by_file=row["_yaw_by_file"],
            action_by_file=row["_action_by_file"],
            initial_map=row["_initial_map"],
            teacher_task_id=args.teacher_task_id,
            evaluator_job_id=args.evaluator_job_id,
            device=device,
            eval_root=eval_root,
            feat_label_root=feat_cache_root,
            oracle_suffix_tag="task850_dual_oracle_search_{}".format(tag),
        )
        induced_row = {
            "rank": int(rank),
            "tag": str(tag),
            "discount": float(row["discount"]),
            "switch_cost": float(row["switch_cost"]),
            "yaw_change_penalty": float(row["yaw_change_penalty"]),
            "gate_threshold": float(row["gate_threshold"]),
            "proxy_score": float(row["proxy_score"]),
            "proxy_static_advantage": float(row["proxy_static_advantage"]),
            "proxy_oracle_alignment": float(row["proxy_oracle_alignment"]),
            "proxy_update_rate": float(row["proxy_update_rate"]),
            "induced_seld": float(induced["SELD"]),
            "induced_f_score": float(induced["F_score"]),
            "induced_lr": float(induced["LR"]),
            "rollout_hold_ratio": float(stats["hold_ratio"]),
            "rollout_update_rate": float(stats["update_rate"]),
            "rollout_oracle_alignment": float(stats["mean_oracle_alignment"]),
            "rollout_static_advantage": float(stats["static_advantage"]),
            "eval_root": str(eval_root),
        }
        induced_rows.append(induced_row)

    best_proxy = proxy_rows[0] if proxy_rows else None
    best_induced = min(induced_rows, key=lambda r: float(r["induced_seld"])) if induced_rows else None

    summary = {
        "task": "task850_dual_oracle_teacher_search",
        "simulator_path": str(args.simulator_path),
        "split_name": str(split_name),
        "selector_temperature": float(args.selector_temperature),
        "gate_margin_threshold": float(args.gate_margin_threshold),
        "target_update_rate": float(args.target_update_rate),
        "update_tolerance": float(args.update_tolerance),
        "proxy_candidates": [
            {k: to_jsonable(v) for k, v in row.items() if not k.startswith("_")}
            for row in proxy_rows[:20]
        ],
        "induced_candidates": induced_rows,
        "best_proxy": None if best_proxy is None else {k: to_jsonable(v) for k, v in best_proxy.items() if not k.startswith("_")},
        "best_induced": best_induced,
    }

    ensure_dir(os.path.dirname(args.summary_json))
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2, ensure_ascii=False)
    with open(args.summary_md, "w", encoding="utf-8") as f:
        f.write("# Task850 Dual Oracle Teacher Search\n\n")
        f.write("- simulator_path: `{}`\n".format(args.simulator_path))
        f.write("- split_name: `{}`\n".format(split_name))
        f.write("- selector_temperature: `{:.4f}`\n".format(float(args.selector_temperature)))
        f.write("- target_update_rate: `{:.4f}`\n".format(float(args.target_update_rate)))
        f.write("- update_tolerance: `{:.4f}`\n".format(float(args.update_tolerance)))
        if best_proxy is not None:
            f.write("\n## Best Proxy\n\n")
            for key in ["discount", "switch_cost", "yaw_change_penalty", "gate_threshold", "proxy_score", "proxy_static_advantage", "proxy_oracle_alignment", "proxy_update_rate", "proxy_dominant_prefix"]:
                f.write("- {}: `{}`\n".format(key, best_proxy[key]))
        if best_induced is not None:
            f.write("\n## Best Induced\n\n")
            for key in ["discount", "switch_cost", "yaw_change_penalty", "gate_threshold", "induced_seld", "rollout_static_advantage", "rollout_oracle_alignment", "rollout_update_rate", "eval_root"]:
                f.write("- {}: `{}`\n".format(key, best_induced[key]))
        f.write("\n## Top Proxy Candidates\n\n")
        for row in summary["proxy_candidates"][:10]:
            f.write(
                "- d=`{discount:.2f}` sc=`{switch_cost:.3f}` yp=`{yaw_change_penalty:.3f}` gt=`{gate_threshold:.3f}`"
                " proxy=`{proxy_score:.6f}` static_adv=`{proxy_static_advantage:.6f}`"
                " align=`{proxy_oracle_alignment:.6f}` update=`{proxy_update_rate:.6f}` prefix=`{proxy_dominant_prefix}`\n".format(**row)
            )
        if induced_rows:
            f.write("\n## Induced Candidates\n\n")
            for row in induced_rows:
                f.write(
                    "- rank=`{rank}` d=`{discount:.2f}` sc=`{switch_cost:.3f}` yp=`{yaw_change_penalty:.3f}` gt=`{gate_threshold:.3f}`"
                    " induced_seld=`{induced_seld:.6f}` update=`{rollout_update_rate:.6f}` align=`{rollout_oracle_alignment:.6f}`\n".format(**row)
                )
    print(json.dumps({"summary_json": args.summary_json, "best_proxy": summary["best_proxy"], "best_induced": best_induced}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
