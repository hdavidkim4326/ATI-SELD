#!/usr/bin/env python3
"""Task914B: apply the static-single Task913 k=4 selector to synthetic scenes.

This is stricter than re-tuning Task913 on the synthetic stress set.  For each
holdout take, the ridge scorer is trained only on the original static-single
Task909/Task912 tables, using the already selected Task913 k=4 fold config.
The resulting selector is then evaluated on synthetic overlap/moving files from
the same holdout take.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from train_task910_conservative_yaw_selector import (
    DEFAULT_TASK909_ROOT,
    aggregate_policy_rows,
    build_groups,
    build_summary,
    fit_ridge,
    fnum,
    json_safe,
    read_csv,
    write_csv,
)
from train_task912_frame_feature_selector import build_training_matrix
from train_task913_topk_probe_selector import (
    DEFAULT_TASK912_ROOT,
    choose_by_topk_probe,
    evaluate_policy,
    load_frame_feature_map,
    merge_task910_summary,
    read_task910_predictions,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-yaw-sweep-rows", type=Path, default=DEFAULT_TASK909_ROOT / "yaw_sweep_rows.csv")
    parser.add_argument(
        "--train-control-file-summary",
        type=Path,
        default=DEFAULT_TASK909_ROOT / "control_file_summary.csv",
    )
    parser.add_argument(
        "--train-frame-features",
        type=Path,
        default=DEFAULT_TASK912_ROOT / "task912_frame_features.csv",
    )
    parser.add_argument(
        "--train-task910-predictions",
        type=Path,
        default=ROOT / "physical_seld_results_runs_910/conservative_yaw_selector/task910_file_predictions.csv",
    )
    parser.add_argument(
        "--task913-fold-summary",
        type=Path,
        default=ROOT / "physical_seld_results_runs_913/topk_probe_selector/task913_fold_summary.csv",
    )
    parser.add_argument(
        "--eval-yaw-sweep-rows",
        type=Path,
        default=ROOT / "physical_seld_results_runs_914/synthetic_mixture_yaw_eval/yaw_sweep_rows.csv",
    )
    parser.add_argument(
        "--eval-control-file-summary",
        type=Path,
        default=ROOT / "physical_seld_results_runs_914/synthetic_mixture_yaw_eval/control_file_summary.csv",
    )
    parser.add_argument(
        "--eval-frame-features",
        type=Path,
        default=ROOT / "physical_seld_results_runs_914/synthetic_frame_features/task912_frame_features.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_914/static_task913_k4_on_synthetic",
    )
    parser.add_argument("--policy", default="topk_probe_k4")
    return parser.parse_args()


def read_k4_configs(path: Path, policy: str) -> Dict[int, Dict[str, object]]:
    configs: Dict[int, Dict[str, object]] = {}
    for row in read_csv(path):
        if row.get("policy") != policy:
            continue
        holdout = int(float(row["holdout_take"]))
        config = json.loads(row["train_config"])
        configs[holdout] = {
            **config,
            "train_best_fixed_yaw": fnum(row.get("train_best_fixed_yaw"), 0.0),
            "source_fold_row": row,
        }
    if not configs:
        raise RuntimeError(f"No rows for policy={policy} in {path}")
    return configs


def mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    return float(np.mean(vals)) if vals else float("nan")


def scenario_metrics(rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    scenarios = sorted({str(row.get("scenario_type", "")) for row in rows})
    for scenario in scenarios:
        selected = [row for row in rows if str(row.get("scenario_type", "")) == scenario]
        if not selected:
            continue
        out.append(
            {
                "scenario_type": scenario,
                "n": len(selected),
                "mean_loss": mean([float(row["selected_loss"]) for row in selected]),
                "mean_yaw0_loss": mean([float(row["yaw0_loss"]) for row in selected]),
                "mean_heuristic_loss": mean([float(row["heuristic_loss"]) for row in selected]),
                "mean_oracle_loss": mean([float(row["oracle_loss"]) for row in selected]),
                "gain_vs_yaw0": mean([float(row["gain_vs_yaw0"]) for row in selected]),
                "gain_vs_heuristic": mean([float(row["gain_vs_heuristic"]) for row in selected]),
                "oracle_gap": mean([float(row["oracle_gap"]) for row in selected]),
                "false_correction_rate": mean([float(row["false_correction"]) for row in selected]),
                "helpful_intervention_rate": mean([float(row["helpful_intervention"]) for row in selected]),
            }
        )
    return out


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    train_groups = build_groups(read_csv(args.train_yaw_sweep_rows))
    train_summary = merge_task910_summary(
        build_summary(read_csv(args.train_control_file_summary)),
        read_task910_predictions(args.train_task910_predictions),
    )
    train_frame_features = load_frame_feature_map(args.train_frame_features)
    train_ids = sorted(
        source_id
        for source_id in set(train_groups) & set(train_summary)
        if all((source_id, float(yaw)) in train_frame_features for yaw in train_groups[source_id])
    )

    eval_groups = build_groups(read_csv(args.eval_yaw_sweep_rows))
    eval_summary = build_summary(read_csv(args.eval_control_file_summary))
    eval_frame_features = load_frame_feature_map(args.eval_frame_features)
    eval_ids = sorted(
        source_id
        for source_id in set(eval_groups) & set(eval_summary)
        if all((source_id, float(yaw)) in eval_frame_features for yaw in eval_groups[source_id])
    )

    configs = read_k4_configs(args.task913_fold_summary, args.policy)
    all_rows: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []

    for holdout_take, config in sorted(configs.items()):
        fold_train_ids = [
            source_id
            for source_id in train_ids
            if int(float(train_summary[source_id]["take"])) != int(holdout_take)
        ]
        fold_eval_ids = [
            source_id
            for source_id in eval_ids
            if int(float(eval_summary[source_id]["take"])) == int(holdout_take)
        ]
        if not fold_eval_ids:
            continue
        x_train, y_train = build_training_matrix(
            train_groups,
            fold_train_ids,
            train_frame_features,
            movement_cost=float(config["movement_cost"]),
            use_candidate_frame=True,
        )
        model = fit_ridge(x_train, y_train, float(config["lambda"]))
        metrics, rows = evaluate_policy(
            eval_groups,
            eval_summary,
            fold_eval_ids,
            lambda group, summary_row, m=model, c=config: choose_by_topk_probe(
                m,
                group,
                summary_row,
                eval_frame_features,
                str(c["proposal_strategy"]),
                int(c["topk"]),
                float(c["train_best_fixed_yaw"]),
                float(c["gain_threshold"]),
                float(c["margin_threshold"]),
            ),
            args.policy,
        )
        for row in rows:
            row["holdout_take"] = int(holdout_take)
            row["scenario_type"] = eval_summary[str(row["source_id"])].get("scenario_type", "")
            row["proposal_strategy"] = str(config["proposal_strategy"])
            row["topk"] = int(config["topk"])
            row["static_train_lambda"] = float(config["lambda"])
            row["static_train_movement_cost"] = float(config["movement_cost"])
            all_rows.append(row)
        fold_rows.append(
            {
                "holdout_take": int(holdout_take),
                "n_train_static_files": len(fold_train_ids),
                "n_eval_synthetic_files": len(fold_eval_ids),
                "proposal_strategy": str(config["proposal_strategy"]),
                "topk": int(config["topk"]),
                "lambda": float(config["lambda"]),
                "movement_cost": float(config["movement_cost"]),
                "gain_threshold": float(config["gain_threshold"]),
                "margin_threshold": float(config["margin_threshold"]),
                "train_best_fixed_yaw": float(config["train_best_fixed_yaw"]),
                "eval_mean_loss": metrics["mean_loss"],
                "eval_gain_vs_yaw0": metrics["gain_vs_yaw0"],
                "eval_gain_vs_heuristic": metrics["gain_vs_heuristic"],
                "eval_oracle_gap": metrics["oracle_gap"],
                "eval_false_correction_rate": metrics["false_correction_rate"],
                "eval_helpful_intervention_rate": metrics["helpful_intervention_rate"],
                "eval_mean_candidate_count": metrics["mean_candidate_count"],
                "eval_selected_yaw_counts": json.dumps(metrics["selected_yaw_counts"], sort_keys=True),
            }
        )

    aggregate = aggregate_policy_rows(all_rows, args.policy)
    aggregate["mean_candidate_count"] = mean([float(row.get("candidate_count", 0.0)) for row in all_rows])
    aggregate["scenario_metrics"] = scenario_metrics(all_rows)
    aggregate["n_train_static_files"] = len(train_ids)
    aggregate["n_eval_synthetic_files"] = len(eval_ids)
    aggregate["evaluation_mode"] = "static_task913_k4_applied_to_synthetic_external_stress"

    summary = {
        "config": json_safe(vars(args)),
        "policy": args.policy,
        "aggregate": aggregate,
        "fold_summary": fold_rows,
        "outputs": {
            "summary_json": args.output_root / "task914_static_task913_k4_summary.json",
            "fold_summary_csv": args.output_root / "task914_static_task913_k4_fold_summary.csv",
            "file_predictions_csv": args.output_root / "task914_static_task913_k4_file_predictions.csv",
        },
        "notes": [
            "Ridge scorers are trained on original static-single Task909/Task912 tables only.",
            "Task913 k=4 fold configs are reused from the static-single run.",
            "Synthetic overlap/moving files are used only as external stress evaluation.",
        ],
    }
    write_csv(args.output_root / "task914_static_task913_k4_file_predictions.csv", all_rows)
    write_csv(args.output_root / "task914_static_task913_k4_fold_summary.csv", fold_rows)
    (args.output_root / "task914_static_task913_k4_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(aggregate), indent=2, ensure_ascii=False))
    print(f"summary: {args.output_root / 'task914_static_task913_k4_summary.json'}")


if __name__ == "__main__":
    main()
