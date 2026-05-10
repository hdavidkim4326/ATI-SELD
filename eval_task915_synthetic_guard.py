#!/usr/bin/env python3
"""Task915: conservative guard for Task913 k=4 on synthetic stress scenes.

Task914B showed that the static-single Task913 k=4 selector partially survives
on synthetic overlap scenes but creates too many false corrections on
moving-like scenes.  This script evaluates prediction-only hold guards on top of
the Task914B file predictions.

The guard never changes a non-zero yaw into a different non-zero yaw.  It only
vetoes an intervention and falls back to yaw0.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from train_task910_conservative_yaw_selector import fnum, json_safe, read_csv, write_csv


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-predictions",
        type=Path,
        default=ROOT
        / "physical_seld_results_runs_914/static_task913_k4_on_synthetic/task914_static_task913_k4_file_predictions.csv",
    )
    parser.add_argument(
        "--frame-features",
        type=Path,
        default=ROOT / "physical_seld_results_runs_914/synthetic_frame_features/task912_frame_features.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_915/synthetic_guard",
    )
    parser.add_argument("--holdout-takes", default="1,2,3")
    parser.add_argument("--false-penalties", default="0,5,10,20")
    return parser.parse_args()


def parse_ints(text: str) -> List[int]:
    return [int(float(tok.strip())) for tok in str(text).split(",") if tok.strip()]


def parse_floats(text: str) -> List[float]:
    return [float(tok.strip()) for tok in str(text).split(",") if tok.strip()]


def mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return float(np.mean(vals)) if vals else float("nan")


def load_frame_features(path: Path) -> Dict[Tuple[str, float], Dict[str, str]]:
    return {
        (str(row["source_id"]), float(row["virtual_yaw_deg"])): dict(row)
        for row in read_csv(path)
    }


def enrich_rows(
    predictions: Sequence[Mapping[str, str]],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    feature_cols = [
        "active_rate",
        "active_segment_count",
        "dominant_class_fraction",
        "pred_class_switch_rate",
        "azimuth_resultant_length",
        "azimuth_circular_std_deg",
        "azimuth_step_mean_abs_deg",
        "sed_margin_mean",
        "nonbg_prob_mean",
    ]
    for row in predictions:
        out: Dict[str, object] = dict(row)
        source_id = str(row["source_id"])
        selected_yaw = fnum(row.get("selected_yaw_deg"), 0.0)
        yaw0 = frame_features[(source_id, 0.0)]
        selected = frame_features[(source_id, selected_yaw)]
        for col in feature_cols:
            out[f"yaw0_{col}"] = fnum(yaw0.get(col), 0.0)
            out[f"selected_{col}"] = fnum(selected.get(col), 0.0)
        rows.append(out)
    return rows


def guard_manual_composite(row: Mapping[str, object]) -> bool:
    if abs(fnum(row.get("selected_yaw_deg"), 0.0)) < 1e-9:
        return False
    low_margin = fnum(row.get("predicted_margin"), 0.0) < 1.0
    segmented_single_dominant = (
        fnum(row.get("selected_active_segment_count"), 0.0) >= 12.0
        and fnum(row.get("selected_active_rate"), 0.0) >= 0.72
        and fnum(row.get("selected_dominant_class_fraction"), 0.0) >= 0.84
    )
    low_gain_single_dominant = (
        fnum(row.get("predicted_gain"), 0.0) < 5.0
        and fnum(row.get("selected_active_rate"), 0.0) >= 0.72
        and fnum(row.get("selected_dominant_class_fraction"), 0.0) >= 0.84
    )
    return bool(low_margin or segmented_single_dominant or low_gain_single_dominant)


def guard_from_config(row: Mapping[str, object], config: Mapping[str, float]) -> bool:
    if abs(fnum(row.get("selected_yaw_deg"), 0.0)) < 1e-9:
        return False
    margin = fnum(row.get("predicted_margin"), 0.0)
    gain = fnum(row.get("predicted_gain"), 0.0)
    active_rate = fnum(row.get("selected_active_rate"), 0.0)
    dominant = fnum(row.get("selected_dominant_class_fraction"), 0.0)
    segments = fnum(row.get("selected_active_segment_count"), 0.0)
    low_margin = margin < float(config["margin_threshold"])
    segmented_single_dominant = (
        segments >= float(config["segment_threshold"])
        and active_rate >= float(config["active_rate_threshold"])
        and dominant >= float(config["dominant_threshold"])
    )
    low_gain_single_dominant = (
        gain < float(config["gain_threshold"])
        and active_rate >= float(config["active_rate_threshold"])
        and dominant >= float(config["dominant_threshold"])
    )
    return bool(low_margin or segmented_single_dominant or low_gain_single_dominant)


def apply_guard(
    rows: Sequence[Mapping[str, object]],
    policy_name: str,
    guard_fn,
    config: Mapping[str, object] | None = None,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    out_rows: List[Dict[str, object]] = []
    for row in rows:
        base_yaw = fnum(row.get("selected_yaw_deg"), 0.0)
        guard_hold = bool(guard_fn(row)) if abs(base_yaw) > 1e-9 else False
        selected_yaw = 0.0 if guard_hold else base_yaw
        selected_loss = fnum(row.get("yaw0_loss"), 0.0) if guard_hold else fnum(row.get("selected_loss"), 0.0)
        yaw0_loss = fnum(row.get("yaw0_loss"), 0.0)
        heuristic_loss = fnum(row.get("heuristic_loss"), 0.0)
        oracle_loss = fnum(row.get("oracle_loss"), 0.0)
        out = dict(row)
        out.update(
            {
                "policy": policy_name,
                "guard_hold": int(guard_hold),
                "guard_config": json.dumps(json_safe(config or {}), sort_keys=True),
                "guarded_selected_yaw_deg": selected_yaw,
                "guarded_selected_loss": selected_loss,
                "guarded_gain_vs_yaw0": yaw0_loss - selected_loss,
                "guarded_gain_vs_heuristic": heuristic_loss - selected_loss,
                "guarded_oracle_gap": selected_loss - oracle_loss,
                "guarded_false_correction": int(abs(selected_yaw) > 1e-9 and selected_loss > yaw0_loss),
                "guarded_helpful_intervention": int(abs(selected_yaw) > 1e-9 and selected_loss < yaw0_loss),
            }
        )
        out_rows.append(out)
    metrics = aggregate_rows(out_rows, policy_name)
    return metrics, out_rows


def aggregate_rows(rows: Sequence[Mapping[str, object]], policy_name: str) -> Dict[str, object]:
    n = max(1, len(rows))
    selected_yaws = [fnum(row.get("guarded_selected_yaw_deg"), 0.0) for row in rows]
    metrics = {
        "policy": policy_name,
        "n": len(rows),
        "mean_loss": mean(fnum(row.get("guarded_selected_loss"), 0.0) for row in rows),
        "mean_yaw0_loss": mean(fnum(row.get("yaw0_loss"), 0.0) for row in rows),
        "mean_heuristic_loss": mean(fnum(row.get("heuristic_loss"), 0.0) for row in rows),
        "mean_oracle_loss": mean(fnum(row.get("oracle_loss"), 0.0) for row in rows),
        "gain_vs_yaw0": mean(fnum(row.get("guarded_gain_vs_yaw0"), 0.0) for row in rows),
        "gain_vs_heuristic": mean(fnum(row.get("guarded_gain_vs_heuristic"), 0.0) for row in rows),
        "oracle_gap": mean(fnum(row.get("guarded_oracle_gap"), 0.0) for row in rows),
        "intervention_rate": mean(float(abs(fnum(row.get("guarded_selected_yaw_deg"), 0.0)) > 1e-9) for row in rows),
        "guard_hold_rate": mean(float(row.get("guard_hold", 0)) for row in rows),
        "false_correction_rate": mean(fnum(row.get("guarded_false_correction"), 0.0) for row in rows),
        "helpful_intervention_rate": mean(fnum(row.get("guarded_helpful_intervention"), 0.0) for row in rows),
        "selected_yaw_counts": {str(int(k)): int(v) for k, v in Counter(selected_yaws).items()},
    }
    scenario_metrics = []
    for scenario in sorted({str(row.get("scenario_type", "")) for row in rows}):
        subset = [row for row in rows if str(row.get("scenario_type", "")) == scenario]
        if not subset:
            continue
        scenario_metrics.append(
            {
                "scenario_type": scenario,
                "n": len(subset),
                "mean_loss": mean(fnum(row.get("guarded_selected_loss"), 0.0) for row in subset),
                "gain_vs_yaw0": mean(fnum(row.get("guarded_gain_vs_yaw0"), 0.0) for row in subset),
                "gain_vs_heuristic": mean(fnum(row.get("guarded_gain_vs_heuristic"), 0.0) for row in subset),
                "false_correction_rate": mean(fnum(row.get("guarded_false_correction"), 0.0) for row in subset),
                "helpful_intervention_rate": mean(fnum(row.get("guarded_helpful_intervention"), 0.0) for row in subset),
            }
        )
    metrics["scenario_metrics"] = scenario_metrics
    return metrics


def config_grid() -> List[Dict[str, float]]:
    configs: List[Dict[str, float]] = []
    for margin in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for segment in [10.0, 11.0, 12.0, 13.0, 14.0, 999.0]:
            for active_rate in [0.68, 0.72, 0.76, 0.80]:
                for dominant in [0.80, 0.84, 0.88, 0.92]:
                    for gain in [0.0, 3.0, 5.0, 8.0]:
                        configs.append(
                            {
                                "margin_threshold": margin,
                                "segment_threshold": segment,
                                "active_rate_threshold": active_rate,
                                "dominant_threshold": dominant,
                                "gain_threshold": gain,
                            }
                        )
    return configs


def choose_config(
    train_rows: Sequence[Mapping[str, object]],
    false_penalties: Sequence[float],
) -> Tuple[Dict[str, float], Dict[str, object]]:
    best = None
    for false_penalty in false_penalties:
        for config in config_grid():
            metrics, _ = apply_guard(
                train_rows,
                "tuned_prediction_guard",
                lambda row, c=config: guard_from_config(row, c),
                config,
            )
            # Prefer not to make yaw0 worse while still penalizing false moves.
            yaw0_regret = max(0.0, -float(metrics["gain_vs_yaw0"]))
            objective = (
                float(metrics["mean_loss"])
                + float(false_penalty) * float(metrics["false_correction_rate"])
                + 2.0 * yaw0_regret
            )
            candidate = (
                objective,
                float(metrics["false_correction_rate"]),
                -float(metrics["gain_vs_yaw0"]),
                float(metrics["guard_hold_rate"]),
                {**config, "false_penalty": float(false_penalty), "train_objective": float(objective)},
                metrics,
            )
            if best is None or candidate[:4] < best[:4]:
                best = candidate
    assert best is not None
    return best[4], best[5]


def evaluate_take_holdout(
    rows: Sequence[Mapping[str, object]],
    holdout_takes: Sequence[int],
    false_penalties: Sequence[float],
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    prediction_rows: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []
    for take in holdout_takes:
        train_rows = [row for row in rows if int(float(row.get("take", 0))) != int(take)]
        val_rows = [row for row in rows if int(float(row.get("take", 0))) == int(take)]
        config, train_metrics = choose_config(train_rows, false_penalties)
        val_metrics, guarded_rows = apply_guard(
            val_rows,
            "take_tuned_prediction_guard",
            lambda row, c=config: guard_from_config(row, c),
            config,
        )
        for row in guarded_rows:
            row["guard_holdout_take"] = int(take)
            prediction_rows.append(row)
        fold_rows.append(
            {
                "holdout_take": int(take),
                "n_train": len(train_rows),
                "n_val": len(val_rows),
                **{f"config_{key}": value for key, value in config.items()},
                "train_mean_loss": train_metrics["mean_loss"],
                "train_gain_vs_yaw0": train_metrics["gain_vs_yaw0"],
                "train_false_correction_rate": train_metrics["false_correction_rate"],
                "train_guard_hold_rate": train_metrics["guard_hold_rate"],
                "val_mean_loss": val_metrics["mean_loss"],
                "val_gain_vs_yaw0": val_metrics["gain_vs_yaw0"],
                "val_gain_vs_heuristic": val_metrics["gain_vs_heuristic"],
                "val_false_correction_rate": val_metrics["false_correction_rate"],
                "val_guard_hold_rate": val_metrics["guard_hold_rate"],
            }
        )
    aggregate = aggregate_rows(prediction_rows, "take_tuned_prediction_guard")
    return aggregate, fold_rows, prediction_rows


def base_as_guard_rows(rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    out = []
    for row in rows:
        selected_yaw = fnum(row.get("selected_yaw_deg"), 0.0)
        selected_loss = fnum(row.get("selected_loss"), 0.0)
        yaw0_loss = fnum(row.get("yaw0_loss"), 0.0)
        heuristic_loss = fnum(row.get("heuristic_loss"), 0.0)
        oracle_loss = fnum(row.get("oracle_loss"), 0.0)
        merged = dict(row)
        merged.update(
            {
                "policy": "task913_k4_base",
                "guard_hold": 0,
                "guarded_selected_yaw_deg": selected_yaw,
                "guarded_selected_loss": selected_loss,
                "guarded_gain_vs_yaw0": yaw0_loss - selected_loss,
                "guarded_gain_vs_heuristic": heuristic_loss - selected_loss,
                "guarded_oracle_gap": selected_loss - oracle_loss,
                "guarded_false_correction": int(abs(selected_yaw) > 1e-9 and selected_loss > yaw0_loss),
                "guarded_helpful_intervention": int(abs(selected_yaw) > 1e-9 and selected_loss < yaw0_loss),
            }
        )
        out.append(merged)
    return out


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = enrich_rows(read_csv(args.base_predictions), load_frame_features(args.frame_features))
    holdout_takes = parse_ints(args.holdout_takes)
    false_penalties = parse_floats(args.false_penalties)

    base_rows = base_as_guard_rows(rows)
    base_metrics = aggregate_rows(base_rows, "task913_k4_base")
    manual_metrics, manual_rows = apply_guard(
        rows,
        "manual_prediction_guard",
        guard_manual_composite,
        {
            "margin_threshold": 1.0,
            "segment_threshold": 12.0,
            "active_rate_threshold": 0.72,
            "dominant_threshold": 0.84,
            "gain_threshold": 5.0,
        },
    )
    tuned_metrics, fold_rows, tuned_rows = evaluate_take_holdout(rows, holdout_takes, false_penalties)

    all_prediction_rows = base_rows + manual_rows + tuned_rows
    false_rows = [
        row
        for row in all_prediction_rows
        if int(float(row.get("guarded_false_correction", 0))) == 1
    ]
    summary = {
        "config": json_safe(vars(args)),
        "policies": {
            "task913_k4_base": base_metrics,
            "manual_prediction_guard": manual_metrics,
            "take_tuned_prediction_guard": tuned_metrics,
        },
        "fold_summary": fold_rows,
        "winner_policy": min(
            ["manual_prediction_guard", "take_tuned_prediction_guard", "task913_k4_base"],
            key=lambda name: (
                float(
                    {
                        "task913_k4_base": base_metrics,
                        "manual_prediction_guard": manual_metrics,
                        "take_tuned_prediction_guard": tuned_metrics,
                    }[name]["mean_loss"]
                ),
                float(
                    {
                        "task913_k4_base": base_metrics,
                        "manual_prediction_guard": manual_metrics,
                        "take_tuned_prediction_guard": tuned_metrics,
                    }[name]["false_correction_rate"]
                ),
            ),
        ),
        "outputs": {
            "summary_json": args.output_root / "task915_summary.json",
            "file_predictions_csv": args.output_root / "task915_file_predictions.csv",
            "fold_summary_csv": args.output_root / "task915_fold_summary.csv",
            "false_corrections_csv": args.output_root / "task915_false_corrections.csv",
        },
        "notes": [
            "Guards only veto non-zero Task913 k4 yaw selections and fall back to yaw0.",
            "The manual guard uses prediction-only thresholds selected after Task914B diagnostics.",
            "The take-tuned guard chooses thresholds on non-held-out synthetic takes and evaluates on the held-out take.",
        ],
    }
    write_csv(args.output_root / "task915_file_predictions.csv", all_prediction_rows)
    write_csv(args.output_root / "task915_fold_summary.csv", fold_rows)
    write_csv(args.output_root / "task915_false_corrections.csv", false_rows)
    (args.output_root / "task915_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(summary["policies"]), indent=2, ensure_ascii=False))
    print(f"winner_policy={summary['winner_policy']}")
    print(f"summary: {args.output_root / 'task915_summary.json'}")


if __name__ == "__main__":
    main()
