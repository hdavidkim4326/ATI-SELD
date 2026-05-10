#!/usr/bin/env python3
"""Task911: reduce false corrections from the Task910 yaw selector.

Task910 proved that a learned selector can beat yaw0, heuristic, and the
train-selected fixed-yaw shortcut, but it still intervenes often and creates
false corrections.  Task911 changes the training target from absolute loss to
candidate gain:

    gain(yaw) = yaw0_loss - loss(yaw)

The policy only acts when the predicted gain and the predicted margin over
"hold" are large enough.  This is a file-level offline selector over the frozen
Task909 sweep outputs; no audio/model inference is rerun here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from train_task910_conservative_yaw_selector import (
    DEFAULT_TASK909_ROOT,
    actual_loss,
    aggregate_policy_rows,
    build_groups,
    build_summary,
    fixed_yaw_metrics,
    fit_ridge,
    fnum,
    group_action_features,
    json_safe,
    parse_float_list,
    parse_int_list,
    read_csv,
    state_features,
    wrap_deg,
    write_csv,
    yaw0_loss,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaw-sweep-rows",
        type=Path,
        default=DEFAULT_TASK909_ROOT / "yaw_sweep_rows.csv",
    )
    parser.add_argument(
        "--control-file-summary",
        type=Path,
        default=DEFAULT_TASK909_ROOT / "control_file_summary.csv",
    )
    parser.add_argument(
        "--task910-predictions",
        type=Path,
        default=ROOT
        / "physical_seld_results_runs_910/conservative_yaw_selector/task910_file_predictions.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_911/false_correction_guard",
    )
    parser.add_argument("--holdout-takes", default="1,2,3")
    parser.add_argument("--ridge-lambdas", default="0.01,0.03,0.1,0.3,1,3,10,30,100,300")
    parser.add_argument("--movement-costs", default="0,0.25,0.5,1,1.5,2,3,4,5,6,8,10")
    parser.add_argument("--gain-thresholds", default="0,0.25,0.5,0.75,1,1.5,2,2.5,3,4,5,6,8,10")
    parser.add_argument("--margin-thresholds", default="0,0.25,0.5,0.75,1,1.5,2,2.5,3,4,5,6")
    parser.add_argument(
        "--false-correction-penalty",
        type=float,
        default=10.0,
        help="Training objective penalty in degrees for choosing yaw worse than yaw0.",
    )
    parser.add_argument(
        "--intervention-penalty",
        type=float,
        default=0.15,
        help="Small objective penalty for high intervention rate.",
    )
    parser.add_argument("--min-train-intervention-rate", type=float, default=0.02)
    parser.add_argument("--max-train-false-rate", type=float, default=0.22)
    parser.add_argument(
        "--max-rules",
        type=int,
        default=3,
        help="Maximum number of train-fold-mined veto rules to add on top of Task910.",
    )
    parser.add_argument(
        "--rule-thresholds",
        default="15,20,25,30,35,40,45,50,60,70,80,90,105,120,135,150",
        help="Absolute yaw0 predicted-azimuth thresholds used for mined veto rules.",
    )
    parser.add_argument("--report-name", default="TASK911_REPORT.md")
    return parser.parse_args()


def build_gain_training_matrix(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    source_ids: Sequence[str],
    movement_cost: float,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for source_id in source_ids:
        group = groups[source_id]
        base = yaw0_loss(group)
        for yaw in sorted(group):
            penalty = float(movement_cost) * abs(float(yaw)) / 90.0
            xs.append(group_action_features(group, yaw))
            ys.append(base - actual_loss(group, yaw) - penalty)
    return np.vstack(xs), np.asarray(ys, dtype=np.float64)


def choose_by_gain_guard(
    model,
    group: Mapping[float, Mapping[str, str]],
    gain_threshold: float,
    margin_threshold: float,
) -> Tuple[float, Dict[str, float]]:
    yaws = sorted(group)
    x = np.vstack([group_action_features(group, yaw) for yaw in yaws])
    pred = model.predict(x)
    pred_by_yaw = {float(yaw): float(score) for yaw, score in zip(yaws, pred)}
    # Holding at yaw0 is exactly zero-gain by definition.  Force that anchor so
    # the guard threshold is interpreted consistently across folds.
    pred_by_yaw[0.0] = 0.0
    ranked = sorted(pred_by_yaw.items(), key=lambda kv: (-kv[1], abs(kv[0])))
    best_yaw, best_gain = ranked[0]
    second_gain = ranked[1][1] if len(ranked) > 1 else 0.0
    margin_over_second = best_gain - second_gain
    margin_over_hold = best_gain - pred_by_yaw[0.0]
    selected = best_yaw
    if (
        abs(best_yaw) < 1e-9
        or best_gain < float(gain_threshold)
        or margin_over_hold < float(margin_threshold)
    ):
        selected = 0.0
    return float(selected), {
        "predicted_best_gain": float(best_gain),
        "predicted_selected_gain": float(pred_by_yaw[selected]),
        "predicted_second_gain": float(second_gain),
        "predicted_margin": float(margin_over_second),
        "predicted_margin_over_hold": float(margin_over_hold),
    }


def choose_rule_guarded_task910(
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
) -> Tuple[float, Dict[str, float]]:
    """A simple interpretable guard found from Task910 false-correction analysis.

    This is not the main learned policy.  It is a diagnostic rule: avoid the
    worst `-90` bell shortcut around +/-30 deg when yaw0 prediction is already
    close to the source.  It intentionally uses only yaw0 predicted azimuth,
    class, and the scorer output supplied in summary_row when available.
    """
    selected = float(summary_row.get("task910_selected_yaw_deg", 0.0))
    pred_az = wrap_deg(fnum(summary_row.get("yaw0_mean_predicted_azimuth_deg"), 0.0))
    class_slugs = str(summary_row.get("class_slugs", ""))
    veto = 0
    if class_slugs == "bell" and selected == -90.0 and abs(pred_az) <= 45.0:
        selected = 0.0
        veto = 1
    return selected, {
        "rule_veto": float(veto),
        "predicted_best_gain": 0.0,
        "predicted_selected_gain": 0.0,
        "predicted_second_gain": 0.0,
        "predicted_margin": 0.0,
        "predicted_margin_over_hold": 0.0,
    }


def rule_fires(rule: Mapping[str, object], summary_row: Mapping[str, str]) -> bool:
    selected = fnum(summary_row.get("task910_selected_yaw_deg"), 0.0)
    if abs(selected) < 1e-9:
        return False
    rule_class = str(rule.get("class_slugs", "*"))
    if rule_class != "*" and str(summary_row.get("class_slugs", "")) != rule_class:
        return False
    rule_yaw = rule.get("selected_yaw_deg", "*")
    if rule_yaw != "*" and abs(float(rule_yaw) - selected) > 1e-6:
        return False
    abs_pred_az = abs(wrap_deg(fnum(summary_row.get("yaw0_mean_predicted_azimuth_deg"), 0.0)))
    threshold = float(rule["threshold"])
    mode = str(rule.get("mode", "abs_le"))
    if mode == "abs_le":
        return abs_pred_az <= threshold
    if mode == "abs_ge":
        return abs_pred_az >= threshold
    raise ValueError(f"unknown rule mode: {mode}")


def choose_by_rule_list(
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
    rules: Sequence[Mapping[str, object]],
) -> Tuple[float, Dict[str, float]]:
    selected = fnum(summary_row.get("task910_selected_yaw_deg"), 0.0)
    fired = [rule for rule in rules if rule_fires(rule, summary_row)]
    if fired:
        selected = 0.0
    return selected, {
        "rule_veto": float(bool(fired)),
        "num_rules": float(len(rules)),
        "fired_rule_count": float(len(fired)),
        "predicted_best_gain": 0.0,
        "predicted_selected_gain": 0.0,
        "predicted_second_gain": 0.0,
        "predicted_margin": 0.0,
        "predicted_margin_over_hold": 0.0,
    }


def generate_candidate_rules(
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    thresholds: Sequence[float],
) -> List[Dict[str, object]]:
    train_rows = [summary[source_id] for source_id in train_ids]
    class_values = ["*"] + sorted({str(row.get("class_slugs", "")) for row in train_rows if row.get("class_slugs")})
    selected_yaws = ["*"] + sorted(
        {
            fnum(row.get("task910_selected_yaw_deg"), 0.0)
            for row in train_rows
            if abs(fnum(row.get("task910_selected_yaw_deg"), 0.0)) > 1e-9
        }
    )
    rules: List[Dict[str, object]] = []
    seen = set()
    for class_slugs in class_values:
        for selected_yaw in selected_yaws:
            for mode in ("abs_le", "abs_ge"):
                for threshold in thresholds:
                    rule = {
                        "class_slugs": class_slugs,
                        "selected_yaw_deg": selected_yaw,
                        "mode": mode,
                        "threshold": float(threshold),
                    }
                    key = json.dumps(rule, sort_keys=True)
                    if key in seen:
                        continue
                    seen.add(key)
                    fired = sum(1 for row in train_rows if rule_fires(rule, row))
                    if fired >= 2:
                        rule["train_fire_count"] = int(fired)
                        rules.append(rule)
    return rules


def tune_rule_guard(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    thresholds: Sequence[float],
    false_penalty: float,
    intervention_penalty: float,
    max_rules: int,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    candidates = generate_candidate_rules(summary, train_ids, thresholds)
    selected_rules: List[Dict[str, object]] = []

    def score(rules: Sequence[Mapping[str, object]]) -> Tuple[float, Dict[str, object]]:
        metrics, _ = evaluate_policy(
            groups,
            summary,
            train_ids,
            lambda group, summary_row, rs=tuple(rules): choose_by_rule_list(group, summary_row, rs),
            "mined_rule_guarded_task910",
        )
        objective = (
            float(metrics["mean_loss"])
            + false_penalty * float(metrics["false_correction_rate"])
            + intervention_penalty * float(metrics["intervention_rate"])
        )
        return float(objective), metrics

    current_objective, current_metrics = score(selected_rules)
    for _ in range(max(0, int(max_rules))):
        best_candidate = None
        for rule in candidates:
            if rule in selected_rules:
                continue
            objective, metrics = score(selected_rules + [rule])
            candidate = (
                objective,
                float(metrics["false_correction_rate"]),
                float(metrics["mean_loss"]),
                -float(rule.get("train_fire_count", 0)),
                rule,
                metrics,
            )
            if best_candidate is None or candidate[:4] < best_candidate[:4]:
                best_candidate = candidate
        if best_candidate is None:
            break
        if best_candidate[0] >= current_objective - 1e-9:
            break
        selected_rules.append(dict(best_candidate[4]))
        current_objective = float(best_candidate[0])
        current_metrics = dict(best_candidate[5])

    config = {
        "rules": selected_rules,
        "train_objective": current_objective,
        "train_metrics": current_metrics,
        "candidate_rule_count": len(candidates),
    }
    return selected_rules, config


def evaluate_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    source_ids: Sequence[str],
    chooser,
    policy_name: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    losses: List[float] = []
    yaw0_losses: List[float] = []
    heuristic_losses: List[float] = []
    oracle_losses: List[float] = []
    selected_yaws: List[float] = []
    false_corrections = 0
    helpful_interventions = 0
    interventions = 0
    for source_id in source_ids:
        group = groups[source_id]
        summary_row = summary[source_id]
        selected_yaw, pred_info = chooser(group, summary_row)
        selected_loss = actual_loss(group, selected_yaw)
        base_loss = yaw0_loss(group)
        heuristic_loss = fnum(summary_row["heuristic_loss"])
        oracle_loss = fnum(summary_row["oracle_loss"])
        if abs(selected_yaw) > 1e-9:
            interventions += 1
            if selected_loss > base_loss:
                false_corrections += 1
            elif selected_loss < base_loss:
                helpful_interventions += 1
        losses.append(selected_loss)
        yaw0_losses.append(base_loss)
        heuristic_losses.append(heuristic_loss)
        oracle_losses.append(oracle_loss)
        selected_yaws.append(selected_yaw)
        rows.append(
            {
                "source_id": source_id,
                "policy": policy_name,
                "source_wav": summary_row["source_wav"],
                "class_slugs": summary_row["class_slugs"],
                "take": int(float(summary_row["take"])),
                "angle_deg": fnum(summary_row["angle_deg"]),
                "yaw0_mean_predicted_azimuth_deg": fnum(summary_row["yaw0_mean_predicted_azimuth_deg"]),
                "selected_yaw_deg": selected_yaw,
                "selected_loss": selected_loss,
                "yaw0_loss": base_loss,
                "gain_vs_yaw0": base_loss - selected_loss,
                "heuristic_yaw_deg": fnum(summary_row["heuristic_yaw_deg"]),
                "heuristic_loss": heuristic_loss,
                "gain_vs_heuristic": heuristic_loss - selected_loss,
                "oracle_yaw_deg": fnum(summary_row["oracle_yaw_deg"]),
                "oracle_loss": oracle_loss,
                "oracle_gap": selected_loss - oracle_loss,
                "false_correction": int(abs(selected_yaw) > 1e-9 and selected_loss > base_loss),
                "helpful_intervention": int(abs(selected_yaw) > 1e-9 and selected_loss < base_loss),
                **pred_info,
            }
        )
    n = max(1, len(source_ids))
    metrics = {
        "policy": policy_name,
        "n": len(source_ids),
        "mean_loss": float(np.mean(losses)),
        "mean_yaw0_loss": float(np.mean(yaw0_losses)),
        "mean_heuristic_loss": float(np.mean(heuristic_losses)),
        "mean_oracle_loss": float(np.mean(oracle_losses)),
        "gain_vs_yaw0": float(np.mean(yaw0_losses) - np.mean(losses)),
        "gain_vs_heuristic": float(np.mean(heuristic_losses) - np.mean(losses)),
        "oracle_gap": float(np.mean(losses) - np.mean(oracle_losses)),
        "intervention_rate": float(interventions / n),
        "false_correction_rate": float(false_corrections / n),
        "helpful_intervention_rate": float(helpful_interventions / n),
        "selected_yaw_counts": {str(int(k)): int(v) for k, v in Counter(selected_yaws).items()},
    }
    return metrics, rows


def tune_gain_guard(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    lambdas: Sequence[float],
    movement_costs: Sequence[float],
    gain_thresholds: Sequence[float],
    margin_thresholds: Sequence[float],
    false_penalty: float,
    intervention_penalty: float,
    min_intervention_rate: float,
    max_train_false_rate: float,
) -> Tuple[object, Dict[str, object], Dict[str, object]]:
    best = None
    fallback = None
    for movement_cost in movement_costs:
        x_train, y_train = build_gain_training_matrix(groups, train_ids, movement_cost)
        for lam in lambdas:
            model = fit_ridge(x_train, y_train, lam)
            for gain_th in gain_thresholds:
                for margin_th in margin_thresholds:
                    metrics, _ = evaluate_policy(
                        groups,
                        summary,
                        train_ids,
                        lambda group, _summary_row, m=model, g=gain_th, mm=margin_th: choose_by_gain_guard(
                            m, group, g, mm
                        ),
                        "gain_guard",
                    )
                    objective = (
                        float(metrics["mean_loss"])
                        + false_penalty * float(metrics["false_correction_rate"])
                        + intervention_penalty * float(metrics["intervention_rate"])
                    )
                    candidate = (
                        objective,
                        -float(metrics["gain_vs_yaw0"]),
                        float(metrics["false_correction_rate"]),
                        {
                            "lambda": float(lam),
                            "movement_cost": float(movement_cost),
                            "gain_threshold": float(gain_th),
                            "margin_threshold": float(margin_th),
                            "train_objective": float(objective),
                            "train_metrics": metrics,
                        },
                        model,
                    )
                    if fallback is None or candidate[:3] < fallback[:3]:
                        fallback = candidate
                    if float(metrics["intervention_rate"]) < min_intervention_rate:
                        continue
                    if float(metrics["false_correction_rate"]) > max_train_false_rate:
                        continue
                    if best is None or candidate[:3] < best[:3]:
                        best = candidate
    chosen = best or fallback
    assert chosen is not None
    return chosen[4], chosen[3], chosen[3]["train_metrics"]


def read_task910_predictions(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    rows = read_csv(path)
    out = {}
    for row in rows:
        if row.get("policy") == "ridge_scorer":
            out[str(row["source_id"])] = row
    return out


def merge_task910_into_summary(
    summary: Dict[str, Dict[str, str]],
    task910_rows: Mapping[str, Mapping[str, str]],
) -> Dict[str, Dict[str, str]]:
    merged = {k: dict(v) for k, v in summary.items()}
    for source_id, row in task910_rows.items():
        if source_id not in merged:
            continue
        merged[source_id]["task910_selected_yaw_deg"] = row.get("selected_yaw_deg", "0")
        merged[source_id]["task910_selected_loss"] = row.get("selected_loss", "")
        merged[source_id]["task910_gain_vs_yaw0"] = row.get("gain_vs_yaw0", "")
    return merged


def aggregate_policy_rows(rows: Sequence[Mapping[str, object]], policy: str) -> Dict[str, object]:
    selected = [row for row in rows if row["policy"] == policy]
    n = max(1, len(selected))
    yaws = [float(row["selected_yaw_deg"]) for row in selected]
    interventions = sum(1 for yaw in yaws if abs(yaw) > 1e-9)

    def mean(key: str) -> float:
        return float(np.mean([float(row[key]) for row in selected])) if selected else math.nan

    return {
        "policy": policy,
        "n": len(selected),
        "mean_loss": mean("selected_loss"),
        "mean_yaw0_loss": mean("yaw0_loss"),
        "mean_heuristic_loss": mean("heuristic_loss"),
        "mean_oracle_loss": mean("oracle_loss"),
        "gain_vs_yaw0": mean("gain_vs_yaw0"),
        "gain_vs_heuristic": mean("gain_vs_heuristic"),
        "oracle_gap": mean("oracle_gap"),
        "intervention_rate": float(interventions / n),
        "false_correction_rate": float(sum(int(row["false_correction"]) for row in selected) / n),
        "helpful_intervention_rate": float(sum(int(row["helpful_intervention"]) for row in selected) / n),
        "selected_yaw_counts": {str(int(k)): int(v) for k, v in Counter(yaws).items()},
    }


def false_correction_table(rows: Sequence[Mapping[str, object]], policy: str) -> List[Dict[str, object]]:
    selected = [row for row in rows if row["policy"] == policy and int(row["false_correction"])]
    out = []
    for row in sorted(selected, key=lambda r: float(r["gain_vs_yaw0"])):
        out.append(
            {
                "source_id": row["source_id"],
                "class_slugs": row["class_slugs"],
                "take": row["take"],
                "angle_deg": row["angle_deg"],
                "yaw0_mean_predicted_azimuth_deg": row["yaw0_mean_predicted_azimuth_deg"],
                "selected_yaw_deg": row["selected_yaw_deg"],
                "yaw0_loss": row["yaw0_loss"],
                "selected_loss": row["selected_loss"],
                "gain_vs_yaw0": row["gain_vs_yaw0"],
                "heuristic_yaw_deg": row["heuristic_yaw_deg"],
                "gain_vs_heuristic": row["gain_vs_heuristic"],
                "oracle_yaw_deg": row["oracle_yaw_deg"],
            }
        )
    return out


def markdown_report(summary: Mapping[str, object], false_rows: Sequence[Mapping[str, object]], path: Path) -> None:
    agg = summary["aggregate"]
    winner = summary["winner_policy"]
    lines = [
        "# Task911 false-correction guard",
        "",
        "## Goal",
        "",
        "Task910 beat yaw0/heuristic/fixed-yaw, but false corrections were still high.",
        "Task911 trains a gain guard that predicts candidate benefit directly and acts only when predicted gain is sufficiently reliable.",
        "It also tests a Task910 veto guard whose rules are mined only from each train fold; any `manual_` policy is diagnostic and excluded from winner selection.",
        "",
        "## Baselines",
        "",
        f"- yaw0 mean loss: `{agg['yaw0_mean_loss']:.3f}`",
        f"- heuristic mean loss: `{agg['heuristic_mean_loss']:.3f}`",
        f"- task910 ridge mean loss: `{agg['task910_ridge_mean_loss']:.3f}`",
        f"- oracle mean loss: `{agg['oracle_mean_loss']:.3f}`",
        "",
        "## Learned Policies",
        "",
    ]
    for name, metrics in agg["policies"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- mean loss: `{metrics['mean_loss']:.3f}`",
                f"- gain vs yaw0: `{metrics['gain_vs_yaw0']:.3f}`",
                f"- gain vs heuristic: `{metrics['gain_vs_heuristic']:.3f}`",
                f"- gain vs task910 ridge: `{agg['task910_ridge_mean_loss'] - metrics['mean_loss']:.3f}`",
                f"- false correction rate: `{metrics['false_correction_rate']:.3f}`",
                f"- intervention rate: `{metrics['intervention_rate']:.3f}`",
                f"- selected yaw counts: `{metrics['selected_yaw_counts']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Winner",
            "",
            f"- winner policy: `{winner}`",
            "",
            "## Remaining False Corrections",
            "",
        ]
    )
    for row in false_rows[:12]:
        lines.append(
            f"- `{row['source_id']}` class={row['class_slugs']} angle={float(row['angle_deg']):+.0f} "
            f"selected={float(row['selected_yaw_deg']):+.0f} gain={float(row['gain_vs_yaw0']):+.2f}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    winner_metrics = agg["policies"][winner]
    if winner_metrics["false_correction_rate"] < agg["task910_false_correction_rate"]:
        lines.append("- False correction was reduced relative to Task910.")
    else:
        lines.append("- False correction was not reduced relative to Task910.")
    if winner_metrics["mean_loss"] < agg["task910_ridge_mean_loss"]:
        lines.append("- Mean loss also improved over Task910.")
    else:
        lines.append("- Mean loss did not improve over Task910; the guard is a safer diagnostic variant rather than a new winner.")
    lines.append("- Next step: add frame-level confidence/dispersion features, because file-level yaw0 summaries cannot reliably distinguish all risky cases.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    yaw_rows = read_csv(args.yaw_sweep_rows)
    control_summary = read_csv(args.control_file_summary)
    groups = build_groups(yaw_rows)
    summary = merge_task910_into_summary(build_summary(control_summary), read_task910_predictions(args.task910_predictions))
    source_ids = sorted(set(groups) & set(summary))
    holdout_takes = parse_int_list(args.holdout_takes)
    lambdas = parse_float_list(args.ridge_lambdas)
    movement_costs = parse_float_list(args.movement_costs)
    gain_thresholds = parse_float_list(args.gain_thresholds)
    margin_thresholds = parse_float_list(args.margin_thresholds)
    rule_thresholds = parse_float_list(args.rule_thresholds)
    yaws = sorted(next(iter(groups.values())).keys())

    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    fixed_rows: List[Dict[str, object]] = []

    for holdout_take in holdout_takes:
        train_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) != int(holdout_take)]
        val_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) == int(holdout_take)]
        train_fixed = [fixed_yaw_metrics(groups, train_ids, yaw) for yaw in yaws]
        best_fixed = min(train_fixed, key=lambda row: (float(row["mean_loss"]), abs(float(row["yaw"]))))
        val_best_fixed = fixed_yaw_metrics(groups, val_ids, float(best_fixed["yaw"]))
        fixed_rows.append(
            {
                "holdout_take": int(holdout_take),
                "train_best_fixed_yaw": best_fixed["yaw"],
                "train_best_fixed_loss": best_fixed["mean_loss"],
                "val_best_fixed_loss": val_best_fixed["mean_loss"],
            }
        )

        model, config, _train_metrics = tune_gain_guard(
            groups,
            summary,
            train_ids,
            lambdas,
            movement_costs,
            gain_thresholds,
            margin_thresholds,
            float(args.false_correction_penalty),
            float(args.intervention_penalty),
            float(args.min_train_intervention_rate),
            float(args.max_train_false_rate),
        )
        metrics, rows = evaluate_policy(
            groups,
            summary,
            val_ids,
            lambda group, _summary_row, m=model, c=config: choose_by_gain_guard(
                m, group, c["gain_threshold"], c["margin_threshold"]
            ),
            "gain_guard",
        )
        for row in rows:
            row["holdout_take"] = int(holdout_take)
            prediction_rows.append(row)
        fold_rows.append(
            {
                "holdout_take": int(holdout_take),
                "policy": "gain_guard",
                "train_config": json.dumps(json_safe({k: v for k, v in config.items() if k != "train_metrics"}), sort_keys=True),
                "train_objective": config["train_objective"],
                "train_mean_loss": config["train_metrics"]["mean_loss"],
                "train_gain_vs_yaw0": config["train_metrics"]["gain_vs_yaw0"],
                "train_false_correction_rate": config["train_metrics"]["false_correction_rate"],
                "val_mean_loss": metrics["mean_loss"],
                "val_gain_vs_yaw0": metrics["gain_vs_yaw0"],
                "val_gain_vs_heuristic": metrics["gain_vs_heuristic"],
                "val_oracle_gap": metrics["oracle_gap"],
                "val_intervention_rate": metrics["intervention_rate"],
                "val_false_correction_rate": metrics["false_correction_rate"],
                "val_selected_yaw_counts": json.dumps(metrics["selected_yaw_counts"], sort_keys=True),
                "train_best_fixed_yaw": best_fixed["yaw"],
                "val_best_fixed_loss": val_best_fixed["mean_loss"],
            }
        )

        if args.task910_predictions.exists():
            rule_variants = [
                ("balanced_rule_guarded_task910", 0.0, 1),
                (
                    "conservative_rule_guarded_task910",
                    float(args.false_correction_penalty),
                    int(args.max_rules),
                ),
            ]
            for policy_name, rule_false_penalty, rule_max_rules in rule_variants:
                mined_rules, rule_config = tune_rule_guard(
                    groups,
                    summary,
                    train_ids,
                    rule_thresholds,
                    float(rule_false_penalty),
                    float(args.intervention_penalty),
                    int(rule_max_rules),
                )
                mined_metrics, mined_rows = evaluate_policy(
                    groups,
                    summary,
                    val_ids,
                    lambda group, summary_row, rs=tuple(mined_rules): choose_by_rule_list(group, summary_row, rs),
                    policy_name,
                )
                for row in mined_rows:
                    row["holdout_take"] = int(holdout_take)
                    prediction_rows.append(row)
                fold_rows.append(
                    {
                        "holdout_take": int(holdout_take),
                        "policy": policy_name,
                        "train_config": json.dumps(
                            json_safe(
                                dict(
                                    {
                                        k: v
                                        for k, v in rule_config.items()
                                        if k != "train_metrics"
                                    },
                                    rule_false_correction_penalty=rule_false_penalty,
                                    rule_max_rules=rule_max_rules,
                                )
                            ),
                            sort_keys=True,
                        ),
                        "train_objective": rule_config["train_objective"],
                        "train_mean_loss": rule_config["train_metrics"]["mean_loss"],
                        "train_gain_vs_yaw0": rule_config["train_metrics"]["gain_vs_yaw0"],
                        "train_false_correction_rate": rule_config["train_metrics"]["false_correction_rate"],
                        "val_mean_loss": mined_metrics["mean_loss"],
                        "val_gain_vs_yaw0": mined_metrics["gain_vs_yaw0"],
                        "val_gain_vs_heuristic": mined_metrics["gain_vs_heuristic"],
                        "val_oracle_gap": mined_metrics["oracle_gap"],
                        "val_intervention_rate": mined_metrics["intervention_rate"],
                        "val_false_correction_rate": mined_metrics["false_correction_rate"],
                        "val_selected_yaw_counts": json.dumps(mined_metrics["selected_yaw_counts"], sort_keys=True),
                        "train_best_fixed_yaw": best_fixed["yaw"],
                        "val_best_fixed_loss": val_best_fixed["mean_loss"],
                    }
                )

            # Diagnostic interpretable guard applied to Task910 selections.  This
            # rule was derived from all Task910 failures, so keep it separate
            # from the practical winner selection.
            rule_metrics, rule_rows = evaluate_policy(
                groups,
                summary,
                val_ids,
                choose_rule_guarded_task910,
                "manual_rule_guarded_task910",
            )
            for row in rule_rows:
                row["holdout_take"] = int(holdout_take)
                prediction_rows.append(row)
            fold_rows.append(
                {
                    "holdout_take": int(holdout_take),
                    "policy": "manual_rule_guarded_task910",
                    "train_config": "{}",
                    "train_objective": "",
                    "train_mean_loss": "",
                    "train_gain_vs_yaw0": "",
                    "train_false_correction_rate": "",
                    "val_mean_loss": rule_metrics["mean_loss"],
                    "val_gain_vs_yaw0": rule_metrics["gain_vs_yaw0"],
                    "val_gain_vs_heuristic": rule_metrics["gain_vs_heuristic"],
                    "val_oracle_gap": rule_metrics["oracle_gap"],
                    "val_intervention_rate": rule_metrics["intervention_rate"],
                    "val_false_correction_rate": rule_metrics["false_correction_rate"],
                    "val_selected_yaw_counts": json.dumps(rule_metrics["selected_yaw_counts"], sort_keys=True),
                    "train_best_fixed_yaw": best_fixed["yaw"],
                    "val_best_fixed_loss": val_best_fixed["mean_loss"],
                }
            )

    policies = {
        policy: aggregate_policy_rows(prediction_rows, policy)
        for policy in sorted(set(row["policy"] for row in prediction_rows))
    }
    task910_rows = [row for row in read_csv(args.task910_predictions) if row.get("policy") == "ridge_scorer"] if args.task910_predictions.exists() else []
    task910_mean_loss = float(np.mean([fnum(row["selected_loss"]) for row in task910_rows])) if task910_rows else math.nan
    task910_false_rate = float(np.mean([int(row["false_correction"]) for row in task910_rows])) if task910_rows else math.nan

    practical_policy_names = [name for name in policies if not str(name).startswith("manual_")]
    winner_policy = min(
        practical_policy_names,
        key=lambda name: (
            float(policies[name]["mean_loss"]),
            float(policies[name]["false_correction_rate"]),
        ),
    )
    yaw0_mean = policies[winner_policy]["mean_yaw0_loss"]
    heuristic_mean = policies[winner_policy]["mean_heuristic_loss"]
    oracle_mean = policies[winner_policy]["mean_oracle_loss"]
    train_best_fixed_mean = float(np.mean([float(row["val_best_fixed_loss"]) for row in fixed_rows]))

    summary_obj = {
        "config": {
            "yaw_sweep_rows": args.yaw_sweep_rows,
            "control_file_summary": args.control_file_summary,
            "task910_predictions": args.task910_predictions,
            "output_root": args.output_root,
            "holdout_takes": holdout_takes,
            "ridge_lambdas": lambdas,
            "movement_costs": movement_costs,
            "gain_thresholds": gain_thresholds,
            "margin_thresholds": margin_thresholds,
            "rule_thresholds": rule_thresholds,
            "max_rules": args.max_rules,
            "false_correction_penalty": args.false_correction_penalty,
            "intervention_penalty": args.intervention_penalty,
            "max_train_false_rate": args.max_train_false_rate,
            "state_uses_ground_truth_angle": False,
        },
        "aggregate": {
            "n_files": len(source_ids),
            "yaw0_mean_loss": yaw0_mean,
            "heuristic_mean_loss": heuristic_mean,
            "oracle_mean_loss": oracle_mean,
            "train_best_fixed_mean_loss": train_best_fixed_mean,
            "task910_ridge_mean_loss": task910_mean_loss,
            "task910_false_correction_rate": task910_false_rate,
            "policies": policies,
        },
        "winner_policy": winner_policy,
        "outputs": {
            "summary_json": args.output_root / "task911_summary.json",
            "fold_summary_csv": args.output_root / "task911_fold_summary.csv",
            "file_predictions_csv": args.output_root / "task911_file_predictions.csv",
            "false_corrections_csv": args.output_root / "task911_false_corrections.csv",
            "report": args.output_root / args.report_name,
        },
    }

    false_rows = false_correction_table(prediction_rows, winner_policy)
    write_csv(args.output_root / "task911_fold_summary.csv", fold_rows)
    write_csv(args.output_root / "task911_file_predictions.csv", prediction_rows)
    write_csv(args.output_root / "task911_false_corrections.csv", false_rows)
    with (args.output_root / "task911_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary_obj), f, indent=2, ensure_ascii=False)
    markdown_report(summary_obj, false_rows, args.output_root / args.report_name)

    print(json.dumps(json_safe(summary_obj["aggregate"]), indent=2, ensure_ascii=False))
    print(f"winner_policy={winner_policy}")
    print(f"summary: {args.output_root / 'task911_summary.json'}")
    print(f"report:  {args.output_root / args.report_name}")


if __name__ == "__main__":
    main()
