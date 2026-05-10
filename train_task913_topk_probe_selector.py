#!/usr/bin/env python3
"""Task913: top-k candidate-probe selector.

Task912 showed that candidate-frame features are strong when all yaw candidates
are probed, but that is expensive.  Task913 keeps the same candidate-frame
scorer idea and restricts evaluation to cheap top-k proposal sets:

* yaw0 / hold
* heuristic centering yaw
* Task910 selected yaw
* train-selected fixed yaw
* fixed extremes and local neighbors, depending on proposal strategy

The goal is to approach Task912 full-probe quality while probing fewer yaw
candidates per file.  This is still an offline/probe selector; unlike Task910,
it assumes we can evaluate SED/DOA frame diagnostics for the proposed candidate
yaws before final selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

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
    json_safe,
    parse_float_list,
    parse_int_list,
    read_csv,
    wrap_deg,
    write_csv,
    yaw0_loss,
)
from train_task912_frame_feature_selector import (
    build_training_matrix,
    choose_by_frame_scorer,
    load_or_build_frame_features,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_TASK912_ROOT = ROOT / "physical_seld_results_runs_912/frame_feature_selector"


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
        "--frame-features",
        type=Path,
        default=DEFAULT_TASK912_ROOT / "task912_frame_features.csv",
    )
    parser.add_argument(
        "--task910-predictions",
        type=Path,
        default=ROOT
        / "physical_seld_results_runs_910/conservative_yaw_selector/task910_file_predictions.csv",
    )
    parser.add_argument(
        "--task912-summary",
        type=Path,
        default=DEFAULT_TASK912_ROOT / "task912_summary.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_913/topk_probe_selector",
    )
    parser.add_argument("--holdout-takes", default="1,2,3")
    parser.add_argument("--ridge-lambdas", default="1,10,100")
    parser.add_argument("--movement-costs", default="0,1")
    parser.add_argument("--gain-thresholds", default="0,1,2")
    parser.add_argument("--margin-thresholds", default="0,1")
    parser.add_argument("--false-correction-penalties", default="0,2")
    parser.add_argument("--topk-values", default="2,3,4,7")
    parser.add_argument(
        "--proposal-strategies",
        default="core,core_fixed_neighbors,all",
    )
    parser.add_argument("--min-train-intervention-rate", type=float, default=0.02)
    parser.add_argument("--report-name", default="TASK913_REPORT.md")
    return parser.parse_args()


def load_frame_feature_map(path: Path) -> Dict[Tuple[str, float], Dict[str, str]]:
    return {
        (str(row["source_id"]), float(row["virtual_yaw_deg"])): dict(row)
        for row in read_csv(path)
    }


def read_task910_predictions(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    rows = read_csv(path)
    return {row["source_id"]: row for row in rows if row.get("policy") == "ridge_scorer"}


def merge_task910_summary(
    summary: Mapping[str, Mapping[str, str]],
    task910_rows: Mapping[str, Mapping[str, str]],
) -> Dict[str, Dict[str, str]]:
    merged = {sid: dict(row) for sid, row in summary.items()}
    for sid, row in task910_rows.items():
        if sid not in merged:
            continue
        merged[sid]["task910_selected_yaw_deg"] = row.get("selected_yaw_deg", "0")
        merged[sid]["task910_selected_loss"] = row.get("selected_loss", "")
        merged[sid]["task910_gain_vs_yaw0"] = row.get("gain_vs_yaw0", "")
    return merged


def nearest_yaw(yaw: float, available_yaws: Sequence[float]) -> float:
    return float(min(available_yaws, key=lambda cand: (abs(wrap_deg(float(cand) - float(yaw))), abs(float(cand)))))


def add_unique_yaw(out: List[float], yaw: float, available_yaws: Sequence[float]) -> None:
    candidate = nearest_yaw(float(yaw), available_yaws)
    if all(abs(candidate - existing) > 1e-9 for existing in out):
        out.append(candidate)


def proposal_pool(
    strategy: str,
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
    train_best_fixed_yaw: float,
) -> List[float]:
    available = sorted(float(yaw) for yaw in group)
    out: List[float] = []
    heuristic_yaw = fnum(summary_row.get("heuristic_yaw_deg"), 0.0)
    task910_yaw = fnum(summary_row.get("task910_selected_yaw_deg"), 0.0)
    mean_pred = fnum(summary_row.get("yaw0_mean_predicted_azimuth_deg"), 0.0)
    center_yaw = -mean_pred

    add_unique_yaw(out, 0.0, available)
    add_unique_yaw(out, heuristic_yaw, available)
    add_unique_yaw(out, task910_yaw, available)

    if strategy in {"core_fixed", "core_fixed_neighbors"}:
        add_unique_yaw(out, train_best_fixed_yaw, available)
        add_unique_yaw(out, -90.0, available)
        add_unique_yaw(out, 90.0, available)

    if strategy in {"core_neighbors", "core_fixed_neighbors"}:
        for base in (heuristic_yaw, task910_yaw, center_yaw):
            add_unique_yaw(out, base - 30.0, available)
            add_unique_yaw(out, base + 30.0, available)

    if strategy == "all":
        for yaw in available:
            add_unique_yaw(out, yaw, available)

    # Keep a deterministic tail so top-k can grow gracefully.
    for yaw in (-90.0, 90.0, -60.0, 60.0, -30.0, 30.0):
        add_unique_yaw(out, yaw, available)
    return out


def topk_candidates(
    strategy: str,
    k: int,
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
    train_best_fixed_yaw: float,
) -> List[float]:
    pool = proposal_pool(strategy, group, summary_row, train_best_fixed_yaw)
    return pool[: max(1, min(int(k), len(pool)))]


def choose_by_topk_probe(
    model,
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    strategy: str,
    k: int,
    train_best_fixed_yaw: float,
    gain_threshold: float,
    margin_threshold: float,
) -> Tuple[float, Dict[str, float]]:
    candidates = topk_candidates(strategy, k, group, summary_row, train_best_fixed_yaw)
    selected, info = choose_by_frame_scorer(
        model,
        {yaw: group[yaw] for yaw in candidates},
        frame_features,
        gain_threshold,
        margin_threshold,
        use_candidate_frame=True,
    )
    info.update(
        {
            "candidate_count": float(len(candidates)),
            "candidate_yaws": ";".join(str(int(yaw)) for yaw in candidates),
        }
    )
    return selected, info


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
    candidate_counts: List[float] = []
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
        candidate_counts.append(float(pred_info.get("candidate_count", len(group))))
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
        "mean_candidate_count": float(np.mean(candidate_counts)),
        "selected_yaw_counts": {str(int(k)): int(v) for k, v in Counter(selected_yaws).items()},
    }
    return metrics, rows


def tune_topk_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    lambdas: Sequence[float],
    movement_costs: Sequence[float],
    gain_thresholds: Sequence[float],
    margin_thresholds: Sequence[float],
    false_penalties: Sequence[float],
    min_intervention_rate: float,
    strategies: Sequence[str],
    topk_values: Sequence[int],
    train_best_fixed_yaw: float,
) -> Tuple[object, Dict[str, object]]:
    best = None
    fallback = None
    for movement_cost in movement_costs:
        x_train, y_train = build_training_matrix(
            groups,
            train_ids,
            frame_features,
            movement_cost=float(movement_cost),
            use_candidate_frame=True,
        )
        for lam in lambdas:
            model = fit_ridge(x_train, y_train, float(lam))
            for strategy in strategies:
                for topk in topk_values:
                    for gain_th in gain_thresholds:
                        for margin_th in margin_thresholds:
                            for false_penalty in false_penalties:
                                metrics, _ = evaluate_policy(
                                    groups,
                                    summary,
                                    train_ids,
                                    lambda group, summary_row, m=model, st=strategy, k=topk, g=gain_th, mm=margin_th: choose_by_topk_probe(
                                        m,
                                        group,
                                        summary_row,
                                        frame_features,
                                        st,
                                        k,
                                        train_best_fixed_yaw,
                                        g,
                                        mm,
                                    ),
                                    "topk_probe_selector",
                                )
                                objective = float(metrics["mean_loss"]) + float(false_penalty) * float(
                                    metrics["false_correction_rate"]
                                )
                                candidate = (
                                    objective,
                                    -float(metrics["gain_vs_yaw0"]),
                                    float(metrics["false_correction_rate"]),
                                    float(metrics["mean_candidate_count"]),
                                    {
                                        "lambda": float(lam),
                                        "movement_cost": float(movement_cost),
                                        "proposal_strategy": strategy,
                                        "topk": int(topk),
                                        "gain_threshold": float(gain_th),
                                        "margin_threshold": float(margin_th),
                                        "false_correction_penalty": float(false_penalty),
                                        "train_objective": float(objective),
                                        "train_metrics": metrics,
                                    },
                                    model,
                                )
                                if fallback is None or candidate[:4] < fallback[:4]:
                                    fallback = candidate
                                if float(metrics["intervention_rate"]) < float(min_intervention_rate):
                                    continue
                                if best is None or candidate[:4] < best[:4]:
                                    best = candidate
    chosen = best or fallback
    assert chosen is not None
    return chosen[5], chosen[4]


def read_task912_summary(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", {}).get("policies", {})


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
                "selected_yaw_deg": row["selected_yaw_deg"],
                "candidate_count": row.get("candidate_count", ""),
                "candidate_yaws": row.get("candidate_yaws", ""),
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
    practical_winner = summary.get("practical_winner_policy", winner)
    lines = [
        "# Task913 top-k probe selector",
        "",
        "## Goal",
        "",
        "Reduce Task912 candidate-frame probe cost by evaluating only a small proposed yaw subset.",
        "",
        "## Baselines",
        "",
        f"- yaw0 mean loss: `{agg['yaw0_mean_loss']:.3f}`",
        f"- heuristic mean loss: `{agg['heuristic_mean_loss']:.3f}`",
        f"- oracle mean loss: `{agg['oracle_mean_loss']:.3f}`",
    ]
    t912 = agg.get("task912_policies", {})
    if t912.get("candidate_frame_scorer"):
        cand = t912["candidate_frame_scorer"]
        lines.append(
            f"- task912 full candidate-frame: loss `{cand['mean_loss']:.3f}`, false `{cand['false_correction_rate']:.3f}`, candidates `7.0`"
        )
    metrics = agg["policies"][winner]
    practical_metrics = agg["policies"][practical_winner]
    lines.extend(
        [
            "",
            "## Winner",
            "",
            f"- overall winner policy: `{winner}`",
            f"- mean loss: `{metrics['mean_loss']:.3f}`",
            f"- gain vs yaw0: `{metrics['gain_vs_yaw0']:.3f}`",
            f"- gain vs heuristic: `{metrics['gain_vs_heuristic']:.3f}`",
            f"- false correction rate: `{metrics['false_correction_rate']:.3f}`",
            f"- mean candidate count: `{metrics['mean_candidate_count']:.2f}`",
            f"- selected yaw counts: `{metrics['selected_yaw_counts']}`",
            "",
            f"- practical sub-7 winner policy: `{practical_winner}`",
            f"- practical mean loss: `{practical_metrics['mean_loss']:.3f}`",
            f"- practical gain vs heuristic: `{practical_metrics['gain_vs_heuristic']:.3f}`",
            f"- practical false correction rate: `{practical_metrics['false_correction_rate']:.3f}`",
            f"- practical mean candidate count: `{practical_metrics['mean_candidate_count']:.2f}`",
            "",
            "## Budget Sweep",
            "",
        ]
    )
    for name, policy_metrics in sorted(agg["policies"].items(), key=lambda kv: float(kv[1]["mean_candidate_count"])):
        lines.append(
            f"- `{name}`: loss `{policy_metrics['mean_loss']:.3f}`, "
            f"gain_vs_heuristic `{policy_metrics['gain_vs_heuristic']:.3f}`, "
            f"false `{policy_metrics['false_correction_rate']:.3f}`, "
            f"candidates `{policy_metrics['mean_candidate_count']:.2f}`"
        )
    lines.extend(
        [
            "",
            "## Fold Configs",
            "",
        ]
    )
    for row in summary["fold_summary"]:
        lines.append(
            f"- holdout {row['holdout_take']}: strategy={row['proposal_strategy']} k={row['topk']} "
            f"val_loss={float(row['val_mean_loss']):.3f} candidates={float(row['val_mean_candidate_count']):.2f}"
        )
    lines.extend(["", "## Remaining False Corrections", ""])
    for row in false_rows[:12]:
        lines.append(
            f"- `{row['source_id']}` class={row['class_slugs']} angle={float(row['angle_deg']):+.0f} "
            f"selected={float(row['selected_yaw_deg']):+.0f} candidates={row['candidate_yaws']} gain={float(row['gain_vs_yaw0']):+.2f}"
        )
    lines.extend(["", "## Interpretation", ""])
    if t912.get("candidate_frame_scorer"):
        full = t912["candidate_frame_scorer"]
        lines.append(
            f"- Top-k probe gap to full Task912 is `{metrics['mean_loss'] - full['mean_loss']:.3f}` mean-loss points."
        )
        lines.append(
            f"- Practical sub-7 gap to full Task912 is `{practical_metrics['mean_loss'] - full['mean_loss']:.3f}` mean-loss points."
        )
    lines.append("- This is a practical bridge between Task910 one-shot selection and Task912 full probe-all-yaws selection.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    yaw_rows = read_csv(args.yaw_sweep_rows)
    control_summary = read_csv(args.control_file_summary)
    groups = build_groups(yaw_rows)
    summary = merge_task910_summary(build_summary(control_summary), read_task910_predictions(args.task910_predictions))
    frame_features = load_frame_feature_map(args.frame_features)
    source_ids = sorted(set(groups) & set(summary))
    source_ids = [
        source_id
        for source_id in source_ids
        if all((source_id, float(yaw)) in frame_features for yaw in groups[source_id])
    ]
    holdout_takes = parse_int_list(args.holdout_takes)
    lambdas = parse_float_list(args.ridge_lambdas)
    movement_costs = parse_float_list(args.movement_costs)
    gain_thresholds = parse_float_list(args.gain_thresholds)
    margin_thresholds = parse_float_list(args.margin_thresholds)
    false_penalties = parse_float_list(args.false_correction_penalties)
    topk_values = parse_int_list(args.topk_values)
    strategies = [token.strip() for token in str(args.proposal_strategies).split(",") if token.strip()]
    yaws = sorted(next(iter(groups.values())).keys())

    args.output_root.mkdir(parents=True, exist_ok=True)
    prediction_rows: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []
    fixed_rows: List[Dict[str, object]] = []

    for holdout_take in holdout_takes:
        train_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) != int(holdout_take)]
        val_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) == int(holdout_take)]
        train_fixed = [fixed_yaw_metrics(groups, train_ids, yaw) for yaw in yaws]
        best_fixed = min(train_fixed, key=lambda row: (float(row["mean_loss"]), abs(float(row["yaw"]))))
        train_best_fixed_yaw = float(best_fixed["yaw"])
        val_best_fixed = fixed_yaw_metrics(groups, val_ids, train_best_fixed_yaw)
        fixed_rows.append(
            {
                "holdout_take": int(holdout_take),
                "train_best_fixed_yaw": train_best_fixed_yaw,
                "val_best_fixed_loss": val_best_fixed["mean_loss"],
            }
        )
        for budget in topk_values:
            policy_name = f"topk_probe_k{int(budget)}"
            model, config = tune_topk_policy(
                groups,
                summary,
                train_ids,
                frame_features,
                lambdas,
                movement_costs,
                gain_thresholds,
                margin_thresholds,
                false_penalties,
                float(args.min_train_intervention_rate),
                strategies,
                [int(budget)],
                train_best_fixed_yaw,
            )
            metrics, rows = evaluate_policy(
                groups,
                summary,
                val_ids,
                lambda group, summary_row, m=model, c=config: choose_by_topk_probe(
                    m,
                    group,
                    summary_row,
                    frame_features,
                    c["proposal_strategy"],
                    c["topk"],
                    train_best_fixed_yaw,
                    c["gain_threshold"],
                    c["margin_threshold"],
                ),
                policy_name,
            )
            for row in rows:
                row["holdout_take"] = int(holdout_take)
                row["proposal_strategy"] = config["proposal_strategy"]
                row["topk"] = config["topk"]
                prediction_rows.append(row)
            fold_rows.append(
                {
                    "holdout_take": int(holdout_take),
                    "policy": policy_name,
                    "proposal_strategy": config["proposal_strategy"],
                    "topk": config["topk"],
                    "train_best_fixed_yaw": train_best_fixed_yaw,
                    "train_config": json.dumps(json_safe({k: v for k, v in config.items() if k != "train_metrics"}), sort_keys=True),
                    "train_objective": config["train_objective"],
                    "train_mean_loss": config["train_metrics"]["mean_loss"],
                    "train_gain_vs_yaw0": config["train_metrics"]["gain_vs_yaw0"],
                    "train_false_correction_rate": config["train_metrics"]["false_correction_rate"],
                    "train_mean_candidate_count": config["train_metrics"]["mean_candidate_count"],
                    "val_mean_loss": metrics["mean_loss"],
                    "val_gain_vs_yaw0": metrics["gain_vs_yaw0"],
                    "val_gain_vs_heuristic": metrics["gain_vs_heuristic"],
                    "val_oracle_gap": metrics["oracle_gap"],
                    "val_intervention_rate": metrics["intervention_rate"],
                    "val_false_correction_rate": metrics["false_correction_rate"],
                    "val_mean_candidate_count": metrics["mean_candidate_count"],
                    "val_selected_yaw_counts": json.dumps(metrics["selected_yaw_counts"], sort_keys=True),
                    "val_best_fixed_loss": val_best_fixed["mean_loss"],
                }
            )

    policies = {
        policy: aggregate_policy_rows(prediction_rows, policy)
        for policy in sorted(set(row["policy"] for row in prediction_rows))
    }
    for policy in policies:
        rows = [row for row in prediction_rows if row["policy"] == policy]
        policies[policy]["mean_candidate_count"] = float(np.mean([float(row["candidate_count"]) for row in rows]))
    winner_policy = min(
        policies,
        key=lambda name: (
            float(policies[name]["mean_loss"]),
            float(policies[name]["mean_candidate_count"]),
            float(policies[name]["false_correction_rate"]),
        ),
    )
    practical_candidates = [
        name for name, metrics in policies.items() if float(metrics.get("mean_candidate_count", 7.0)) < 7.0
    ]
    practical_winner_policy = min(
        practical_candidates,
        key=lambda name: (
            float(policies[name]["mean_loss"]),
            float(policies[name]["false_correction_rate"]),
            float(policies[name]["mean_candidate_count"]),
        ),
    ) if practical_candidates else winner_policy
    yaw0_mean = policies[winner_policy]["mean_yaw0_loss"]
    heuristic_mean = policies[winner_policy]["mean_heuristic_loss"]
    oracle_mean = policies[winner_policy]["mean_oracle_loss"]
    train_best_fixed_mean = float(np.mean([float(row["val_best_fixed_loss"]) for row in fixed_rows]))
    summary_obj = {
        "config": {
            "yaw_sweep_rows": args.yaw_sweep_rows,
            "control_file_summary": args.control_file_summary,
            "frame_features": args.frame_features,
            "task910_predictions": args.task910_predictions,
            "task912_summary": args.task912_summary,
            "output_root": args.output_root,
            "holdout_takes": holdout_takes,
            "ridge_lambdas": lambdas,
            "movement_costs": movement_costs,
            "gain_thresholds": gain_thresholds,
            "margin_thresholds": margin_thresholds,
            "false_correction_penalties": false_penalties,
            "topk_values": topk_values,
            "proposal_strategies": strategies,
            "state_uses_ground_truth_angle": False,
        },
        "aggregate": {
            "n_files": len(source_ids),
            "yaw0_mean_loss": yaw0_mean,
            "heuristic_mean_loss": heuristic_mean,
            "oracle_mean_loss": oracle_mean,
            "train_best_fixed_mean_loss": train_best_fixed_mean,
            "task912_policies": read_task912_summary(args.task912_summary),
            "policies": policies,
        },
        "fold_summary": fold_rows,
        "winner_policy": winner_policy,
        "practical_winner_policy": practical_winner_policy,
        "outputs": {
            "summary_json": args.output_root / "task913_summary.json",
            "fold_summary_csv": args.output_root / "task913_fold_summary.csv",
            "file_predictions_csv": args.output_root / "task913_file_predictions.csv",
            "false_corrections_csv": args.output_root / "task913_false_corrections.csv",
            "report": args.output_root / args.report_name,
        },
    }
    false_rows = false_correction_table(prediction_rows, winner_policy)
    write_csv(args.output_root / "task913_fold_summary.csv", fold_rows)
    write_csv(args.output_root / "task913_file_predictions.csv", prediction_rows)
    write_csv(args.output_root / "task913_false_corrections.csv", false_rows)
    with (args.output_root / "task913_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary_obj), f, indent=2, ensure_ascii=False)
    markdown_report(summary_obj, false_rows, args.output_root / args.report_name)
    print(json.dumps(json_safe(summary_obj["aggregate"]), indent=2, ensure_ascii=False))
    print(f"winner_policy={winner_policy}")
    print(f"summary: {args.output_root / 'task913_summary.json'}")
    print(f"report:  {args.output_root / args.report_name}")


if __name__ == "__main__":
    main()
