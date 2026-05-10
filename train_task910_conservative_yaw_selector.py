#!/usr/bin/env python3
"""Train/evaluate a conservative file-level yaw selector on Task909 sweeps.

Task909 established that yaw-augmented physical evaluation has real headroom:
yaw0 < heuristic < hindsight oracle.  This script asks the next practical
question: can a small L2 selector recover some of that headroom without falling
into a constant-yaw shortcut?

The selector is deliberately conservative and take-held-out:

* train on full-information yaw sweep rows from all non-held-out takes
* evaluate on the held-out take
* use only yaw0 observable summaries plus class identity as state features
* compare against yaw0, best fixed yaw, heuristic, and hindsight oracle

Two lightweight policy families are evaluated:

* ridge_scorer: predicts control loss for each candidate yaw and acts only when
  predicted gain/margin over yaw0 is large enough
* heuristic_gate: predicts whether the existing centering heuristic is safe and
  gates it against yaw0

No audio/model retraining happens here; this is a compact offline L2 policy
study over the frozen Task909 evaluator outputs.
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


ROOT = Path(__file__).resolve().parent
DEFAULT_TASK909_ROOT = ROOT / "physical_seld_results_runs_909/430_yaw_augmented_control_eval"
CLASS_NAMES = ["male_speech", "bell", "knock"]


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
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_910/conservative_yaw_selector",
    )
    parser.add_argument("--holdout-takes", default="1,2,3")
    parser.add_argument("--ridge-lambdas", default="0.01,0.03,0.1,0.3,1,3,10,30,100")
    parser.add_argument(
        "--movement-costs",
        default="0,0.5,1,2,3,4,5,6,8,10",
        help="Candidate training-time yaw movement costs. Scorer target is loss + cost * abs(yaw)/90.",
    )
    parser.add_argument("--gain-thresholds", default="0,0.5,1,1.5,2,3,4,5,6,8,10")
    parser.add_argument("--margin-thresholds", default="0,0.25,0.5,1,1.5,2,3,4,5")
    parser.add_argument(
        "--false-correction-penalty",
        type=float,
        default=2.0,
        help="Training objective penalty in degrees for choosing yaw worse than yaw0.",
    )
    parser.add_argument(
        "--min-train-intervention-rate",
        type=float,
        default=0.02,
        help="Avoid degenerate policies that never act unless no acting policy is viable.",
    )
    parser.add_argument("--report-name", default="TASK910_REPORT.md")
    return parser.parse_args()


def parse_float_list(text: str) -> List[float]:
    vals: List[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    return vals


def parse_int_list(text: str) -> List[int]:
    return [int(round(v)) for v in parse_float_list(text)]


def fnum(value: object, default: float = math.nan) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(str(key))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def wrap_deg(angle: float) -> float:
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    if wrapped == -180.0:
        return 180.0
    return wrapped


def trig_deg(angle: float) -> Tuple[float, float]:
    rad = math.radians(float(angle))
    return math.sin(rad), math.cos(rad)


def class_onehot(class_slugs: str) -> List[float]:
    tokens = {t.strip() for t in str(class_slugs).split(",") if t.strip()}
    return [1.0 if name in tokens else 0.0 for name in CLASS_NAMES]


def build_groups(rows: Iterable[Mapping[str, str]]) -> Dict[str, Dict[float, Dict[str, str]]]:
    groups: Dict[str, Dict[float, Dict[str, str]]] = defaultdict(dict)
    for row in rows:
        source_id = str(row["source_id"])
        yaw = float(row["virtual_yaw_deg"])
        groups[source_id][yaw] = dict(row)
    return dict(groups)


def build_summary(summary_rows: Iterable[Mapping[str, str]]) -> Dict[str, Dict[str, str]]:
    return {str(row["source_id"]): dict(row) for row in summary_rows}


def yaw0_row(group: Mapping[float, Mapping[str, str]]) -> Mapping[str, str]:
    if 0.0 not in group:
        raise KeyError("Missing yaw0 row")
    return group[0.0]


def state_features(group: Mapping[float, Mapping[str, str]]) -> np.ndarray:
    row0 = yaw0_row(group)
    mean_az = wrap_deg(fnum(row0.get("mean_predicted_azimuth_deg"), 0.0))
    s_az, c_az = trig_deg(mean_az)
    num_frames = max(1.0, fnum(row0.get("num_label_frames"), 1.0))
    pred_count = fnum(row0.get("pred_active_count"), 0.0)
    pred_rate = pred_count / num_frames
    duration_proxy = num_frames / 100.0
    abs_az = abs(mean_az) / 180.0
    class_vec = class_onehot(str(row0.get("class_slugs", "")))
    # Do not include ground-truth physical angle.  The state is what a local
    # file-level controller could know from yaw0 inference plus class identity.
    feats = [
        pred_rate,
        math.log1p(max(pred_count, 0.0)) / 5.0,
        math.log1p(max(num_frames, 1.0)) / 5.0,
        duration_proxy,
        s_az,
        c_az,
        abs_az,
        1.0 if mean_az >= 0.0 else -1.0,
        *class_vec,
    ]
    return np.asarray(feats, dtype=np.float64)


def action_features(state: np.ndarray, yaw: float, pred_az: float) -> np.ndarray:
    yaw = float(yaw)
    s_yaw, c_yaw = trig_deg(yaw)
    target = wrap_deg(pred_az + yaw)
    s_target, c_target = trig_deg(target)
    class_vec = state[-len(CLASS_NAMES) :]
    yaw_scaled = yaw / 90.0
    abs_yaw = abs(yaw) / 90.0
    interactions = class_vec * yaw_scaled
    return np.concatenate(
        [
            state,
            np.asarray(
                [
                    yaw_scaled,
                    abs_yaw,
                    s_yaw,
                    c_yaw,
                    s_target,
                    c_target,
                    abs(target) / 180.0,
                    state[4] * s_yaw,
                    state[5] * c_yaw,
                    state[6] * abs_yaw,
                ],
                dtype=np.float64,
            ),
            interactions,
        ]
    )


def group_action_features(group: Mapping[float, Mapping[str, str]], yaw: float) -> np.ndarray:
    state = state_features(group)
    pred_az = wrap_deg(fnum(yaw0_row(group).get("mean_predicted_azimuth_deg"), 0.0))
    return action_features(state, yaw, pred_az)


class Standardizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean
        self.std = std

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = x.mean(axis=0, keepdims=True)
        std = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


class RidgeModel:
    def __init__(self, weights: np.ndarray, standardizer: Standardizer):
        self.weights = weights
        self.standardizer = standardizer

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.standardizer.transform(np.asarray(x, dtype=np.float64))
        z = np.concatenate([np.ones((z.shape[0], 1), dtype=np.float64), z], axis=1)
        return z @ self.weights


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> RidgeModel:
    standardizer = Standardizer.fit(x)
    z = standardizer.transform(x)
    z = np.concatenate([np.ones((z.shape[0], 1), dtype=np.float64), z], axis=1)
    reg = np.eye(z.shape[1], dtype=np.float64) * float(lam)
    reg[0, 0] = 0.0
    weights = np.linalg.solve(z.T @ z + reg, z.T @ y)
    return RidgeModel(weights=weights, standardizer=standardizer)


def build_scorer_training_matrix(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    source_ids: Sequence[str],
    movement_cost: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for source_id in source_ids:
        group = groups[source_id]
        for yaw, row in sorted(group.items()):
            xs.append(group_action_features(group, yaw))
            yaw_penalty = float(movement_cost) * abs(float(yaw)) / 90.0
            ys.append(fnum(row["control_loss"]) + yaw_penalty)
    return np.vstack(xs), np.asarray(ys, dtype=np.float64)


def build_state_gain_matrix(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    source_ids: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for source_id in source_ids:
        xs.append(state_features(groups[source_id]))
        ys.append(fnum(summary[source_id]["heuristic_gain"], 0.0))
    return np.vstack(xs), np.asarray(ys, dtype=np.float64)


def actual_loss(group: Mapping[float, Mapping[str, str]], yaw: float) -> float:
    return fnum(group[float(yaw)]["control_loss"])


def yaw0_loss(group: Mapping[float, Mapping[str, str]]) -> float:
    return actual_loss(group, 0.0)


def choose_by_scorer(
    model: RidgeModel,
    group: Mapping[float, Mapping[str, str]],
    gain_threshold: float,
    margin_threshold: float,
) -> Tuple[float, Dict[str, float]]:
    yaws = sorted(group)
    x = np.vstack([group_action_features(group, yaw) for yaw in yaws])
    pred = model.predict(x)
    pred_by_yaw = {float(yaw): float(score) for yaw, score in zip(yaws, pred)}
    yaw0_pred = pred_by_yaw[0.0]
    ordered = sorted(pred_by_yaw.items(), key=lambda kv: (kv[1], abs(kv[0])))
    best_yaw, best_pred = ordered[0]
    second_pred = ordered[1][1] if len(ordered) > 1 else best_pred
    pred_gain = yaw0_pred - best_pred
    pred_margin = second_pred - best_pred
    selected = best_yaw
    if (
        abs(best_yaw) < 1e-9
        or pred_gain < float(gain_threshold)
        or pred_margin < float(margin_threshold)
    ):
        selected = 0.0
    return float(selected), {
        "predicted_yaw0_loss": float(yaw0_pred),
        "predicted_selected_loss": float(pred_by_yaw[selected]),
        "predicted_best_loss": float(best_pred),
        "predicted_gain": float(pred_gain),
        "predicted_margin": float(pred_margin),
    }


def choose_by_heuristic_gate(
    model: RidgeModel,
    group: Mapping[float, Mapping[str, str]],
    summary_row: Mapping[str, str],
    gain_threshold: float,
) -> Tuple[float, Dict[str, float]]:
    x = state_features(group)[None, :]
    pred_gain = float(model.predict(x)[0])
    heuristic_yaw = float(summary_row["heuristic_yaw_deg"])
    selected = heuristic_yaw if pred_gain >= float(gain_threshold) else 0.0
    return float(selected), {
        "predicted_heuristic_gain": pred_gain,
        "predicted_gain": pred_gain,
        "predicted_margin": 0.0,
    }


def evaluate_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    source_ids: Sequence[str],
    chooser,
    policy_name: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    losses = []
    yaw0_losses = []
    heuristic_losses = []
    oracle_losses = []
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


def fixed_yaw_metrics(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    source_ids: Sequence[str],
    yaw: float,
) -> Dict[str, object]:
    losses = [actual_loss(groups[source_id], yaw) for source_id in source_ids]
    yaw0_losses = [yaw0_loss(groups[source_id]) for source_id in source_ids]
    return {
        "yaw": float(yaw),
        "mean_loss": float(np.mean(losses)),
        "gain_vs_yaw0": float(np.mean(yaw0_losses) - np.mean(losses)),
    }


def tune_scorer_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    lambdas: Sequence[float],
    movement_costs: Sequence[float],
    gain_thresholds: Sequence[float],
    margin_thresholds: Sequence[float],
    false_penalty: float,
    min_intervention_rate: float,
) -> Tuple[RidgeModel, Dict[str, object], Dict[str, object]]:
    best = None
    fallback = None
    for movement_cost in movement_costs:
        x_train, y_train = build_scorer_training_matrix(groups, train_ids, movement_cost=movement_cost)
        for lam in lambdas:
            model = fit_ridge(x_train, y_train, float(lam))
            for gain_th in gain_thresholds:
                for margin_th in margin_thresholds:
                    metrics, _ = evaluate_policy(
                        groups,
                        summary,
                        train_ids,
                        lambda group, _summary_row, m=model, g=gain_th, mm=margin_th: choose_by_scorer(m, group, g, mm),
                        "ridge_scorer",
                    )
                    objective = float(metrics["mean_loss"]) + false_penalty * float(metrics["false_correction_rate"])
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
                    if best is None or candidate[:3] < best[:3]:
                        best = candidate
    chosen = best or fallback
    assert chosen is not None
    return chosen[4], chosen[3], chosen[3]["train_metrics"]


def tune_heuristic_gate_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    lambdas: Sequence[float],
    gain_thresholds: Sequence[float],
    false_penalty: float,
    min_intervention_rate: float,
) -> Tuple[RidgeModel, Dict[str, object], Dict[str, object]]:
    best = None
    fallback = None
    for lam in lambdas:
        x_train, y_train = build_state_gain_matrix(groups, summary, train_ids)
        model = fit_ridge(x_train, y_train, float(lam))
        for gain_th in gain_thresholds:
            metrics, _ = evaluate_policy(
                groups,
                summary,
                train_ids,
                lambda group, summary_row, m=model, g=gain_th: choose_by_heuristic_gate(m, group, summary_row, g),
                "heuristic_gate",
            )
            objective = float(metrics["mean_loss"]) + false_penalty * float(metrics["false_correction_rate"])
            candidate = (
                objective,
                -float(metrics["gain_vs_yaw0"]),
                float(metrics["false_correction_rate"]),
                {
                    "lambda": float(lam),
                    "gain_threshold": float(gain_th),
                    "train_objective": float(objective),
                    "train_metrics": metrics,
                },
                model,
            )
            if fallback is None or candidate[:3] < fallback[:3]:
                fallback = candidate
            if float(metrics["intervention_rate"]) < min_intervention_rate:
                continue
            if best is None or candidate[:3] < best[:3]:
                best = candidate
    chosen = best or fallback
    assert chosen is not None
    return chosen[4], chosen[3], chosen[3]["train_metrics"]


def mean_metric(rows: Sequence[Mapping[str, object]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows])) if rows else math.nan


def aggregate_policy_rows(rows: Sequence[Mapping[str, object]], policy: str) -> Dict[str, object]:
    selected = [row for row in rows if row["policy"] == policy]
    n = max(1, len(selected))
    yaws = [float(row["selected_yaw_deg"]) for row in selected]
    interventions = sum(1 for yaw in yaws if abs(yaw) > 1e-9)
    return {
        "policy": policy,
        "n": len(selected),
        "mean_loss": mean_metric(selected, "selected_loss"),
        "mean_yaw0_loss": mean_metric(selected, "yaw0_loss"),
        "mean_heuristic_loss": mean_metric(selected, "heuristic_loss"),
        "mean_oracle_loss": mean_metric(selected, "oracle_loss"),
        "gain_vs_yaw0": mean_metric(selected, "gain_vs_yaw0"),
        "gain_vs_heuristic": mean_metric(selected, "gain_vs_heuristic"),
        "oracle_gap": mean_metric(selected, "oracle_gap"),
        "intervention_rate": float(interventions / n),
        "false_correction_rate": float(sum(int(row["false_correction"]) for row in selected) / n),
        "helpful_intervention_rate": float(sum(int(row["helpful_intervention"]) for row in selected) / n),
        "selected_yaw_counts": {str(int(k)): int(v) for k, v in Counter(yaws).items()},
    }


def markdown_report(summary: Mapping[str, object], path: Path) -> None:
    agg = summary["aggregate"]
    winner = summary["winner_policy"]
    lines = [
        "# Task910 conservative yaw selector",
        "",
        "## Setup",
        "",
        f"- input sweep: `{summary['config']['yaw_sweep_rows']}`",
        f"- control summary: `{summary['config']['control_file_summary']}`",
        "- split: leave-one-take-out over takes 1/2/3",
        "- state features: yaw0 prediction summary plus class identity",
        "- action labels: full-information Task909 control loss per yaw",
        "",
        "## Baselines",
        "",
        f"- yaw0 mean loss: `{agg['yaw0_mean_loss']:.3f}`",
        f"- heuristic mean loss: `{agg['heuristic_mean_loss']:.3f}`",
        f"- oracle mean loss: `{agg['oracle_mean_loss']:.3f}`",
        f"- best train-selected fixed yaw mean loss: `{agg['train_best_fixed_mean_loss']:.3f}`",
        "",
        "## Learned Policies",
        "",
    ]
    for policy_name, metrics in agg["policies"].items():
        lines.extend(
            [
                f"### {policy_name}",
                "",
                f"- mean loss: `{metrics['mean_loss']:.3f}`",
                f"- gain vs yaw0: `{metrics['gain_vs_yaw0']:.3f}`",
                f"- gain vs heuristic: `{metrics['gain_vs_heuristic']:.3f}`",
                f"- oracle gap: `{metrics['oracle_gap']:.3f}`",
                f"- intervention rate: `{metrics['intervention_rate']:.3f}`",
                f"- false correction rate: `{metrics['false_correction_rate']:.3f}`",
                f"- selected yaw counts: `{metrics['selected_yaw_counts']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Winner",
            "",
            f"- selected policy: `{winner}`",
            f"- reason: lowest held-out mean loss among learned conservative policies",
            "",
            "## Interpretation",
            "",
        ]
    )
    winner_metrics = agg["policies"][winner]
    if winner_metrics["gain_vs_heuristic"] > 0:
        lines.append("- The learned selector beats the simple heuristic on the held-out take aggregate.")
    else:
        lines.append("- The learned selector does not yet beat the simple heuristic; it is still useful as a diagnostic but not a practical replacement.")
    if winner_metrics["mean_loss"] < agg["train_best_fixed_mean_loss"]:
        lines.append("- It also beats the train-selected fixed-yaw shortcut, which is the key adaptive-control check.")
    else:
        lines.append("- It does not beat the train-selected fixed-yaw shortcut yet, so shortcut risk remains.")
    lines.append("- Next step: inspect false-correction files and improve the state representation before moving to overlap/moving scenes.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    yaw_rows = read_csv(args.yaw_sweep_rows)
    summary_rows = read_csv(args.control_file_summary)
    groups = build_groups(yaw_rows)
    summary = build_summary(summary_rows)
    holdout_takes = parse_int_list(args.holdout_takes)
    lambdas = parse_float_list(args.ridge_lambdas)
    movement_costs = parse_float_list(args.movement_costs)
    gain_thresholds = parse_float_list(args.gain_thresholds)
    margin_thresholds = parse_float_list(args.margin_thresholds)
    source_ids = sorted(set(groups) & set(summary))
    yaws = sorted(next(iter(groups.values())).keys())

    args.output_root.mkdir(parents=True, exist_ok=True)

    fold_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    fixed_rows: List[Dict[str, object]] = []

    for holdout_take in holdout_takes:
        train_ids = [
            source_id
            for source_id in source_ids
            if int(float(summary[source_id]["take"])) != int(holdout_take)
        ]
        val_ids = [
            source_id
            for source_id in source_ids
            if int(float(summary[source_id]["take"])) == int(holdout_take)
        ]
        if not train_ids or not val_ids:
            raise RuntimeError(f"Empty split for holdout_take={holdout_take}")

        # Train-selected fixed-yaw baseline.  This avoids peeking at the held-out
        # take when judging the fixed-yaw shortcut.
        train_fixed = [fixed_yaw_metrics(groups, train_ids, yaw) for yaw in yaws]
        best_fixed = min(train_fixed, key=lambda row: (float(row["mean_loss"]), abs(float(row["yaw"]))))
        best_fixed_yaw = float(best_fixed["yaw"])
        val_best_fixed = fixed_yaw_metrics(groups, val_ids, best_fixed_yaw)
        fixed_rows.append(
            {
                "holdout_take": int(holdout_take),
                "train_best_fixed_yaw": best_fixed_yaw,
                "train_best_fixed_loss": best_fixed["mean_loss"],
                "val_best_fixed_loss": val_best_fixed["mean_loss"],
                "val_best_fixed_gain_vs_yaw0": val_best_fixed["gain_vs_yaw0"],
            }
        )

        scorer_model, scorer_config, _ = tune_scorer_policy(
            groups,
            summary,
            train_ids,
            lambdas,
            movement_costs,
            gain_thresholds,
            margin_thresholds,
            float(args.false_correction_penalty),
            float(args.min_train_intervention_rate),
        )
        scorer_metrics, scorer_pred_rows = evaluate_policy(
            groups,
            summary,
            val_ids,
            lambda group, _summary_row, m=scorer_model, c=scorer_config: choose_by_scorer(
                m, group, c["gain_threshold"], c["margin_threshold"]
            ),
            "ridge_scorer",
        )

        gate_model, gate_config, _ = tune_heuristic_gate_policy(
            groups,
            summary,
            train_ids,
            lambdas,
            gain_thresholds,
            float(args.false_correction_penalty),
            float(args.min_train_intervention_rate),
        )
        gate_metrics, gate_pred_rows = evaluate_policy(
            groups,
            summary,
            val_ids,
            lambda group, summary_row, m=gate_model, c=gate_config: choose_by_heuristic_gate(
                m, group, summary_row, c["gain_threshold"]
            ),
            "heuristic_gate",
        )

        for row in scorer_pred_rows + gate_pred_rows:
            row["holdout_take"] = int(holdout_take)
            prediction_rows.append(row)

        for policy_name, config, metrics in [
            ("ridge_scorer", scorer_config, scorer_metrics),
            ("heuristic_gate", gate_config, gate_metrics),
        ]:
            fold_rows.append(
                {
                    "holdout_take": int(holdout_take),
                    "policy": policy_name,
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
                    "val_helpful_intervention_rate": metrics["helpful_intervention_rate"],
                    "val_selected_yaw_counts": json.dumps(metrics["selected_yaw_counts"], sort_keys=True),
                    "train_best_fixed_yaw": best_fixed_yaw,
                    "val_best_fixed_loss": val_best_fixed["mean_loss"],
                }
            )

    policies = {
        "ridge_scorer": aggregate_policy_rows(prediction_rows, "ridge_scorer"),
        "heuristic_gate": aggregate_policy_rows(prediction_rows, "heuristic_gate"),
    }
    winner_policy = min(policies, key=lambda name: (float(policies[name]["mean_loss"]), float(policies[name]["false_correction_rate"])))
    yaw0_mean_loss = mean_metric([row for row in prediction_rows if row["policy"] == winner_policy], "yaw0_loss")
    heuristic_mean_loss = mean_metric([row for row in prediction_rows if row["policy"] == winner_policy], "heuristic_loss")
    oracle_mean_loss = mean_metric([row for row in prediction_rows if row["policy"] == winner_policy], "oracle_loss")
    train_best_fixed_mean_loss = float(np.mean([float(row["val_best_fixed_loss"]) for row in fixed_rows]))

    summary_obj = {
        "config": {
            "yaw_sweep_rows": args.yaw_sweep_rows,
            "control_file_summary": args.control_file_summary,
            "output_root": args.output_root,
            "holdout_takes": holdout_takes,
            "ridge_lambdas": lambdas,
            "movement_costs": movement_costs,
            "gain_thresholds": gain_thresholds,
            "margin_thresholds": margin_thresholds,
            "false_correction_penalty": args.false_correction_penalty,
            "min_train_intervention_rate": args.min_train_intervention_rate,
            "candidate_yaws": yaws,
            "state_uses_ground_truth_angle": False,
        },
        "aggregate": {
            "n_files": len(source_ids),
            "yaw0_mean_loss": yaw0_mean_loss,
            "heuristic_mean_loss": heuristic_mean_loss,
            "oracle_mean_loss": oracle_mean_loss,
            "train_best_fixed_mean_loss": train_best_fixed_mean_loss,
            "policies": policies,
        },
        "winner_policy": winner_policy,
        "outputs": {
            "summary_json": args.output_root / "task910_summary.json",
            "fold_summary_csv": args.output_root / "task910_fold_summary.csv",
            "file_predictions_csv": args.output_root / "task910_file_predictions.csv",
            "fixed_yaw_csv": args.output_root / "task910_train_selected_fixed_yaw.csv",
            "report": args.output_root / args.report_name,
        },
    }

    write_csv(args.output_root / "task910_fold_summary.csv", fold_rows)
    write_csv(args.output_root / "task910_file_predictions.csv", prediction_rows)
    write_csv(args.output_root / "task910_train_selected_fixed_yaw.csv", fixed_rows)
    with (args.output_root / "task910_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary_obj), f, indent=2, ensure_ascii=False)
    markdown_report(summary_obj, args.output_root / args.report_name)
    print(json.dumps(json_safe(summary_obj["aggregate"]), indent=2, ensure_ascii=False))
    print(f"winner_policy={winner_policy}")
    print(f"summary: {args.output_root / 'task910_summary.json'}")
    print(f"report:  {args.output_root / args.report_name}")


if __name__ == "__main__":
    main()
