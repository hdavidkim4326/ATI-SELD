#!/usr/bin/env python3
"""Summarize Task916 external validation with paired bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from train_task910_conservative_yaw_selector import fnum, json_safe


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "physical_seld_results_runs_916/external_synthetic_guard/task915_file_predictions.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_916/external_validation_report",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=916)
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(vals: Iterable[float]) -> float:
    arr = np.asarray(list(vals), dtype=np.float64)
    return float(np.mean(arr)) if arr.size else float("nan")


def ci(vals: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(vals)),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
    }


def bootstrap_mean(values: Sequence[float], rng: np.random.Generator, n_samples: int) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    draws = rng.integers(0, arr.size, size=(int(n_samples), arr.size))
    return ci(np.mean(arr[draws], axis=1))


def summarize_policy(
    rows: Sequence[Mapping[str, str]],
    policy: str,
    rng: np.random.Generator,
    n_samples: int,
) -> Dict[str, object]:
    selected = [row for row in rows if row.get("policy") == policy]
    if not selected:
        return {}
    loss = [fnum(row.get("guarded_selected_loss"), 0.0) for row in selected]
    yaw0 = [fnum(row.get("yaw0_loss"), 0.0) for row in selected]
    heuristic = [fnum(row.get("heuristic_loss"), 0.0) for row in selected]
    false = [fnum(row.get("guarded_false_correction"), 0.0) for row in selected]
    helpful = [fnum(row.get("guarded_helpful_intervention"), 0.0) for row in selected]
    gain_yaw0 = [y - l for y, l in zip(yaw0, loss)]
    gain_heuristic = [h - l for h, l in zip(heuristic, loss)]
    out: Dict[str, object] = {
        "policy": policy,
        "n": len(selected),
        "mean_loss": mean(loss),
        "gain_vs_yaw0": mean(gain_yaw0),
        "gain_vs_heuristic": mean(gain_heuristic),
        "false_correction_rate": mean(false),
        "helpful_intervention_rate": mean(helpful),
        "gain_vs_yaw0_ci": bootstrap_mean(gain_yaw0, rng, n_samples),
        "gain_vs_heuristic_ci": bootstrap_mean(gain_heuristic, rng, n_samples),
        "loss_ci": bootstrap_mean(loss, rng, n_samples),
    }
    scenario_rows = []
    for scenario in sorted({str(row.get("scenario_type", "")) for row in selected}):
        subset = [row for row in selected if str(row.get("scenario_type", "")) == scenario]
        s_loss = [fnum(row.get("guarded_selected_loss"), 0.0) for row in subset]
        s_yaw0 = [fnum(row.get("yaw0_loss"), 0.0) for row in subset]
        s_heur = [fnum(row.get("heuristic_loss"), 0.0) for row in subset]
        scenario_rows.append(
            {
                "scenario_type": scenario,
                "n": len(subset),
                "mean_loss": mean(s_loss),
                "gain_vs_yaw0": mean(y - l for y, l in zip(s_yaw0, s_loss)),
                "gain_vs_heuristic": mean(h - l for h, l in zip(s_heur, s_loss)),
                "false_correction_rate": mean(fnum(row.get("guarded_false_correction"), 0.0) for row in subset),
                "gain_vs_yaw0_ci": bootstrap_mean([y - l for y, l in zip(s_yaw0, s_loss)], rng, n_samples),
            }
        )
    out["scenario_metrics"] = scenario_rows
    return out


def paired_policy_delta(
    rows: Sequence[Mapping[str, str]],
    policy_a: str,
    policy_b: str,
    rng: np.random.Generator,
    n_samples: int,
) -> Dict[str, object]:
    by_policy: Dict[str, Dict[str, Mapping[str, str]]] = {}
    for row in rows:
        by_policy.setdefault(str(row.get("policy")), {})[str(row.get("source_id"))] = row
    common = sorted(set(by_policy.get(policy_a, {})) & set(by_policy.get(policy_b, {})))
    deltas = [
        fnum(by_policy[policy_b][sid].get("guarded_selected_loss"), 0.0)
        - fnum(by_policy[policy_a][sid].get("guarded_selected_loss"), 0.0)
        for sid in common
    ]
    # Positive means policy_a has lower loss than policy_b.
    return {
        "policy_a": policy_a,
        "policy_b": policy_b,
        "n": len(common),
        "mean_loss_reduction_a_vs_b": mean(deltas),
        "ci": bootstrap_mean(deltas, rng, n_samples),
    }


def write_markdown(summary: Mapping[str, object], path: Path) -> None:
    lines = [
        "# Task916 External Validation",
        "",
        "## Policy Summary",
        "",
    ]
    for policy, metrics in summary["policies"].items():
        ci_yaw0 = metrics["gain_vs_yaw0_ci"]
        lines.extend(
            [
                f"- `{policy}`: loss `{metrics['mean_loss']:.3f}`, "
                f"gain_vs_yaw0 `{metrics['gain_vs_yaw0']:.3f}` "
                f"[{ci_yaw0['ci_low']:.3f}, {ci_yaw0['ci_high']:.3f}], "
                f"gain_vs_heuristic `{metrics['gain_vs_heuristic']:.3f}`, "
                f"false `{metrics['false_correction_rate']:.3f}`",
            ]
        )
    lines.extend(["", "## Paired Comparisons", ""])
    for row in summary["paired_comparisons"]:
        ci_row = row["ci"]
        lines.append(
            f"- `{row['policy_a']}` vs `{row['policy_b']}`: mean loss reduction "
            f"`{row['mean_loss_reduction_a_vs_b']:.3f}` "
            f"[{ci_row['ci_low']:.3f}, {ci_row['ci_high']:.3f}]"
        )
    lines.extend(["", "## Interpretation", ""])
    lines.append("- Positive gain_vs_yaw0 means the policy beats fixed yaw0 on paired files.")
    lines.append("- Positive paired loss reduction means policy_a has lower loss than policy_b.")
    lines.append("- This split uses different synthetic recipes from Task914, but still reuses the same real source pool.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_csv(args.predictions)
    rng = np.random.default_rng(int(args.seed))
    policies = sorted({row["policy"] for row in rows})
    policy_summary = {
        policy: summarize_policy(rows, policy, rng, int(args.bootstrap_samples))
        for policy in policies
    }
    comparisons = []
    if "manual_prediction_guard" in policies:
        for baseline in ["task913_k4_base", "take_tuned_prediction_guard"]:
            if baseline in policies:
                comparisons.append(
                    paired_policy_delta(rows, "manual_prediction_guard", baseline, rng, int(args.bootstrap_samples))
                )
    summary = {
        "config": json_safe(vars(args)),
        "policies": policy_summary,
        "paired_comparisons": comparisons,
        "notes": [
            "Bootstrap CI is file-level paired resampling over this synthetic split.",
            "This split uses different recipes from Task914 but not independent new recordings.",
        ],
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "task916_external_validation_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(summary, args.output_root / "TASK916_EXTERNAL_VALIDATION_REPORT.md")
    print(json.dumps(json_safe(summary["policies"]), indent=2, ensure_ascii=False))
    print(f"report: {args.output_root / 'TASK916_EXTERNAL_VALIDATION_REPORT.md'}")


if __name__ == "__main__":
    main()
