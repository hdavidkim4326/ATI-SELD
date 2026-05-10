import csv
import json
from pathlib import Path

import numpy as np


def load_policy_summary(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else ["policy_name"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(int(seed))
    stats = np.zeros((int(n_boot),), dtype=np.float64)
    for idx in range(int(n_boot)):
        sample = rng.choice(values, size=values.size, replace=True)
        stats[idx] = np.mean(sample)
    return {
        "mean": float(np.mean(values)),
        "ci_low": float(np.quantile(stats, alpha / 2.0)),
        "ci_high": float(np.quantile(stats, 1.0 - alpha / 2.0)),
    }


def optional_wilcoxon(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or np.allclose(values, 0.0):
        return {"statistic": None, "pvalue": None}
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return {"statistic": None, "pvalue": None}
    result = wilcoxon(values)
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def control_metrics_from_rollout_dir(rollout_dir):
    rollout_dir = Path(rollout_dir)
    per_file = []
    all_interventions = []
    all_switches = []
    all_moves = []
    for csv_path in sorted(rollout_dir.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        yaw_deg = np.asarray([float(row.get("yaw_deg", 0.0)) for row in rows], dtype=np.float32)
        intervention = np.abs(yaw_deg) > 1e-6
        delta = np.diff(yaw_deg) if yaw_deg.size > 1 else np.zeros((0,), dtype=np.float32)
        switches = np.abs(delta) > 1e-6
        moves = np.abs(delta)
        per_file.append(
            {
                "file_id": csv_path.stem,
                "intervention_rate": float(np.mean(intervention)) if intervention.size else 0.0,
                "switch_rate": float(np.mean(switches)) if switches.size else 0.0,
                "average_yaw_movement_deg": float(np.mean(moves)) if moves.size else 0.0,
            }
        )
        all_interventions.extend(intervention.astype(np.float32).tolist())
        all_switches.extend(switches.astype(np.float32).tolist())
        all_moves.extend(moves.astype(np.float32).tolist())
    return {
        "intervention_rate": float(np.mean(all_interventions)) if all_interventions else 0.0,
        "switch_rate": float(np.mean(all_switches)) if all_switches else 0.0,
        "average_yaw_movement_deg": float(np.mean(all_moves)) if all_moves else 0.0,
        "per_file": per_file,
    }


def generate_stagea_report(summary_paths, output_root, baseline_name="fixed_yaw0"):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = [load_policy_summary(path) for path in summary_paths]
    summaries = [item for item in summaries if item]
    by_name = {item["policy_name"]: item for item in summaries}
    if baseline_name not in by_name:
        raise KeyError(f"baseline {baseline_name!r} not found in policy summaries")

    baseline = by_name[baseline_name]
    baseline_files = {
        row["file_id"]: row for row in baseline["induced_seld"].get("per_file_metrics", [])
    }

    policy_rows = []
    delta_rows = []
    paired_rows = []
    for summary in summaries:
        induced = summary["induced_seld"]
        policy_rows.append(
            {
                "policy_name": summary["policy_name"],
                "policy_type": summary.get("policy_type"),
                "SELD": float(induced["SELD"]),
                "F_score": float(induced["F_score"]),
                "ER": float(induced["ER"]),
                "AngularError": float(induced["AngularError"]),
                "DistanceError": float(induced["DistanceError"]),
                "LR": float(induced["LR"]),
                "intervention_rate": float(summary.get("control_metrics", {}).get("intervention_rate", 0.0)),
                "switch_rate": float(summary.get("control_metrics", {}).get("switch_rate", 0.0)),
                "average_yaw_movement_deg": float(summary.get("control_metrics", {}).get("average_yaw_movement_deg", 0.0)),
                "override_rate": summary.get("override_rate"),
                "selector_false_override_rate": summary.get("selector_false_override_rate"),
                "planner_good_coverage": summary.get("planner_good_coverage"),
            }
        )

        deltas = []
        for row in induced.get("per_file_metrics", []):
            file_id = row["file_id"]
            base_row = baseline_files.get(file_id)
            if base_row is None:
                continue
            delta = float(row["SELD"]) - float(base_row["SELD"])
            delta_rows.append(
                {
                    "policy_name": summary["policy_name"],
                    "baseline_name": baseline_name,
                    "file_id": file_id,
                    "baseline_seld": float(base_row["SELD"]),
                    "policy_seld": float(row["SELD"]),
                    "delta_vs_baseline": delta,
                }
            )
            deltas.append(delta)
        ci = bootstrap_ci(deltas, seed=17)
        wilcoxon = optional_wilcoxon(deltas)
        paired_rows.append(
            {
                "policy_name": summary["policy_name"],
                "baseline_name": baseline_name,
                "num_files": len(deltas),
                "mean_delta_vs_baseline": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "median_delta_vs_baseline": float(np.median(deltas)) if deltas else 0.0,
                "wilcoxon_statistic": wilcoxon["statistic"],
                "wilcoxon_pvalue": wilcoxon["pvalue"],
            }
        )

    write_csv(output_root / "policy_summary.csv", policy_rows)
    write_csv(output_root / "file_level_delta.csv", delta_rows)
    write_csv(output_root / "paired_ci_summary.csv", paired_rows)
    report_payload = {
        "baseline_name": baseline_name,
        "policy_summary_rows": policy_rows,
        "paired_ci_rows": paired_rows,
        "num_policies": len(policy_rows),
    }
    write_json(output_root / "summary.json", report_payload)
    return report_payload

