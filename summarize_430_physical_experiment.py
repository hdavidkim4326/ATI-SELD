#!/usr/bin/env python3
"""Summarize task906 leave-one-take-out runs for the 4:30 dataset."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task906-root",
        type=Path,
        default=root / "physical_seld_results_runs_906/430_physical_multiclass_doa_calibrated",
    )
    parser.add_argument(
        "--dataset-report",
        type=Path,
        default=root / "today_offline_20260429/metadata/430_physical_experiment/dataset_report.json",
    )
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=root / "today_offline_20260429/outputs/430_static_single_task903_eval/run_summary.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "physical_seld_results_runs_906/430_physical_multiclass_doa_calibrated/reports",
    )
    parser.add_argument("--pattern", default="task906_430_holdout_take*")
    return parser.parse_args()


def summarize_baseline(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "summary_json": str(path)}
    data = json.load(path.open(encoding="utf-8"))
    errs = []
    counts = {}
    for item in data.get("files", []):
        err = item.get("mean_azimuth_error_vs_expected_deg")
        if err is not None:
            errs.append(float(err))
        for cls, n in (item.get("predicted_class_counts") or {}).items():
            counts[cls] = counts.get(cls, 0) + int(n)
    out = {
        "available": True,
        "n_files": len(data.get("files", [])),
        "predicted_class_counts": counts,
        "summary_json": str(path),
    }
    if errs:
        out.update(
            {
                "mean_file_error": statistics.mean(errs),
                "median_file_error": statistics.median(errs),
                "within10_file_rate": sum(err <= 10.0 for err in errs) / len(errs),
            }
        )
    return out


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in sorted(args.task906_root.glob(args.pattern)):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.load(metrics_path.open(encoding="utf-8"))
        rows.append(
            {
                "job_id": run_dir.name,
                "holdout_take": ",".join(map(str, metrics["val"]["takes"])),
                "train_takes": ",".join(map(str, metrics["train"]["takes"])),
                "oracle_mae": metrics["oracle_active_eval"]["mean"],
                "oracle_median": metrics["oracle_active_eval"]["median"],
                "oracle_p90": metrics["oracle_active_eval"]["p90"],
                "within5": metrics["oracle_active_eval"]["within_5deg_rate"],
                "within10": metrics["oracle_active_eval"]["within_10deg_rate"],
                "within20": metrics["oracle_active_eval"]["within_20deg_rate"],
                "sed_exact_tp_mae": metrics["sed_exact_tp_doa_eval"]["mean"],
                "sed_exact_tp_within10": metrics["sed_exact_tp_doa_eval"]["within_10deg_rate"],
                "sed_macro_active_f1": metrics["sed_gate_eval"]["macro_active_f1"],
                "active_frames": metrics["val"]["active_frames"],
                "rotation_degrees": ",".join(map(str, metrics["val"]["rotation_degrees"])),
                "model": metrics["outputs"]["doa_model"],
            }
        )

    aggregate = {}
    if rows:
        aggregate = {
            "mean_oracle_mae": statistics.mean(float(row["oracle_mae"]) for row in rows),
            "mean_oracle_median": statistics.mean(float(row["oracle_median"]) for row in rows),
            "mean_within10": statistics.mean(float(row["within10"]) for row in rows),
            "mean_sed_exact_tp_mae": statistics.mean(float(row["sed_exact_tp_mae"]) for row in rows),
            "mean_sed_macro_active_f1": statistics.mean(float(row["sed_macro_active_f1"]) for row in rows),
        }

    dataset_report = {}
    if args.dataset_report.exists():
        dataset_report = json.load(args.dataset_report.open(encoding="utf-8"))

    summary = {
        "task906_leave_one_take_out": rows,
        "aggregate": aggregate,
        "dataset_report": dataset_report,
        "baseline_task903_static_single": summarize_baseline(args.baseline_summary),
    }
    json_path = args.output_root / "task906_430_leave_one_take_out_summary.json"
    csv_path = args.output_root / "task906_430_leave_one_take_out_summary.csv"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"summary_json": str(json_path), "summary_csv": str(csv_path), **aggregate}, indent=2))


if __name__ == "__main__":
    main()
