#!/usr/bin/env python3
"""Summarize 4:30 SED-gate holdout runs."""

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
        "--task907-root",
        type=Path,
        default=root / "physical_seld_results_runs_907/430_sed_gate",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "physical_seld_results_runs_907/430_sed_gate/reports",
    )
    parser.add_argument("--pattern", default="task907_430_sed_holdout_take*")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_dir in sorted(args.task907_root.glob(args.pattern)):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        m = json.load(metrics_path.open(encoding="utf-8"))
        per = m["per_class"]
        rows.append(
            {
                "job_id": run_dir.name,
                "holdout_take": m["config"]["val_takes"],
                "train_takes": m["config"]["train_takes"],
                "best_epoch": m["best_epoch"],
                "macro_active_f1": m["macro_active_f1"],
                "accuracy": m["accuracy"],
                "background_f1": per["background"]["f1"],
                "male_f1": per["male_speech"]["f1"],
                "male_precision": per["male_speech"]["precision"],
                "male_recall": per["male_speech"]["recall"],
                "bell_f1": per["bell"]["f1"],
                "bell_precision": per["bell"]["precision"],
                "bell_recall": per["bell"]["recall"],
                "knock_f1": per["knock"]["f1"],
                "knock_precision": per["knock"]["precision"],
                "knock_recall": per["knock"]["recall"],
                "model": m["outputs"]["model"],
            }
        )

    aggregate = {}
    if rows:
        for key in [
            "macro_active_f1",
            "male_f1",
            "bell_f1",
            "knock_f1",
            "background_f1",
            "accuracy",
        ]:
            aggregate[f"mean_{key}"] = statistics.mean(float(row[key]) for row in rows)

    summary = {"task907_sed_gate": rows, "aggregate": aggregate}
    json_path = args.output_root / "task907_430_sed_gate_summary.json"
    csv_path = args.output_root / "task907_430_sed_gate_summary.csv"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"summary_json": str(json_path), "summary_csv": str(csv_path), **aggregate}, indent=2))


if __name__ == "__main__":
    main()
