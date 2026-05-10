#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from physical_offline.report import generate_stagea_report


def main():
    parser = argparse.ArgumentParser(description="Aggregate Stage A policy summaries into paired physical/offline reports")
    parser.add_argument("--summary-json", action="append", required=True, help="Repeat for each policy summary.json")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--baseline-name", default="fixed_yaw0")
    args = parser.parse_args()

    report = generate_stagea_report(
        summary_paths=[str(Path(path).resolve()) for path in args.summary_json],
        output_root=args.output_root,
        baseline_name=args.baseline_name,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

