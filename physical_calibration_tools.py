#!/usr/bin/env python3
import argparse
import json

from physical_offline.dataset import validate_dataset_layout


def main():
    parser = argparse.ArgumentParser(description="Calibration helpers for physical FOA experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-layout")
    validate.add_argument("--experiment-root", required=True)
    validate.add_argument("--clip-manifest", default="")
    validate.add_argument("--event-manifest", default="")

    compare = sub.add_parser("compare-yaw-equivalence")
    compare.add_argument("--teacher-task-id", default="612")
    compare.add_argument("--dataset-root", required=True)
    compare.add_argument("--feat-label-dir", required=True)
    compare.add_argument("--reference-file-id", required=True)
    compare.add_argument("--comparison-file-id", required=True)
    compare.add_argument("--model-dir", default="")
    compare.add_argument("--device", default="auto")

    args = parser.parse_args()
    if args.command == "validate-layout":
        result = validate_dataset_layout(
            experiment_root=args.experiment_root,
            clip_manifest_path=args.clip_manifest,
            event_manifest_path=args.event_manifest,
        )
    else:
        try:
            from physical_offline.calibration import compare_clip_pair
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"missing dependency {exc.name!r}; activate the project environment before running calibration comparison"
            ) from exc
        result = compare_clip_pair(
            teacher_task_id=args.teacher_task_id,
            dataset_root=args.dataset_root,
            feat_label_dir=args.feat_label_dir,
            reference_file_id=args.reference_file_id,
            comparison_file_id=args.comparison_file_id,
            model_dir=args.model_dir,
            device=args.device,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
