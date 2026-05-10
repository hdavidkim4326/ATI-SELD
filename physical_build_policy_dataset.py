#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Build a task640-ready policy dataset from physical FOA recordings")
    parser.add_argument("--teacher-task-id", default="612")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--feat-label-dir", required=True)
    parser.add_argument("--oracle-rollout-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--subset-manifest", default="")
    parser.add_argument("--l3-prior-dir", default="")
    parser.add_argument("--evaluator-job-id", default="")
    parser.add_argument("--task640-action-yaws", default="-90,-60,-30,0,30,60,90")
    parser.add_argument("--task640-patch-segments", type=int, default=3)
    parser.add_argument("--task640-hold-near-best-margin", type=float, default=0.02)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        from physical_offline.policy_dataset import build_task640_policy_dataset
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"missing dependency {exc.name!r}; activate the project environment before building policy datasets"
        ) from exc

    action_yaws = [float(token.strip()) for token in str(args.task640_action_yaws).split(",") if token.strip()]
    output_path = build_task640_policy_dataset(
        teacher_task_id=args.teacher_task_id,
        dataset_root=args.dataset_root,
        feat_label_dir=args.feat_label_dir,
        oracle_rollout_dir=args.oracle_rollout_dir,
        output_path=args.output_path,
        subset_manifest_path=args.subset_manifest,
        l3_prior_dir=args.l3_prior_dir,
        evaluator_job_id=args.evaluator_job_id,
        action_yaw_degs=action_yaws,
        patch_segments=args.task640_patch_segments,
        hold_near_best_margin=args.task640_hold_near_best_margin,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps({"output_path": str(Path(output_path).resolve())}, indent=2))


if __name__ == "__main__":
    main()
