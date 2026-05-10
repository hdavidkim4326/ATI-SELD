#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def parse_float_list(text):
    values = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def save_policy_summary(root, summary):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "summary.json"
    write_json(summary_path, summary)
    return str(summary_path)


def main():
    from physical_offline.constants import (
        DEFAULT_DIAGNOSTIC_YAWS_DEG,
        DEFAULT_FIXED_YAWS_DEG,
        DEFAULT_TASK702_VARIANT,
        REPO_ROOT,
    )

    parser = argparse.ArgumentParser(description="Run Stage A real-FOA offline digital-yaw replay evaluation")
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--clip-manifest", required=True)
    parser.add_argument("--event-manifest", required=True)
    parser.add_argument("--teacher-task-id", default="612")
    parser.add_argument("--evaluator-job-id", default="oracle612")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--copy-audio", action="store_true")
    parser.add_argument("--fixed-yaws", default=",".join(str(int(v)) for v in DEFAULT_FIXED_YAWS_DEG))
    parser.add_argument("--diagnostic-yaws", default=",".join(str(int(v)) for v in DEFAULT_DIAGNOSTIC_YAWS_DEG))
    parser.add_argument("--heuristic-yaws", default="-90,-60,-30,0,30,60,90")
    parser.add_argument("--heuristic-hold-deadband-deg", type=float, default=15.0)
    parser.add_argument("--task640-checkpoint", default="")
    parser.add_argument("--task702-checkpoint", default="")
    parser.add_argument("--task702-variant", default=DEFAULT_TASK702_VARIANT)
    parser.add_argument("--task640-action-yaws", default="-90,-60,-30,0,30,60,90")
    parser.add_argument("--switch-cost", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--horizons", default="1,3")
    parser.add_argument("--tau-pos", type=float, default=0.01)
    parser.add_argument("--tau-neg", type=float, default=0.01)
    parser.add_argument("--overwrite-policy-dataset", action="store_true")
    args = parser.parse_args()

    try:
        from physical_offline.dataset import materialize_dataset_from_manifests
        from physical_offline.l3_eval import FrozenL3Evaluator
        from physical_offline.policy_dataset import build_task640_policy_dataset
        from physical_offline.policy_eval import (
            build_task700_and_task702_targets,
            resolve_task640_checkpoint,
            resolve_task702_checkpoint,
            run_task640_checkpoint,
            run_task702_checkpoint,
        )
        from physical_offline.report import control_metrics_from_rollout_dir, generate_stagea_report, write_json
        from physical_offline.yaw import (
            generate_fixed_rollout_dir,
            generate_heuristic_rollout_dir,
            generate_oracle_rollout_dir,
        )
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"missing dependency {exc.name!r}; activate the project environment before running Stage A evaluation"
        ) from exc

    layout = materialize_dataset_from_manifests(
        experiment_root=args.experiment_root,
        clip_manifest_path=args.clip_manifest,
        event_manifest_path=args.event_manifest,
        copy_audio=bool(args.copy_audio),
    )
    experiment_root = Path(layout["experiment_root"])
    dataset_root = layout["dataset_root"]
    feat_label_root = layout["feat_label_root"]
    subset_manifest_path = layout["subset_manifest_path"]
    eval_root = experiment_root / "eval" / "stageA"
    policy_root = eval_root / "policies"
    rollout_root = eval_root / "rollouts"
    target_root = eval_root / "targets"
    report_root = eval_root / "report"

    evaluator = FrozenL3Evaluator(
        teacher_task_id=args.teacher_task_id,
        dataset_root=dataset_root,
        feat_label_dir=feat_label_root,
        evaluator_job_id=args.evaluator_job_id,
        results_root=str(eval_root / "results_audio"),
        model_dir=str(REPO_ROOT / "models_audio"),
        device=args.device,
    )

    summary_paths = []

    oracle_rollout_dir = rollout_root / "oracle_hindsight"
    generate_oracle_rollout_dir(
        teacher_task_id=args.teacher_task_id,
        dataset_root=dataset_root,
        feat_label_dir=feat_label_root,
        output_dir=oracle_rollout_dir,
        subset_manifest_path=subset_manifest_path,
    )

    fixed_yaws = [0.0] + parse_float_list(args.fixed_yaws)
    fixed_yaws = list(dict.fromkeys(fixed_yaws + parse_float_list(args.diagnostic_yaws)))
    fixed_yaw0_summary = None
    for yaw_deg in fixed_yaws:
        policy_name = f"fixed_yaw_{str(yaw_deg).replace('-', 'm').replace('.', 'p')}"
        if abs(yaw_deg) < 1e-6:
            policy_name = "fixed_yaw0"
        rollout_dir = rollout_root / policy_name
        generate_fixed_rollout_dir(
            teacher_task_id=args.teacher_task_id,
            dataset_root=dataset_root,
            feat_label_dir=feat_label_root,
            output_dir=rollout_dir,
            yaw_deg=yaw_deg,
            subset_manifest_path=subset_manifest_path,
        )
        induced = evaluator.evaluate_rollout_dir(
            rollout_dir=str(rollout_dir),
            output_dir=policy_root / policy_name / "induced",
            subset_file_ids=layout["subset_payload"]["all_file_ids"],
            subset_tag="physical",
            oracle_suffix_tag=policy_name,
            force_rebuild=True,
        )
        summary = {
            "policy_name": policy_name,
            "policy_type": "fixed_yaw",
            "rollout_dir": str(rollout_dir),
            "induced_seld": induced,
            "control_metrics": control_metrics_from_rollout_dir(rollout_dir),
        }
        summary_paths.append(save_policy_summary(policy_root / policy_name, summary))
        if policy_name == "fixed_yaw0":
            fixed_yaw0_summary = summary

    heuristic_rollout_dir = rollout_root / "heuristic_centering"
    generate_heuristic_rollout_dir(
        teacher_task_id=args.teacher_task_id,
        dataset_root=dataset_root,
        feat_label_dir=feat_label_root,
        output_dir=heuristic_rollout_dir,
        subset_manifest_path=subset_manifest_path,
        candidate_yaws_deg=parse_float_list(args.heuristic_yaws),
        hold_deadband_deg=float(args.heuristic_hold_deadband_deg),
    )
    heuristic_summary = {
        "policy_name": "heuristic_centering",
        "policy_type": "heuristic",
        "rollout_dir": str(heuristic_rollout_dir),
        "induced_seld": evaluator.evaluate_rollout_dir(
            rollout_dir=str(heuristic_rollout_dir),
            output_dir=policy_root / "heuristic_centering" / "induced",
            subset_file_ids=layout["subset_payload"]["all_file_ids"],
            subset_tag="physical",
            oracle_suffix_tag="heuristic_centering",
            force_rebuild=True,
        ),
        "control_metrics": control_metrics_from_rollout_dir(heuristic_rollout_dir),
    }
    summary_paths.append(save_policy_summary(policy_root / "heuristic_centering", heuristic_summary))

    oracle_summary = {
        "policy_name": "oracle_hindsight",
        "policy_type": "oracle",
        "rollout_dir": str(oracle_rollout_dir),
        "induced_seld": evaluator.evaluate_rollout_dir(
            rollout_dir=str(oracle_rollout_dir),
            output_dir=policy_root / "oracle_hindsight" / "induced",
            subset_file_ids=layout["subset_payload"]["all_file_ids"],
            subset_tag="physical",
            oracle_suffix_tag="oracle_hindsight",
            force_rebuild=True,
        ),
        "control_metrics": control_metrics_from_rollout_dir(oracle_rollout_dir),
    }
    summary_paths.append(save_policy_summary(policy_root / "oracle_hindsight", oracle_summary))

    if fixed_yaw0_summary is None:
        raise RuntimeError("fixed_yaw0 summary was not generated")

    task640_checkpoint = args.task640_checkpoint or resolve_task640_checkpoint(REPO_ROOT, args.teacher_task_id)
    task702_checkpoint = args.task702_checkpoint or resolve_task702_checkpoint(REPO_ROOT, args.task702_variant)

    policy_dataset_path = target_root / "physical_task640_policy_dataset.pt"
    build_task640_policy_dataset(
        teacher_task_id=args.teacher_task_id,
        dataset_root=dataset_root,
        feat_label_dir=feat_label_root,
        oracle_rollout_dir=oracle_rollout_dir,
        output_path=policy_dataset_path,
        subset_manifest_path=subset_manifest_path,
        l3_prior_dir=fixed_yaw0_summary["induced_seld"]["output_dir"],
        evaluator_job_id=args.evaluator_job_id,
        action_yaw_degs=parse_float_list(args.task640_action_yaws),
        overwrite=bool(args.overwrite_policy_dataset),
    )
    target_paths = build_task700_and_task702_targets(
        teacher_task_id=args.teacher_task_id,
        policy_dataset_path=policy_dataset_path,
        subset_manifest_path=subset_manifest_path,
        base_checkpoint=task640_checkpoint,
        output_root=target_root,
        switch_cost=float(args.switch_cost),
        gamma=float(args.gamma),
        horizons=str(args.horizons),
        tau_pos=float(args.tau_pos),
        tau_neg=float(args.tau_neg),
        device=args.device,
    )

    task640_summary = run_task640_checkpoint(
        checkpoint_path=task640_checkpoint,
        policy_dataset_path=policy_dataset_path,
        output_root=policy_root / "task640v2_both",
        evaluator=evaluator,
        device=args.device,
        policy_name="task640v2_both",
    )
    task640_summary["control_metrics"] = control_metrics_from_rollout_dir(task640_summary["rollout_dir"])
    summary_paths.append(save_policy_summary(policy_root / "task640v2_both", task640_summary))

    task702_summary = run_task702_checkpoint(
        checkpoint_path=task702_checkpoint,
        target_payload_path=target_paths["task702_target_path"],
        output_root=policy_root / "task702_h128_selectorA",
        evaluator=evaluator,
        selector_name="selectorA",
        policy_name="task702_h128_selectorA",
    )
    task702_summary["control_metrics"] = control_metrics_from_rollout_dir(task702_summary["rollout_dir"])
    summary_paths.append(save_policy_summary(policy_root / "task702_h128_selectorA", task702_summary))

    report = generate_stagea_report(
        summary_paths=summary_paths,
        output_root=report_root,
        baseline_name="fixed_yaw0",
    )

    final_summary = {
        "experiment_root": str(experiment_root),
        "dataset_root": str(dataset_root),
        "feat_label_root": str(feat_label_root),
        "subset_manifest_path": str(subset_manifest_path),
        "task640_checkpoint": str(Path(task640_checkpoint).resolve()),
        "task702_checkpoint": str(Path(task702_checkpoint).resolve()),
        "policy_dataset_path": str(policy_dataset_path.resolve()),
        "target_paths": target_paths,
        "policy_summary_paths": summary_paths,
        "report_root": str(report_root),
        "report_summary": report,
    }
    write_json(eval_root / "stageA_summary.json", final_summary)
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
