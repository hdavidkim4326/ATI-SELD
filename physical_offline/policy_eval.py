import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from task63_policy import ensure_dir
from task640_model import (
    RolloutResult,
    Task640Model,
    action_meta_from_dataset,
    apply_absolute_action,
    export_rollouts,
    rollout_file,
    summarize_rollouts,
)
from task650_pipeline import build_simulator, latest_full_checkpoint
from task700_pipeline import cmd_build_features as task700_build_features
from task700_pipeline import cmd_build_targets as task700_build_targets
from task702_pipeline import (
    ACTION_COUNT,
    CLASS_GOOD,
    ActionValueClassifier,
    cmd_build_targets as task702_build_targets,
    make_pair_features,
    selector_choose_action,
    softmax_np,
)


def resolve_task640_checkpoint(repo_root, teacher_task_id):
    full = latest_full_checkpoint(str(teacher_task_id))
    if full:
        return full
    fallback = Path(repo_root) / "policy_models" / f"task640v2_both_both_smoke_t{teacher_task_id}" / "best.pt"
    return str(fallback.resolve())


def resolve_task702_checkpoint(repo_root, variant="cls_h1_h128_selectorA"):
    return str(
        (Path(repo_root) / "results_l2" / "task702_classifier" / variant / "best.pt").resolve()
    )


def _write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else ["policy"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_task700_and_task702_targets(
    teacher_task_id,
    policy_dataset_path,
    subset_manifest_path,
    base_checkpoint,
    output_root,
    switch_cost=0.005,
    gamma=0.9,
    horizons="1,3",
    tau_pos=0.01,
    tau_neg=0.01,
    device="auto",
):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    simulator_path = output_root / "task650_simulator.pt"
    build_simulator(
        SimpleNamespace(
            teacher_task_id=str(teacher_task_id),
            dataset_path=str(Path(policy_dataset_path).resolve()),
            base_checkpoint=str(Path(base_checkpoint).resolve()),
            subset_manifest=str(Path(subset_manifest_path).resolve()),
            base_switch_cost=float(switch_cost),
            device=str(device),
            output_path=str(simulator_path),
            summary_json=str(output_root / "task650_summary.json"),
            summary_md=str(output_root / "task650_summary.md"),
        )
    )

    task700_feature_path = output_root / "task700_features.pt"
    task700_build_features(
        SimpleNamespace(
            teacher_task_id=str(teacher_task_id),
            simulator_path=str(simulator_path),
            generated_simulator_path="",
            dataset_path="",
            base_checkpoint="",
            subset_manifest="",
            switch_cost=float(switch_cost),
            device=str(device),
            output_path=str(task700_feature_path),
            summary_json=str(output_root / "task700_feature_summary.json"),
            summary_md=str(output_root / "task700_feature_summary.md"),
            summary_csv=str(output_root / "task700_feature_summary.csv"),
        )
    )

    task700_target_path = output_root / "task700_targets.pt"
    task700_build_targets(
        SimpleNamespace(
            teacher_task_id=str(teacher_task_id),
            feature_path=str(task700_feature_path),
            gamma=float(gamma),
            horizons=str(horizons),
            output_path=str(task700_target_path),
            summary_json=str(output_root / "task700_target_summary.json"),
            summary_md=str(output_root / "task700_target_summary.md"),
            summary_csv=str(output_root / "task700_target_summary.csv"),
        )
    )

    task702_target_path = output_root / "task702_targets.pt"
    task702_build_targets(
        SimpleNamespace(
            task700_target_path=str(task700_target_path),
            output_path=str(task702_target_path),
            tau_pos=float(tau_pos),
            tau_neg=float(tau_neg),
            horizons=str(horizons),
            summary_json=str(output_root / "task702_target_summary.json"),
            summary_md=str(output_root / "task702_target_summary.md"),
            class_distribution_csv=str(output_root / "task702_class_distribution.csv"),
            coverage_csv=str(output_root / "task702_coverage.csv"),
        )
    )
    return {
        "task650_simulator_path": str(simulator_path),
        "task700_feature_path": str(task700_feature_path),
        "task700_target_path": str(task700_target_path),
        "task702_target_path": str(task702_target_path),
    }


def run_task640_checkpoint(
    checkpoint_path,
    policy_dataset_path,
    output_root,
    evaluator,
    device="auto",
    policy_name="task640v2_both",
):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if str(device) == "auto" and torch.cuda.is_available() else str(device) if str(device) != "auto" else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    dataset_payload = torch.load(policy_dataset_path, map_location="cpu", weights_only=False)
    meta = dataset_payload["meta"]
    file_ids = list(dataset_payload["files"].keys())

    model = Task640Model(
        context_dim=int(checkpoint["context_dim"]),
        nb_actions=int(checkpoint["nb_actions"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    results = [
        rollout_file(
            model=model,
            file_id=file_id,
            file_entry=dataset_payload["files"][file_id],
            meta=meta,
            device=device,
            switch_cost=float(checkpoint.get("switch_cost", meta.get("task640_switch_cost_default", 0.001))),
            objective_name=checkpoint.get("objective", "base"),
            objective_config=checkpoint.get("objective_config", {}),
            state_variant=checkpoint.get("state_variant", "task640_base"),
            state_config=checkpoint.get("state_config", {}),
        )
        for file_id in file_ids
    ]

    rollout_dir = output_root / "rollouts"
    export_rollouts(str(rollout_dir), results)
    induced = evaluator.evaluate_rollout_dir(
        rollout_dir=str(rollout_dir),
        output_dir=output_root / "induced",
        subset_file_ids=file_ids,
        subset_tag="physical",
        oracle_suffix_tag=f"{policy_name}_physical",
        force_rebuild=True,
    )
    imitation = summarize_rollouts(results, meta)
    summary = {
        "policy_name": policy_name,
        "policy_type": "learned_base",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "rollout_dir": str(rollout_dir),
        "induced_seld": induced,
        "imitation_metrics": imitation,
        "control_metrics": {},
    }
    return summary


def _load_task702_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = ActionValueClassifier(int(ckpt["input_dim"]), int(ckpt["hidden_dim"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return ckpt, model


def run_task702_checkpoint(
    checkpoint_path,
    target_payload_path,
    output_root,
    evaluator,
    selector_name="selectorA",
    policy_name="task702_h128_selectorA",
):
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    target_payload = torch.load(target_payload_path, map_location="cpu", weights_only=False)
    ckpt, model = _load_task702_model(checkpoint_path, evaluator.device)

    meta = target_payload["meta"]
    action_names = list(target_payload["action_space"])
    action_meta = action_meta_from_dataset(meta)
    feat_mean = np.asarray(ckpt["feature_mean"], dtype=np.float32)
    feat_std = np.asarray(ckpt["feature_std"], dtype=np.float32)
    horizon = int(ckpt["horizon"])

    file_ids = list(target_payload["files"].keys())
    results = []
    selector_rows = []
    action_hist = []
    override_rates = []
    file_rows = []

    for file_id in file_ids:
        target_file = target_payload["files"][file_id]
        raw_file = target_payload["files_raw"][file_id]
        nb_segments = int(np.asarray(raw_file["score_table"]).shape[0])
        prev_idx = int(target_file["initial_prev_idx"])
        prev_action_id = 0
        prev_yaw_rad = 0.0

        pred_action_ids = []
        target_action_ids = []
        pred_yaw_rad = []
        target_yaw_rad = []
        pred_yaw_bins = []
        target_yaw_bins = []
        pred_entropy = []
        pred_scores = []
        teacher_utility_raw = []
        teacher_margin = []
        teacher_hold_margin = []
        teacher_hold_near_best = []
        teacher_hold_activation = []
        teacher_top2_action_ids = []
        teacher_best_gain = []
        teacher_ambiguity = []
        teacher_prev_yaw_distance_bins = []
        rows = []
        file_hist = np.zeros((ACTION_COUNT,), dtype=np.int64)
        file_override = 0

        for seg_idx in range(nb_segments):
            score = np.asarray(raw_file["score_table"][seg_idx, prev_idx], dtype=np.float32)
            base_prob = softmax_np(score)
            base_action = int(target_file["base_action_table"][seg_idx, prev_idx, prev_action_id])
            planner_adv = np.asarray(
                target_file["advantage_tables"][horizon][seg_idx, prev_idx, prev_action_id],
                dtype=np.float32,
            )
            planner_action = int(target_file["greedy_action_tables"][horizon][seg_idx, prev_idx, prev_action_id])
            true_class = np.asarray(
                target_file["class_label_tables"][horizon][seg_idx, prev_idx, prev_action_id],
                dtype=np.int64,
            )
            state_feature = np.asarray(
                target_file["state_features"][seg_idx, prev_idx, prev_action_id],
                dtype=np.float32,
            )
            action_features = np.asarray(
                target_file["action_features"][seg_idx, prev_idx, prev_action_id],
                dtype=np.float32,
            )
            pair_feat = make_pair_features(state_feature, action_features, base_action, feat_mean, feat_std)
            with torch.no_grad():
                logits = model(torch.from_numpy(pair_feat).to(evaluator.device)).cpu().numpy()
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = prob / np.clip(prob.sum(axis=1, keepdims=True), 1e-8, None)
            pred_class = np.argmax(prob, axis=1).astype(np.int64)
            good_prob = prob[:, CLASS_GOOD]
            chosen_action, reason = selector_choose_action(
                selector_name,
                base_action,
                base_prob,
                planner_adv,
                pred_class,
                good_prob,
            )
            yaw_rad, yaw_deg, yaw_bin = apply_absolute_action(
                chosen_action,
                prev_yaw_rad,
                action_meta,
                meta["bin_step_deg"],
                meta["nb_bins"],
            )
            target_action = int(raw_file["task640_teacher_top1_action"][seg_idx, prev_idx])
            target_yaw_ref, _, target_yaw_bin_ref = apply_absolute_action(
                target_action,
                float(raw_file["task640_prev_yaw_rad"][prev_idx]),
                action_meta,
                meta["bin_step_deg"],
                meta["nb_bins"],
            )
            file_override += int(chosen_action != base_action)
            file_hist[chosen_action] += 1
            entropy = float(-(base_prob * np.log2(base_prob + 1e-8)).sum())
            rows.append(
                {
                    "file_id": file_id,
                    "segment_idx": int(raw_file["segment_idx"][seg_idx]),
                    "start_label_frame": int(raw_file["start_label_frame"][seg_idx]),
                    "start_time_s": float(raw_file["start_time_s"][seg_idx]),
                    "duration_frames": int(raw_file["duration_frames"][seg_idx]),
                    "prev_yaw_deg": float(np.rad2deg(prev_yaw_rad)),
                    "prev_yaw_bin": int(raw_file["task640_prev_yaw_bin"][prev_idx]),
                    "chosen_action_id": int(chosen_action),
                    "chosen_action": action_names[chosen_action],
                    "target_action_id": int(target_action),
                    "target_action": action_names[target_action],
                    "yaw_rad": float(yaw_rad),
                    "yaw_deg": float(yaw_deg),
                    "yaw_bin": int(yaw_bin),
                    "target_yaw_rad": float(target_yaw_ref),
                    "target_yaw_deg": float(np.rad2deg(target_yaw_ref)),
                    "target_yaw_bin": int(target_yaw_bin_ref),
                    "top1_top2_margin": float(raw_file["task640_teacher_top1_margin"][seg_idx, prev_idx]),
                    "top1_hold_margin": float(raw_file["task640_teacher_top1_hold_margin"][seg_idx, prev_idx]),
                    "hold_near_best": int(raw_file["task640_hold_near_best"][seg_idx, prev_idx]),
                    "conditional_hold_activation": 0,
                    "pred_entropy": float(entropy),
                }
            )
            selector_rows.append(
                {
                    "file_id": file_id,
                    "segment_idx": int(raw_file["segment_idx"][seg_idx]),
                    "selector": selector_name,
                    "base_action": action_names[base_action],
                    "planner_action": action_names[planner_action],
                    "chosen_action": action_names[chosen_action],
                    "planner_best_in_good_set": int(pred_class[planner_action] == CLASS_GOOD),
                    "good_set_size": int(np.sum(pred_class == CLASS_GOOD)),
                    "false_override": int(chosen_action != base_action and true_class[chosen_action] != CLASS_GOOD),
                    "override": int(chosen_action != base_action),
                    "selection_reason": reason,
                }
            )
            pred_action_ids.append(int(chosen_action))
            target_action_ids.append(int(target_action))
            pred_yaw_rad.append(float(yaw_rad))
            target_yaw_rad.append(float(raw_file["teacher_yaw_rad"][seg_idx]))
            pred_yaw_bins.append(int(yaw_bin))
            target_yaw_bins.append(int(raw_file["teacher_yaw_bin"][seg_idx]))
            pred_entropy.append(float(entropy))
            pred_scores.append(np.asarray(score, dtype=np.float32))
            teacher_utility_raw.append(np.asarray(raw_file["task640_action_utilities_raw"][seg_idx, prev_idx], dtype=np.float32))
            teacher_margin.append(float(raw_file["task640_teacher_top1_margin"][seg_idx, prev_idx]))
            teacher_hold_margin.append(float(raw_file["task640_teacher_top1_hold_margin"][seg_idx, prev_idx]))
            teacher_hold_near_best.append(int(raw_file["task640_hold_near_best"][seg_idx, prev_idx]))
            teacher_hold_activation.append(0)
            teacher_top2_action_ids.append(int(raw_file["task640_teacher_top2_action"][seg_idx, prev_idx]))
            teacher_best_gain.append(float(raw_file["task640_best_gain"][seg_idx, prev_idx]))
            teacher_ambiguity.append(float(raw_file["ambiguity"][seg_idx]))
            teacher_prev_yaw_distance_bins.append(
                float(
                    min(
                        abs(int(raw_file["task640_prev_yaw_bin"][prev_idx]) - int(raw_file["teacher_yaw_bin"][seg_idx])),
                        int(meta["nb_bins"])
                        - abs(int(raw_file["task640_prev_yaw_bin"][prev_idx]) - int(raw_file["teacher_yaw_bin"][seg_idx])),
                    )
                )
            )
            prev_idx = int(target_file["next_prev_idx"][prev_idx, chosen_action])
            prev_action_id = int(target_file["next_prev_action"][chosen_action])
            prev_yaw_rad = float(yaw_rad)

        result = RolloutResult(
            file_id=file_id,
            rows=rows,
            pred_action_ids=pred_action_ids,
            target_action_ids=target_action_ids,
            pred_yaw_rad=pred_yaw_rad,
            target_yaw_rad=target_yaw_rad,
            pred_yaw_bins=pred_yaw_bins,
            target_yaw_bins=target_yaw_bins,
            pred_score_entropy=pred_entropy,
            pred_scores=pred_scores,
            teacher_utility_raw=teacher_utility_raw,
            teacher_top1_margin=teacher_margin,
            teacher_top1_hold_margin=teacher_hold_margin,
            teacher_hold_near_best=teacher_hold_near_best,
            teacher_hold_activation=teacher_hold_activation,
            teacher_top2_action_ids=teacher_top2_action_ids,
            teacher_best_gain=teacher_best_gain,
            teacher_ambiguity=teacher_ambiguity,
            teacher_prev_yaw_distance_bins=teacher_prev_yaw_distance_bins,
        )
        results.append(result)
        override_rates.append(float(file_override) / float(max(nb_segments, 1)))
        action_hist.append(file_hist.astype(np.float32) / float(max(np.sum(file_hist), 1)))
        file_sel = [row for row in selector_rows if row["file_id"] == file_id]
        file_rows.append(
            {
                "file_id": file_id,
                "selector": selector_name,
                "override_rate": float(file_override) / float(max(nb_segments, 1)),
                "hold_ratio": float(np.mean(np.asarray(pred_action_ids) == 0)) if pred_action_ids else 0.0,
                "switch_rate": float(np.mean(np.asarray(pred_action_ids)[1:] != np.asarray(pred_action_ids)[:-1])) if len(pred_action_ids) > 1 else 0.0,
                "dominant_action": action_names[int(np.argmax(file_hist))],
                "planner_good_coverage": float(np.mean([row["planner_best_in_good_set"] for row in file_sel])) if file_sel else 0.0,
                "selector_false_override_rate": float(np.mean([row["false_override"] for row in file_sel if row["override"]])) if any(row["override"] for row in file_sel) else 0.0,
            }
        )

    rollout_dir = output_root / "rollouts"
    export_rollouts(str(rollout_dir), results)
    induced = evaluator.evaluate_rollout_dir(
        rollout_dir=str(rollout_dir),
        output_dir=output_root / "induced",
        subset_file_ids=file_ids,
        subset_tag="physical",
        oracle_suffix_tag=f"{policy_name}_physical",
        force_rebuild=True,
    )
    imitation = summarize_rollouts(results, target_payload["meta"])
    full_hist = np.mean(np.asarray(action_hist, dtype=np.float32), axis=0).tolist() if action_hist else [0.0] * ACTION_COUNT
    planner_cover = float(np.mean([row["planner_best_in_good_set"] for row in selector_rows])) if selector_rows else 0.0
    false_override = float(np.mean([row["false_override"] for row in selector_rows if row["override"]])) if any(row["override"] for row in selector_rows) else 0.0
    return {
        "policy_name": policy_name,
        "policy_type": "learned_correction",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "rollout_dir": str(rollout_dir),
        "selector": selector_name,
        "horizon": horizon,
        "induced_seld": induced,
        "imitation_metrics": imitation,
        "full_action_histogram": full_hist,
        "override_rate": float(np.mean(override_rates)) if override_rates else 0.0,
        "planner_good_coverage": planner_cover,
        "selector_false_override_rate": false_override,
        "selector_rows": selector_rows,
        "file_rows": file_rows,
        "control_metrics": {},
    }

