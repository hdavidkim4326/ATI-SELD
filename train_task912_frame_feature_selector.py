#!/usr/bin/env python3
"""Task912: frame-feature yaw selector for the 4:30 physical control line.

Task910 showed a learned file-level yaw selector can beat yaw0/heuristic, but
Task911 showed that reducing false corrections with only file-level summaries is
too blunt.  Task912 extracts prediction-only frame diagnostics from the frozen
Task909 evaluator and uses them as selector features:

* SED confidence / margin / entropy
* active-frame rate and class stability
* DOA circular dispersion and frame-to-frame jitter

Two selector variants are evaluated with leave-one-take-out splits:

* yaw0_frame_scorer: runtime-realistic, uses frame diagnostics from yaw0 only.
* candidate_frame_scorer: offline/probe-all-yaws, also uses diagnostics from
  each candidate yaw before choosing.

No ground-truth angle is included in the selector state.  Ground truth is only
used for the full-information training target and evaluation, as in Task910.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_task910_conservative_yaw_selector import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_TASK909_ROOT,
    RidgeModel,
    actual_loss,
    aggregate_policy_rows,
    build_groups,
    build_summary,
    class_onehot,
    fixed_yaw_metrics,
    fit_ridge,
    fnum,
    group_action_features,
    json_safe,
    parse_float_list,
    parse_int_list,
    read_csv,
    state_features as task910_state_features,
    trig_deg,
    wrap_deg,
    write_csv,
    yaw0_loss,
    yaw0_row,
)


try:
    import torch

    from run_task903_two_stage_dropin import (  # noqa: E402
        aggregate_feature_frames,
        append_class_onehot,
        circular_mean_deg,
        load_doa_model,
        load_sed_gate,
        predict_doa,
        predict_sed,
        unit_to_angle_deg,
    )
except Exception:  # pragma: no cover - handled at runtime when feature build is requested.
    torch = None


FRAME_FEATURE_COLUMNS = [
    "active_rate",
    "active_count_log",
    "sed_top1_mean",
    "sed_top1_p10",
    "sed_margin_mean",
    "sed_margin_p10",
    "sed_entropy_mean",
    "nonbg_prob_mean",
    "nonbg_prob_p90",
    "active_conf_mean",
    "active_conf_p10",
    "active_margin_mean",
    "active_margin_p10",
    "dominant_class_fraction",
    "pred_class_switch_rate",
    "active_segment_count_log",
    "azimuth_resultant_length",
    "azimuth_circular_std_deg_norm",
    "azimuth_offset_std_deg_norm",
    "azimuth_offset_p90_abs_deg_norm",
    "azimuth_step_mean_abs_deg_norm",
    "azimuth_step_p90_abs_deg_norm",
    "mean_predicted_azimuth_sin",
    "mean_predicted_azimuth_cos",
]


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
        "--prepared-manifest",
        type=Path,
        default=DEFAULT_TASK909_ROOT / "prepared_yaw_manifest.csv",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=ROOT
        / "today_offline_20260429/work/430_yaw_augmented_control_eval/cache/seld_feat_label/foa_eval_norm",
    )
    parser.add_argument(
        "--sed-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_909/430_yaw_augmented_sed_gate",
    )
    parser.add_argument(
        "--doa-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_909/430_yaw_augmented_doa",
    )
    parser.add_argument(
        "--task910-predictions",
        type=Path,
        default=ROOT
        / "physical_seld_results_runs_910/conservative_yaw_selector/task910_file_predictions.csv",
    )
    parser.add_argument(
        "--task911-summary",
        type=Path,
        default=ROOT / "physical_seld_results_runs_911/false_correction_guard/task911_summary.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_912/frame_feature_selector",
    )
    parser.add_argument("--holdout-takes", default="1,2,3")
    parser.add_argument("--ridge-lambdas", default="0.1,1,10,100")
    parser.add_argument("--movement-costs", default="0,1,3,5")
    parser.add_argument("--gain-thresholds", default="0,1,2,3,5")
    parser.add_argument("--margin-thresholds", default="0,0.5,1,2")
    parser.add_argument("--false-correction-penalties", default="0,2,5")
    parser.add_argument("--min-train-intervention-rate", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rebuild-frame-features", action="store_true")
    parser.add_argument("--report-name", default="TASK912_REPORT.md")
    return parser.parse_args()


def percentile(values: np.ndarray, q: float, default: float = 0.0) -> float:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return float(default)
    return float(np.percentile(vals, q))


def safe_mean(values: np.ndarray, default: float = 0.0) -> float:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return float(default)
    return float(np.mean(vals))


def merge_segments(frames: np.ndarray, gap_frames: int = 1) -> int:
    vals = sorted(set(int(v) for v in frames.tolist()))
    if not vals:
        return 0
    count = 1
    prev = vals[0]
    for frame in vals[1:]:
        if frame - prev > gap_frames:
            count += 1
        prev = frame
    return count


def circular_resultant(values: np.ndarray) -> Tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return 0.0, 180.0, 180.0
    rad = np.deg2rad(vals)
    mean_sin = float(np.mean(np.sin(rad)))
    mean_cos = float(np.mean(np.cos(rad)))
    r = float(np.clip(math.sqrt(mean_sin * mean_sin + mean_cos * mean_cos), 0.0, 1.0))
    circ_std = math.sqrt(max(0.0, -2.0 * math.log(max(r, 1e-8)))) * 180.0 / math.pi
    mean_az = float(circular_mean_deg(vals.tolist()))
    offsets = np.asarray([wrap_deg(v - mean_az) for v in vals], dtype=np.float64)
    return r, float(circ_std), float(np.std(offsets))


def summarize_frame_predictions(
    sed_pred: np.ndarray,
    sed_probs: np.ndarray,
    pred_az: np.ndarray,
) -> Dict[str, object]:
    n_frames = max(1, int(len(sed_pred)))
    pred = sed_pred.astype(np.int64)
    active = pred > 0
    top = np.sort(sed_probs, axis=1)[:, ::-1]
    top1 = top[:, 0]
    top2 = top[:, 1] if top.shape[1] > 1 else np.zeros_like(top1)
    margin = top1 - top2
    entropy = -np.sum(sed_probs * np.log(np.maximum(sed_probs, 1e-8)), axis=1) / math.log(sed_probs.shape[1])
    nonbg = np.max(sed_probs[:, 1:], axis=1)

    active_idx = np.where(active)[0]
    active_conf = sed_probs[active_idx, pred[active_idx]] if active_idx.size else np.asarray([], dtype=np.float64)
    active_margin = margin[active_idx] if active_idx.size else np.asarray([], dtype=np.float64)
    active_az = pred_az[active_idx] if active_idx.size else np.asarray([], dtype=np.float64)
    active_count = int(active_idx.size)
    if active_count:
        counts = Counter(pred[active_idx].tolist())
        dominant_fraction = max(counts.values()) / float(active_count)
        switches = np.sum(pred[active_idx][1:] != pred[active_idx][:-1]) if active_count > 1 else 0
        switch_rate = float(switches / max(1, active_count - 1))
        segments = merge_segments(active_idx)
        mean_az = float(circular_mean_deg(active_az.tolist()))
        offsets = np.asarray([abs(wrap_deg(v - mean_az)) for v in active_az], dtype=np.float64)
        if active_count > 1:
            steps = np.asarray(
                [abs(wrap_deg(active_az[i] - active_az[i - 1])) for i in range(1, active_count)],
                dtype=np.float64,
            )
        else:
            steps = np.asarray([], dtype=np.float64)
    else:
        dominant_fraction = 0.0
        switch_rate = 0.0
        segments = 0
        mean_az = 0.0
        offsets = np.asarray([], dtype=np.float64)
        steps = np.asarray([], dtype=np.float64)

    resultant, circ_std, offset_std = circular_resultant(active_az)
    mean_sin, mean_cos = trig_deg(mean_az)
    return {
        "num_prediction_frames": int(n_frames),
        "active_count": int(active_count),
        "active_rate": float(active_count / float(n_frames)),
        "active_count_log": float(math.log1p(active_count) / 5.0),
        "sed_top1_mean": safe_mean(top1),
        "sed_top1_p10": percentile(top1, 10),
        "sed_margin_mean": safe_mean(margin),
        "sed_margin_p10": percentile(margin, 10),
        "sed_entropy_mean": safe_mean(entropy),
        "nonbg_prob_mean": safe_mean(nonbg),
        "nonbg_prob_p90": percentile(nonbg, 90),
        "active_conf_mean": safe_mean(active_conf),
        "active_conf_p10": percentile(active_conf, 10),
        "active_margin_mean": safe_mean(active_margin),
        "active_margin_p10": percentile(active_margin, 10),
        "dominant_class_fraction": float(dominant_fraction),
        "pred_class_switch_rate": float(switch_rate),
        "active_segment_count": int(segments),
        "active_segment_count_log": float(math.log1p(segments) / 3.0),
        "mean_predicted_azimuth_deg_frame": float(mean_az),
        "mean_predicted_azimuth_sin": float(mean_sin),
        "mean_predicted_azimuth_cos": float(mean_cos),
        "azimuth_resultant_length": float(resultant),
        "azimuth_circular_std_deg": float(circ_std),
        "azimuth_circular_std_deg_norm": float(min(circ_std, 180.0) / 180.0),
        "azimuth_offset_std_deg": float(offset_std),
        "azimuth_offset_std_deg_norm": float(min(offset_std, 180.0) / 180.0),
        "azimuth_offset_p90_abs_deg": percentile(offsets, 90),
        "azimuth_offset_p90_abs_deg_norm": float(min(percentile(offsets, 90), 180.0) / 180.0),
        "azimuth_step_mean_abs_deg": safe_mean(steps),
        "azimuth_step_mean_abs_deg_norm": float(min(safe_mean(steps), 180.0) / 180.0),
        "azimuth_step_p90_abs_deg": percentile(steps, 90),
        "azimuth_step_p90_abs_deg_norm": float(min(percentile(steps, 90), 180.0) / 180.0),
    }


def model_paths_for_take(args: argparse.Namespace, take: int) -> Tuple[Path, Path]:
    sed = args.sed_root / f"task907_430_sed_holdout_take{take}" / "model.pt"
    doa = args.doa_root / f"task906_430_with_task907sed_holdout_take{take}" / "doa_model.pt"
    return sed, doa


def build_frame_feature_rows(args: argparse.Namespace, yaw_rows: Sequence[Mapping[str, str]]) -> List[Dict[str, object]]:
    if torch is None:
        raise RuntimeError(
            "torch is required to rebuild frame features. Run with the seld environment, e.g. "
            "/home/hdavidkim/miniconda3/envs/seld/bin/python train_task912_frame_feature_selector.py"
        )
    device_name = args.device
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    manifest = {row["prepared_file_id"]: row for row in read_csv(args.prepared_manifest)}
    wanted_ids = [row["prepared_file_id"] for row in yaw_rows]
    takes = sorted({int(float(manifest[file_id]["take"])) for file_id in wanted_ids if file_id in manifest})
    models = {}
    for take in takes:
        sed_path, doa_path = model_paths_for_take(args, take)
        sed_model, sed_ckpt = load_sed_gate(sed_path, device)
        doa_model, doa_ckpt = load_doa_model(doa_path, device)
        models[take] = {
            "sed_model": sed_model,
            "sed_ckpt": sed_ckpt,
            "doa_model": doa_model,
            "doa_ckpt": doa_ckpt,
            "sed_model_path": str(sed_path),
            "doa_model_path": str(doa_path),
        }

    out: List[Dict[str, object]] = []
    for idx, file_id in enumerate(wanted_ids, start=1):
        row = manifest.get(file_id)
        if row is None:
            continue
        feat_path = args.feature_dir / f"{file_id}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(feat_path)
        take = int(float(row["take"]))
        pack = models[take]
        feat = np.load(feat_path)
        nb_label_frames = int(feat.shape[0] // 5)
        x = aggregate_feature_frames(feat, nb_label_frames, group=5)
        sed_pred, sed_probs = predict_sed(
            pack["sed_model"],
            pack["sed_ckpt"],
            x,
            device,
            int(args.batch_size),
        )
        doa_ckpt = pack["doa_ckpt"]
        x_doa = ((x - doa_ckpt["mean"]) / doa_ckpt["std"]).astype(np.float32)
        doa_input = append_class_onehot(x_doa, sed_pred)
        pred_az = unit_to_angle_deg(predict_doa(pack["doa_model"], doa_input, device, int(args.batch_size)))
        stats = summarize_frame_predictions(sed_pred, sed_probs, pred_az)
        out.append(
            {
                "source_id": row["source_id"],
                "prepared_file_id": file_id,
                "virtual_yaw_deg": float(row["virtual_yaw_deg"]),
                "take": take,
                "source_wav": row["source_wav"],
                "class_slugs": row["class_slugs"],
                "angle_deg": row.get("angle_deg"),
                "sed_model": pack["sed_model_path"],
                "doa_model": pack["doa_model_path"],
                **stats,
            }
        )
        if idx % 100 == 0:
            print(f"built frame features: {idx}/{len(wanted_ids)}")
    return out


def load_or_build_frame_features(
    args: argparse.Namespace,
    yaw_rows: Sequence[Mapping[str, str]],
) -> Dict[Tuple[str, float], Dict[str, str]]:
    feature_csv = args.output_root / "task912_frame_features.csv"
    if args.rebuild_frame_features or not feature_csv.exists():
        args.output_root.mkdir(parents=True, exist_ok=True)
        rows = build_frame_feature_rows(args, yaw_rows)
        write_csv(feature_csv, rows)
    return {
        (str(row["source_id"]), float(row["virtual_yaw_deg"])): dict(row)
        for row in read_csv(feature_csv)
    }


def frame_vector(row: Mapping[str, object]) -> np.ndarray:
    return np.asarray([fnum(row.get(col), 0.0) for col in FRAME_FEATURE_COLUMNS], dtype=np.float64)


def yaw0_frame_features(
    group: Mapping[float, Mapping[str, str]],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
) -> np.ndarray:
    row0 = yaw0_row(group)
    key = (str(row0["source_id"]), 0.0)
    return frame_vector(frame_features[key])


def extended_state_features(
    group: Mapping[float, Mapping[str, str]],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
) -> np.ndarray:
    return np.concatenate([task910_state_features(group), yaw0_frame_features(group, frame_features)])


def action_features_from_state(state: np.ndarray, yaw: float, pred_az: float) -> np.ndarray:
    yaw = float(yaw)
    s_yaw, c_yaw = trig_deg(yaw)
    target = wrap_deg(pred_az + yaw)
    s_target, c_target = trig_deg(target)
    class_vec = np.asarray(class_onehot(""), dtype=np.float64)
    # The base Task910 state keeps class one-hot in the last three positions
    # before frame features.  Use that slice for yaw/class interactions.
    if len(state) >= len(FRAME_FEATURE_COLUMNS) + len(CLASS_NAMES):
        class_start = len(task910_state_features({0.0: yaw0_row_placeholder()})) - len(CLASS_NAMES)
        class_vec = state[class_start : class_start + len(CLASS_NAMES)]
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
                ],
                dtype=np.float64,
            ),
            interactions,
        ]
    )


def yaw0_row_placeholder() -> Dict[str, str]:
    return {
        "source_id": "_placeholder",
        "mean_predicted_azimuth_deg": "0",
        "num_label_frames": "1",
        "pred_active_count": "0",
        "class_slugs": "",
    }


def group_frame_action_features(
    group: Mapping[float, Mapping[str, str]],
    yaw: float,
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    use_candidate_frame: bool,
) -> np.ndarray:
    state = extended_state_features(group, frame_features)
    pred_az = wrap_deg(fnum(yaw0_row(group).get("mean_predicted_azimuth_deg"), 0.0))
    base = action_features_from_state(state, yaw, pred_az)
    if not use_candidate_frame:
        return base
    row = group[float(yaw)]
    source_id = str(row["source_id"])
    cand = frame_vector(frame_features[(source_id, float(yaw))])
    yaw0 = frame_vector(frame_features[(source_id, 0.0)])
    return np.concatenate([base, cand, cand - yaw0, np.abs(cand - yaw0)])


def build_training_matrix(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    source_ids: Sequence[str],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    movement_cost: float,
    use_candidate_frame: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for source_id in source_ids:
        group = groups[source_id]
        for yaw, row in sorted(group.items()):
            xs.append(group_frame_action_features(group, yaw, frame_features, use_candidate_frame))
            ys.append(fnum(row["control_loss"]) + float(movement_cost) * abs(float(yaw)) / 90.0)
    return np.vstack(xs), np.asarray(ys, dtype=np.float64)


def choose_by_frame_scorer(
    model: RidgeModel,
    group: Mapping[float, Mapping[str, str]],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    gain_threshold: float,
    margin_threshold: float,
    use_candidate_frame: bool,
) -> Tuple[float, Dict[str, float]]:
    yaws = sorted(group)
    x = np.vstack(
        [
            group_frame_action_features(group, yaw, frame_features, use_candidate_frame)
            for yaw in yaws
        ]
    )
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


def evaluate_policy(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    source_ids: Sequence[str],
    chooser,
    policy_name: str,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    losses: List[float] = []
    yaw0_losses: List[float] = []
    heuristic_losses: List[float] = []
    oracle_losses: List[float] = []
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
                "yaw0_mean_predicted_azimuth_deg": fnum(summary_row["yaw0_mean_predicted_azimuth_deg"]),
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


def tune_frame_scorer(
    groups: Mapping[str, Mapping[float, Mapping[str, str]]],
    summary: Mapping[str, Mapping[str, str]],
    train_ids: Sequence[str],
    frame_features: Mapping[Tuple[str, float], Mapping[str, str]],
    lambdas: Sequence[float],
    movement_costs: Sequence[float],
    gain_thresholds: Sequence[float],
    margin_thresholds: Sequence[float],
    false_penalties: Sequence[float],
    min_intervention_rate: float,
    use_candidate_frame: bool,
    policy_name: str,
) -> Tuple[RidgeModel, Dict[str, object]]:
    best = None
    fallback = None
    for movement_cost in movement_costs:
        x_train, y_train = build_training_matrix(
            groups,
            train_ids,
            frame_features,
            movement_cost,
            use_candidate_frame,
        )
        for lam in lambdas:
            model = fit_ridge(x_train, y_train, float(lam))
            for gain_th in gain_thresholds:
                for margin_th in margin_thresholds:
                    for false_penalty in false_penalties:
                        metrics, _ = evaluate_policy(
                            groups,
                            summary,
                            train_ids,
                            lambda group, _summary_row, m=model, g=gain_th, mm=margin_th: choose_by_frame_scorer(
                                m,
                                group,
                                frame_features,
                                g,
                                mm,
                                use_candidate_frame,
                            ),
                            policy_name,
                        )
                        objective = float(metrics["mean_loss"]) + float(false_penalty) * float(
                            metrics["false_correction_rate"]
                        )
                        candidate = (
                            objective,
                            -float(metrics["gain_vs_yaw0"]),
                            float(metrics["false_correction_rate"]),
                            {
                                "lambda": float(lam),
                                "movement_cost": float(movement_cost),
                                "gain_threshold": float(gain_th),
                                "margin_threshold": float(margin_th),
                                "false_correction_penalty": float(false_penalty),
                                "train_objective": float(objective),
                                "train_metrics": metrics,
                            },
                            model,
                        )
                        if fallback is None or candidate[:3] < fallback[:3]:
                            fallback = candidate
                        if float(metrics["intervention_rate"]) < float(min_intervention_rate):
                            continue
                        if best is None or candidate[:3] < best[:3]:
                            best = candidate
    chosen = best or fallback
    assert chosen is not None
    return chosen[4], chosen[3]


def read_task910_metrics(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    rows = [row for row in read_csv(path) if row.get("policy") == "ridge_scorer"]
    if not rows:
        return {}
    return aggregate_policy_rows(rows, "ridge_scorer")


def read_task911_metrics(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("aggregate", {}).get("policies", {})


def false_correction_table(rows: Sequence[Mapping[str, object]], policy: str) -> List[Dict[str, object]]:
    selected = [row for row in rows if row["policy"] == policy and int(row["false_correction"])]
    out = []
    for row in sorted(selected, key=lambda r: float(r["gain_vs_yaw0"])):
        out.append(
            {
                "source_id": row["source_id"],
                "policy": row["policy"],
                "class_slugs": row["class_slugs"],
                "take": row["take"],
                "angle_deg": row["angle_deg"],
                "yaw0_mean_predicted_azimuth_deg": row["yaw0_mean_predicted_azimuth_deg"],
                "selected_yaw_deg": row["selected_yaw_deg"],
                "yaw0_loss": row["yaw0_loss"],
                "selected_loss": row["selected_loss"],
                "gain_vs_yaw0": row["gain_vs_yaw0"],
                "heuristic_yaw_deg": row["heuristic_yaw_deg"],
                "gain_vs_heuristic": row["gain_vs_heuristic"],
                "oracle_yaw_deg": row["oracle_yaw_deg"],
            }
        )
    return out


def markdown_report(summary: Mapping[str, object], false_rows: Sequence[Mapping[str, object]], path: Path) -> None:
    agg = summary["aggregate"]
    winner = summary["winner_policy"]
    runtime_winner = summary.get("runtime_winner_policy")
    lines = [
        "# Task912 frame-feature selector",
        "",
        "## Goal",
        "",
        "Add prediction-only frame diagnostics to the Task910 selector state.",
        "The practical question is whether confidence/dispersion features reduce false corrections without losing Task910 gain.",
        "",
        "## Baselines",
        "",
        f"- yaw0 mean loss: `{agg['yaw0_mean_loss']:.3f}`",
        f"- heuristic mean loss: `{agg['heuristic_mean_loss']:.3f}`",
        f"- oracle mean loss: `{agg['oracle_mean_loss']:.3f}`",
    ]
    if agg.get("task910_ridge"):
        task910 = agg["task910_ridge"]
        lines.append(
            f"- task910 ridge: loss `{task910['mean_loss']:.3f}`, false `{task910['false_correction_rate']:.3f}`"
        )
    task911 = agg.get("task911_policies", {})
    if task911.get("balanced_rule_guarded_task910"):
        t911 = task911["balanced_rule_guarded_task910"]
        lines.append(
            f"- task911 balanced: loss `{t911['mean_loss']:.3f}`, false `{t911['false_correction_rate']:.3f}`"
        )
    lines.extend(["", "## Task912 Policies", ""])
    for name, metrics in agg["policies"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- mean loss: `{metrics['mean_loss']:.3f}`",
                f"- gain vs yaw0: `{metrics['gain_vs_yaw0']:.3f}`",
                f"- gain vs heuristic: `{metrics['gain_vs_heuristic']:.3f}`",
                f"- oracle gap: `{metrics['oracle_gap']:.3f}`",
                f"- false correction rate: `{metrics['false_correction_rate']:.3f}`",
                f"- intervention rate: `{metrics['intervention_rate']:.3f}`",
                f"- selected yaw counts: `{metrics['selected_yaw_counts']}`",
                "",
            ]
        )
    lines.extend(["## Winner", "", f"- overall/offline winner policy: `{winner}`"])
    if runtime_winner:
        lines.append(f"- yaw0-only runtime policy: `{runtime_winner}`")
    lines.extend(["", "## Remaining False Corrections", ""])
    for row in false_rows[:12]:
        lines.append(
            f"- `{row['source_id']}` class={row['class_slugs']} angle={float(row['angle_deg']):+.0f} "
            f"selected={float(row['selected_yaw_deg']):+.0f} gain={float(row['gain_vs_yaw0']):+.2f}"
        )
    lines.extend(["", "## Interpretation", ""])
    task910 = agg.get("task910_ridge", {})
    winner_metrics = agg["policies"][winner]
    runtime_metrics = agg["policies"].get(runtime_winner) if runtime_winner else None
    if task910 and winner_metrics["mean_loss"] <= task910["mean_loss"]:
        lines.append("- Overall/offline winner mean loss improved over Task910.")
    else:
        lines.append("- Overall/offline winner mean loss did not improve over Task910.")
    if task910 and winner_metrics["false_correction_rate"] < task910["false_correction_rate"]:
        lines.append("- Overall/offline winner false correction decreased relative to Task910.")
    else:
        lines.append("- Overall/offline winner false correction did not decrease relative to Task910.")
    if runtime_metrics and task910:
        if runtime_metrics["mean_loss"] <= task910["mean_loss"]:
            lines.append("- Yaw0-only frame features improved mean loss over Task910.")
        else:
            lines.append("- Yaw0-only frame features did not improve mean loss over Task910.")
        if runtime_metrics["false_correction_rate"] < task910["false_correction_rate"]:
            lines.append("- Yaw0-only frame features reduced false correction relative to Task910.")
        else:
            lines.append("- Yaw0-only frame features did not reduce false correction relative to Task910.")
    lines.append("- Candidate-frame features are an offline/probe-all-yaws setting; yaw0-frame features are the more realistic controller setting.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    yaw_rows = read_csv(args.yaw_sweep_rows)
    control_summary = read_csv(args.control_file_summary)
    groups = build_groups(yaw_rows)
    summary = build_summary(control_summary)
    source_ids = sorted(set(groups) & set(summary))
    args.output_root.mkdir(parents=True, exist_ok=True)

    frame_features = load_or_build_frame_features(args, yaw_rows)
    source_ids = [
        source_id
        for source_id in source_ids
        if (source_id, 0.0) in frame_features
        and all((source_id, float(yaw)) in frame_features for yaw in groups[source_id])
    ]

    holdout_takes = parse_int_list(args.holdout_takes)
    lambdas = parse_float_list(args.ridge_lambdas)
    movement_costs = parse_float_list(args.movement_costs)
    gain_thresholds = parse_float_list(args.gain_thresholds)
    margin_thresholds = parse_float_list(args.margin_thresholds)
    false_penalties = parse_float_list(args.false_correction_penalties)
    yaws = sorted(next(iter(groups.values())).keys())

    fold_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    fixed_rows: List[Dict[str, object]] = []
    variants = [
        ("task910_like_rerun", False, False),
        ("yaw0_frame_scorer", True, False),
        ("candidate_frame_scorer", True, True),
    ]

    for holdout_take in holdout_takes:
        train_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) != int(holdout_take)]
        val_ids = [sid for sid in source_ids if int(float(summary[sid]["take"])) == int(holdout_take)]
        train_fixed = [fixed_yaw_metrics(groups, train_ids, yaw) for yaw in yaws]
        best_fixed = min(train_fixed, key=lambda row: (float(row["mean_loss"]), abs(float(row["yaw"]))))
        val_best_fixed = fixed_yaw_metrics(groups, val_ids, float(best_fixed["yaw"]))
        fixed_rows.append(
            {
                "holdout_take": int(holdout_take),
                "train_best_fixed_yaw": best_fixed["yaw"],
                "val_best_fixed_loss": val_best_fixed["mean_loss"],
            }
        )

        for policy_name, use_frame, use_candidate in variants:
            if not use_frame:
                # Keep a local rerun baseline with the original Task910 feature function.
                # This catches accidental split/config drift in this script.
                x_train = []
                y_train = []
                best = None
                fallback = None
                for movement_cost in movement_costs:
                    x_train = []
                    y_train = []
                    for source_id in train_ids:
                        group = groups[source_id]
                        for yaw, row in sorted(group.items()):
                            x_train.append(group_action_features(group, yaw))
                            y_train.append(fnum(row["control_loss"]) + float(movement_cost) * abs(float(yaw)) / 90.0)
                    x_arr = np.vstack(x_train)
                    y_arr = np.asarray(y_train, dtype=np.float64)
                    for lam in lambdas:
                        model = fit_ridge(x_arr, y_arr, float(lam))
                        for gain_th in gain_thresholds:
                            for margin_th in margin_thresholds:
                                for false_penalty in false_penalties:
                                    from train_task910_conservative_yaw_selector import choose_by_scorer

                                    metrics, _ = evaluate_policy(
                                        groups,
                                        summary,
                                        train_ids,
                                        lambda group, _summary_row, m=model, g=gain_th, mm=margin_th: choose_by_scorer(
                                            m, group, g, mm
                                        ),
                                        policy_name,
                                    )
                                    objective = float(metrics["mean_loss"]) + float(false_penalty) * float(
                                        metrics["false_correction_rate"]
                                    )
                                    candidate = (
                                        objective,
                                        -float(metrics["gain_vs_yaw0"]),
                                        float(metrics["false_correction_rate"]),
                                        {
                                            "lambda": float(lam),
                                            "movement_cost": float(movement_cost),
                                            "gain_threshold": float(gain_th),
                                            "margin_threshold": float(margin_th),
                                            "false_correction_penalty": float(false_penalty),
                                            "train_objective": float(objective),
                                            "train_metrics": metrics,
                                        },
                                        model,
                                    )
                                    if fallback is None or candidate[:3] < fallback[:3]:
                                        fallback = candidate
                                    if float(metrics["intervention_rate"]) < float(args.min_train_intervention_rate):
                                        continue
                                    if best is None or candidate[:3] < best[:3]:
                                        best = candidate
                chosen = best or fallback
                assert chosen is not None
                model = chosen[4]
                config = chosen[3]
                from train_task910_conservative_yaw_selector import choose_by_scorer

                chooser = lambda group, _summary_row, m=model, c=config: choose_by_scorer(
                    m, group, c["gain_threshold"], c["margin_threshold"]
                )
            else:
                model, config = tune_frame_scorer(
                    groups,
                    summary,
                    train_ids,
                    frame_features,
                    lambdas,
                    movement_costs,
                    gain_thresholds,
                    margin_thresholds,
                    false_penalties,
                    float(args.min_train_intervention_rate),
                    bool(use_candidate),
                    policy_name,
                )
                chooser = lambda group, _summary_row, m=model, c=config, uc=use_candidate: choose_by_frame_scorer(
                    m,
                    group,
                    frame_features,
                    c["gain_threshold"],
                    c["margin_threshold"],
                    uc,
                )

            metrics, rows = evaluate_policy(groups, summary, val_ids, chooser, policy_name)
            for row in rows:
                row["holdout_take"] = int(holdout_take)
                prediction_rows.append(row)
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
                    "val_selected_yaw_counts": json.dumps(metrics["selected_yaw_counts"], sort_keys=True),
                    "train_best_fixed_yaw": best_fixed["yaw"],
                    "val_best_fixed_loss": val_best_fixed["mean_loss"],
                }
            )

    policies = {
        policy: aggregate_policy_rows(prediction_rows, policy)
        for policy in sorted(set(row["policy"] for row in prediction_rows))
    }
    winner_policy = min(
        policies,
        key=lambda name: (
            float(policies[name]["mean_loss"]),
            float(policies[name]["false_correction_rate"]),
        ),
    )
    runtime_policy_names = [name for name in policies if name not in ("candidate_frame_scorer", "task910_like_rerun")]
    runtime_winner_policy = min(
        runtime_policy_names,
        key=lambda name: (
            float(policies[name]["mean_loss"]),
            float(policies[name]["false_correction_rate"]),
        ),
    )
    yaw0_mean = policies[winner_policy]["mean_yaw0_loss"]
    heuristic_mean = policies[winner_policy]["mean_heuristic_loss"]
    oracle_mean = policies[winner_policy]["mean_oracle_loss"]
    train_best_fixed_mean = float(np.mean([float(row["val_best_fixed_loss"]) for row in fixed_rows]))
    task910_metrics = read_task910_metrics(args.task910_predictions)
    task911_metrics = read_task911_metrics(args.task911_summary)
    summary_obj = {
        "config": {
            "yaw_sweep_rows": args.yaw_sweep_rows,
            "control_file_summary": args.control_file_summary,
            "prepared_manifest": args.prepared_manifest,
            "feature_dir": args.feature_dir,
            "output_root": args.output_root,
            "frame_feature_columns": FRAME_FEATURE_COLUMNS,
            "holdout_takes": holdout_takes,
            "ridge_lambdas": lambdas,
            "movement_costs": movement_costs,
            "gain_thresholds": gain_thresholds,
            "margin_thresholds": margin_thresholds,
            "false_correction_penalties": false_penalties,
            "state_uses_ground_truth_angle": False,
            "candidate_frame_scorer_requires_probe_all_yaws": True,
        },
        "aggregate": {
            "n_files": len(source_ids),
            "yaw0_mean_loss": yaw0_mean,
            "heuristic_mean_loss": heuristic_mean,
            "oracle_mean_loss": oracle_mean,
            "train_best_fixed_mean_loss": train_best_fixed_mean,
            "task910_ridge": task910_metrics,
            "task911_policies": task911_metrics,
            "policies": policies,
        },
        "winner_policy": winner_policy,
        "runtime_winner_policy": runtime_winner_policy,
        "outputs": {
            "summary_json": args.output_root / "task912_summary.json",
            "fold_summary_csv": args.output_root / "task912_fold_summary.csv",
            "file_predictions_csv": args.output_root / "task912_file_predictions.csv",
            "false_corrections_csv": args.output_root / "task912_false_corrections.csv",
            "frame_features_csv": args.output_root / "task912_frame_features.csv",
            "report": args.output_root / args.report_name,
        },
    }

    false_rows = false_correction_table(prediction_rows, winner_policy)
    write_csv(args.output_root / "task912_fold_summary.csv", fold_rows)
    write_csv(args.output_root / "task912_file_predictions.csv", prediction_rows)
    write_csv(args.output_root / "task912_false_corrections.csv", false_rows)
    with (args.output_root / "task912_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary_obj), f, indent=2, ensure_ascii=False)
    markdown_report(summary_obj, false_rows, args.output_root / args.report_name)
    print(json.dumps(json_safe(summary_obj["aggregate"]), indent=2, ensure_ascii=False))
    print(f"winner_policy={winner_policy}")
    print(f"summary: {args.output_root / 'task912_summary.json'}")
    print(f"report:  {args.output_root / args.report_name}")


if __name__ == "__main__":
    main()
