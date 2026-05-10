#!/usr/bin/env python3
"""Evaluate offline FOA yaw input control on the 4:30 physical dataset.

This is the first L2 input-control evaluator for the local physical setup.
It keeps the learned local SELD evaluator frozen, applies virtual FOA yaw
rotations to each recording, and compares:

  - fixed yaw0
  - fixed yaw candidates
  - hindsight oracle yaw
  - a simple centering heuristic based on the yaw0 prediction

The evaluator uses leave-one-take-out models:
  - SED gate: task907_430_sed_holdout_take{take}/model.pt
  - DOA head: task906_430_with_task907sed_holdout_take{take}/doa_model.pt

Overlap/moving scenes are included as stress tests, but the compact two-stage
local model is still a single active class/frame model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_task903_two_stage_dropin import (  # noqa: E402
    CHANNEL_ORDERS,
    aggregate_feature_frames,
    append_class_onehot,
    audio_to_float,
    circular_mean_deg,
    extract_features,
    float_to_int16,
    load_doa_model,
    load_sed_gate,
    predict_doa,
    predict_sed,
    resample_audio,
    rotate_wxyz_yaw,
    unit_to_angle_deg,
    wrap_deg,
)
from train_task903_local_sed_gate import DCASE_TO_LOCAL_CLASS, LOCAL_CLASS_NAMES  # noqa: E402


LOCAL_TO_LABEL = {
    1: "male_speech",
    2: "bell",
    3: "knock",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/430_physical_experiment/eval_scene_manifest.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_908/430_yaw_control_eval",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=ROOT / "today_offline_20260429/work/430_yaw_control_eval",
    )
    parser.add_argument(
        "--sed-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_907/430_sed_gate",
    )
    parser.add_argument(
        "--doa-root",
        type=Path,
        default=ROOT / "physical_seld_results_runs_907/430_task906_with_task907_sed",
    )
    parser.add_argument(
        "--source-wts",
        type=Path,
        default=ROOT / "physical_seld_results_cache_adaptive/seld_feat_label/foa_wts",
    )
    parser.add_argument("--channel-order", choices=sorted(CHANNEL_ORDERS), default="ambix")
    parser.add_argument("--target-sample-rate", type=int, default=24000)
    parser.add_argument(
        "--rotation-sign",
        type=float,
        default=1.0,
        help="Apply rotate_wxyz_yaw(audio, rotation_sign * yaw). Labels still use +yaw.",
    )
    parser.add_argument(
        "--yaw-candidates",
        default="-90,-60,-30,0,30,60,90",
        help="Comma-separated virtual yaw candidates in degrees.",
    )
    parser.add_argument(
        "--eval-takes",
        default="1,2,3",
        help="Comma-separated takes to evaluate. Empty string evaluates all rows with available models.",
    )
    parser.add_argument(
        "--scenario-filter",
        default="all",
        choices=["all", "static_single", "static_overlap", "moving_single"],
    )
    parser.add_argument("--min-sed-score", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--miss-penalty-deg", type=float, default=60.0)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def parse_csv_list(text: str) -> List[float]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    return vals


def parse_take_set(text: str) -> Optional[set[int]]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(int(float(token)))
    return set(vals) if vals else None


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def source_id_from_file_id(file_id: str) -> str:
    return file_id[:-7] if file_id.endswith("_vyaw+0") else file_id


def model_paths_for_take(args: argparse.Namespace, take: int) -> Tuple[Path, Path]:
    sed = args.sed_root / f"task907_430_sed_holdout_take{take}" / "model.pt"
    doa = args.doa_root / f"task906_430_with_task907sed_holdout_take{take}" / "doa_model.pt"
    return sed, doa


def filter_rows(args: argparse.Namespace) -> List[Dict[str, str]]:
    rows = read_manifest(args.manifest)
    take_set = parse_take_set(args.eval_takes)
    filtered = []
    skipped = Counter()
    for row in rows:
        if args.scenario_filter != "all" and row.get("scenario_type") != args.scenario_filter:
            skipped["scenario_filter"] += 1
            continue
        take = int(float(row.get("take", 1)))
        if take_set is not None and take not in take_set:
            skipped["take_filter"] += 1
            continue
        sed, doa = model_paths_for_take(args, take)
        if not sed.exists() or not doa.exists():
            skipped["missing_model"] += 1
            continue
        filtered.append(row)
    if not filtered:
        raise RuntimeError(f"No rows left after filtering. skipped={dict(skipped)}")
    print(json.dumps({"selected_rows": len(filtered), "skipped": dict(skipped)}, indent=2))
    return filtered


def prepare_rotated_dataset(
    args: argparse.Namespace,
    rows: List[Dict[str, str]],
    yaw_candidates: Sequence[float],
) -> Tuple[Path, Path, List[Dict[str, object]]]:
    dataset_root = args.work_root / "dataset"
    audio_dir = dataset_root / "foa_eval" / "yaw_control"
    cache_root = args.work_root / "cache" / "seld_feat_label"
    if args.clean:
        shutil.rmtree(args.work_root, ignore_errors=True)
        shutil.rmtree(args.output_root, ignore_errors=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    prepared_rows: List[Dict[str, object]] = []
    channel_order = CHANNEL_ORDERS[args.channel_order]
    for row in rows:
        wav_path = Path(row["source_wav"])
        sample_rate, audio = wavfile.read(str(wav_path))
        if getattr(audio, "ndim", 0) != 2 or int(audio.shape[1]) < 4:
            raise ValueError(f"{wav_path} is not 4-channel FOA audio: {getattr(audio, 'shape', None)}")
        audio_wxyz = audio_to_float(audio[:, channel_order])
        audio_wxyz = resample_audio(audio_wxyz, int(sample_rate), int(args.target_sample_rate))
        source_id = source_id_from_file_id(row["file_id"])
        for yaw in yaw_candidates:
            yaw_int = int(round(float(yaw)))
            file_id = f"{source_id}_ctrl_yaw{yaw_int:+d}"
            out_wav = audio_dir / f"{file_id}.wav"
            wavfile.write(
                str(out_wav),
                int(args.target_sample_rate),
                float_to_int16(rotate_wxyz_yaw(audio_wxyz, float(args.rotation_sign) * float(yaw))),
            )
            prepared_rows.append(
                {
                    **row,
                    "source_id": source_id,
                    "prepared_file_id": file_id,
                    "prepared_wav": str(out_wav),
                    "virtual_yaw_deg": float(yaw),
                    "rotation_sign": float(args.rotation_sign),
                    "take": int(float(row.get("take", 1))),
                    "duration_sec": round(float(audio_wxyz.shape[0]) / float(args.target_sample_rate), 4),
                }
            )

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "prepared_yaw_manifest.csv", prepared_rows)
    return dataset_root, cache_root, prepared_rows


def load_ground_truth(metadata_csv: Path, num_frames: int, yaw_deg: float) -> Tuple[List[Dict[str, object]], np.ndarray]:
    events: List[Dict[str, object]] = []
    active_by_class = np.zeros((num_frames, len(LOCAL_CLASS_NAMES)), dtype=bool)
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            if not (0 <= frame < num_frames):
                continue
            dcase_class = int(float(row[1]))
            local_class = DCASE_TO_LOCAL_CLASS.get(dcase_class)
            if local_class is None:
                continue
            target_azimuth = wrap_deg(float(row[3]) + float(yaw_deg))
            active_by_class[frame, int(local_class)] = True
            events.append(
                {
                    "frame": int(frame),
                    "local_class": int(local_class),
                    "target_azimuth_deg": float(target_azimuth),
                }
            )
    return events, active_by_class


def summarize_class_metrics(tp: Counter, fp: Counter, fn: Counter) -> Dict[str, object]:
    per_class = {}
    f1s = []
    for cls in [1, 2, 3]:
        t = int(tp[cls])
        f_p = int(fp[cls])
        f_n = int(fn[cls])
        precision = t / (t + f_p) if t + f_p else 0.0
        recall = t / (t + f_n) if t + f_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[LOCAL_TO_LABEL[cls]] = {
            "tp": t,
            "fp": f_p,
            "fn": f_n,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "macro_active_f1": float(np.mean(f1s)),
        "per_class": per_class,
    }


def evaluate_prediction(
    gt_events: List[Dict[str, object]],
    active_by_class: np.ndarray,
    sed_pred: np.ndarray,
    sed_probs: np.ndarray,
    pred_az: np.ndarray,
    min_sed_score: float,
    miss_penalty_deg: float,
) -> Dict[str, object]:
    pred = sed_pred.astype(np.int64).copy()
    for cls in [1, 2, 3]:
        low = (pred == cls) & (sed_probs[:, cls] < float(min_sed_score))
        pred[low] = 0

    tp = Counter()
    fp = Counter()
    fn = Counter()
    errors = []
    matched_frames = set()
    gt_by_frame_class: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for event in gt_events:
        gt_by_frame_class[(int(event["frame"]), int(event["local_class"]))].append(float(event["target_azimuth_deg"]))

    for event in gt_events:
        frame = int(event["frame"])
        cls = int(event["local_class"])
        if pred[frame] == cls:
            tp[cls] += 1
            matched_frames.add(frame)
            errors.append(abs(wrap_deg(float(pred_az[frame]) - float(event["target_azimuth_deg"]))))
        else:
            fn[cls] += 1

    for frame, cls in enumerate(pred.tolist()):
        if cls <= 0:
            continue
        if not active_by_class[frame, cls]:
            fp[cls] += 1

    metrics = summarize_class_metrics(tp, fp, fn)
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    active_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    doa_mae = float(np.mean(errors)) if errors else None
    doa_median = float(np.median(errors)) if errors else None
    doa_for_loss = doa_mae if doa_mae is not None else 90.0
    control_loss = float(doa_for_loss + float(miss_penalty_deg) * (1.0 - active_f1))

    active_pred_az = [float(pred_az[i]) for i, cls in enumerate(pred.tolist()) if cls > 0]
    metrics.update(
        {
            "gt_event_count": int(len(gt_events)),
            "pred_active_count": int((pred > 0).sum()),
            "tp_events": int(total_tp),
            "fp_events": int(total_fp),
            "fn_events": int(total_fn),
            "active_precision": float(precision),
            "active_recall": float(recall),
            "active_f1": float(active_f1),
            "doa_mae_on_tp": doa_mae,
            "doa_median_on_tp": doa_median,
            "control_loss": control_loss,
            "mean_predicted_azimuth_deg": circular_mean_deg(active_pred_az),
            "matched_frame_count": int(len(matched_frames)),
        }
    )
    return metrics


def load_models_for_takes(args: argparse.Namespace, takes: Iterable[int], device: torch.device):
    models = {}
    for take in sorted(set(int(t) for t in takes)):
        sed_path, doa_path = model_paths_for_take(args, take)
        sed_model, sed_ckpt = load_sed_gate(sed_path, device)
        doa_model, doa_ckpt = load_doa_model(doa_path, device)
        models[take] = {
            "sed_path": str(sed_path),
            "doa_path": str(doa_path),
            "sed_model": sed_model,
            "sed_ckpt": sed_ckpt,
            "doa_model": doa_model,
            "doa_ckpt": doa_ckpt,
        }
    return models


def run_eval(args: argparse.Namespace, feat_dir: Path, prepared_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model_by_take = load_models_for_takes(args, [int(row["take"]) for row in prepared_rows], device)
    row_by_file_id = {str(row["prepared_file_id"]): row for row in prepared_rows}
    result_rows: List[Dict[str, object]] = []

    for feat_path in sorted(feat_dir.glob("*.npy")):
        file_id = feat_path.stem
        row = row_by_file_id[file_id]
        take = int(row["take"])
        model_pack = model_by_take[take]
        feat = np.load(feat_path)
        nb_label_frames = int(feat.shape[0] // 5)
        x = aggregate_feature_frames(feat, nb_label_frames, group=5)
        sed_pred, sed_probs = predict_sed(
            model_pack["sed_model"],
            model_pack["sed_ckpt"],
            x,
            device,
            args.batch_size,
        )
        doa_ckpt = model_pack["doa_ckpt"]
        x_doa = ((x - doa_ckpt["mean"]) / doa_ckpt["std"]).astype(np.float32)
        doa_input = append_class_onehot(x_doa, sed_pred)
        pred_az = unit_to_angle_deg(predict_doa(model_pack["doa_model"], doa_input, device, args.batch_size))
        gt_events, active_by_class = load_ground_truth(
            Path(str(row["metadata_csv"])),
            nb_label_frames,
            float(row["virtual_yaw_deg"]),
        )
        metrics = evaluate_prediction(
            gt_events,
            active_by_class,
            sed_pred,
            sed_probs,
            pred_az,
            float(args.min_sed_score),
            float(args.miss_penalty_deg),
        )
        result_rows.append(
            {
                "source_id": row["source_id"],
                "prepared_file_id": file_id,
                "source_wav": row["source_wav"],
                "scenario_type": row["scenario_type"],
                "class_slugs": row["class_slugs"],
                "take": take,
                "angle_deg": row.get("angle_deg"),
                "start_angle_deg": row.get("start_angle_deg"),
                "end_angle_deg": row.get("end_angle_deg"),
                "virtual_yaw_deg": float(row["virtual_yaw_deg"]),
                "num_label_frames": int(nb_label_frames),
                "gt_event_count": metrics["gt_event_count"],
                "pred_active_count": metrics["pred_active_count"],
                "tp_events": metrics["tp_events"],
                "fp_events": metrics["fp_events"],
                "fn_events": metrics["fn_events"],
                "active_precision": metrics["active_precision"],
                "active_recall": metrics["active_recall"],
                "active_f1": metrics["active_f1"],
                "macro_active_f1": metrics["macro_active_f1"],
                "doa_mae_on_tp": metrics["doa_mae_on_tp"],
                "doa_median_on_tp": metrics["doa_median_on_tp"],
                "control_loss": metrics["control_loss"],
                "mean_predicted_azimuth_deg": metrics["mean_predicted_azimuth_deg"],
                "sed_model": model_pack["sed_path"],
                "doa_model": model_pack["doa_path"],
            }
        )
    return result_rows


def nearest_candidate(target_yaw: float, candidates: Sequence[float]) -> float:
    return float(min(candidates, key=lambda yaw: abs(wrap_deg(float(yaw) - float(target_yaw)))))


def summarize_control(
    yaw_rows: List[Dict[str, object]],
    yaw_candidates: Sequence[float],
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    by_source: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in yaw_rows:
        by_source[str(row["source_id"])].append(row)

    file_rows = []
    for source_id, rows in sorted(by_source.items()):
        by_yaw = {int(round(float(row["virtual_yaw_deg"]))): row for row in rows}
        yaw0 = by_yaw.get(0)
        if yaw0 is None:
            continue
        oracle = min(rows, key=lambda row: float(row["control_loss"]))
        mean_pred = yaw0.get("mean_predicted_azimuth_deg")
        heuristic_yaw = 0.0
        if mean_pred not in (None, ""):
            heuristic_yaw = nearest_candidate(-float(mean_pred), yaw_candidates)
        heuristic = by_yaw.get(int(round(heuristic_yaw)), yaw0)
        file_rows.append(
            {
                "source_id": source_id,
                "source_wav": yaw0["source_wav"],
                "scenario_type": yaw0["scenario_type"],
                "class_slugs": yaw0["class_slugs"],
                "take": yaw0["take"],
                "angle_deg": yaw0["angle_deg"],
                "yaw0_loss": yaw0["control_loss"],
                "yaw0_active_f1": yaw0["active_f1"],
                "yaw0_doa_mae_on_tp": yaw0["doa_mae_on_tp"],
                "yaw0_mean_predicted_azimuth_deg": yaw0["mean_predicted_azimuth_deg"],
                "oracle_yaw_deg": oracle["virtual_yaw_deg"],
                "oracle_loss": oracle["control_loss"],
                "oracle_gain": float(yaw0["control_loss"]) - float(oracle["control_loss"]),
                "oracle_active_f1": oracle["active_f1"],
                "oracle_doa_mae_on_tp": oracle["doa_mae_on_tp"],
                "heuristic_yaw_deg": heuristic["virtual_yaw_deg"],
                "heuristic_loss": heuristic["control_loss"],
                "heuristic_gain": float(yaw0["control_loss"]) - float(heuristic["control_loss"]),
                "heuristic_active_f1": heuristic["active_f1"],
                "heuristic_doa_mae_on_tp": heuristic["doa_mae_on_tp"],
            }
        )

    def mean(values: Iterable[object]) -> Optional[float]:
        vals = [float(v) for v in values if v not in (None, "")]
        return float(np.mean(vals)) if vals else None

    fixed_yaw_summary = []
    for yaw in sorted(set(float(row["virtual_yaw_deg"]) for row in yaw_rows)):
        rows = [row for row in yaw_rows if float(row["virtual_yaw_deg"]) == yaw]
        fixed_yaw_summary.append(
            {
                "yaw_deg": yaw,
                "n_files": len(rows),
                "mean_control_loss": mean(row["control_loss"] for row in rows),
                "mean_active_f1": mean(row["active_f1"] for row in rows),
                "mean_doa_mae_on_tp": mean(row["doa_mae_on_tp"] for row in rows),
            }
        )

    scenario_summary = []
    for scenario in sorted(set(row["scenario_type"] for row in file_rows)):
        rows = [row for row in file_rows if row["scenario_type"] == scenario]
        scenario_summary.append(
            {
                "scenario_type": scenario,
                "n_files": len(rows),
                "mean_yaw0_loss": mean(row["yaw0_loss"] for row in rows),
                "mean_oracle_loss": mean(row["oracle_loss"] for row in rows),
                "mean_oracle_gain": mean(row["oracle_gain"] for row in rows),
                "mean_heuristic_loss": mean(row["heuristic_loss"] for row in rows),
                "mean_heuristic_gain": mean(row["heuristic_gain"] for row in rows),
                "oracle_improved_rate": mean(float(row["oracle_gain"]) > 0 for row in rows),
                "heuristic_improved_rate": mean(float(row["heuristic_gain"]) > 0 for row in rows),
            }
        )

    summary = {
        "n_source_files": len(file_rows),
        "n_yaw_rows": len(yaw_rows),
        "policy_summary": {
            "mean_yaw0_loss": mean(row["yaw0_loss"] for row in file_rows),
            "mean_oracle_loss": mean(row["oracle_loss"] for row in file_rows),
            "mean_oracle_gain": mean(row["oracle_gain"] for row in file_rows),
            "mean_heuristic_loss": mean(row["heuristic_loss"] for row in file_rows),
            "mean_heuristic_gain": mean(row["heuristic_gain"] for row in file_rows),
            "oracle_improved_rate": mean(float(row["oracle_gain"]) > 0 for row in file_rows),
            "heuristic_improved_rate": mean(float(row["heuristic_gain"]) > 0 for row in file_rows),
        },
        "fixed_yaw_summary": fixed_yaw_summary,
        "scenario_summary": scenario_summary,
    }
    return file_rows, summary


def main() -> None:
    args = parse_args()
    yaw_candidates = parse_csv_list(args.yaw_candidates)
    if 0.0 not in yaw_candidates:
        yaw_candidates = [0.0] + yaw_candidates
    rows = filter_rows(args)
    dataset_root, cache_root, prepared_rows = prepare_rotated_dataset(args, rows, yaw_candidates)
    feat_dir = extract_features(dataset_root, cache_root, args.source_wts)
    yaw_rows = run_eval(args, feat_dir, prepared_rows)
    file_rows, summary = summarize_control(yaw_rows, yaw_candidates)

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_root / "yaw_sweep_rows.csv", yaw_rows)
    write_csv(args.output_root / "control_file_summary.csv", file_rows)
    summary.update(
        {
            "config": json_safe(vars(args)),
            "yaw_candidates": [float(x) for x in yaw_candidates],
            "outputs": {
                "yaw_sweep_rows": str(args.output_root / "yaw_sweep_rows.csv"),
                "control_file_summary": str(args.output_root / "control_file_summary.csv"),
                "prepared_yaw_manifest": str(args.output_root / "prepared_yaw_manifest.csv"),
            },
            "notes": [
                "control_loss = DOA_MAE_on_true-positive_events + miss_penalty_deg * (1 - active_F1). Lower is better.",
                "oracle chooses the best virtual yaw per file using ground-truth labels.",
                "heuristic chooses the yaw candidate closest to centering the yaw0 mean predicted azimuth.",
                "Overlap scenes are stress tests because the current local two-stage model predicts one active class per frame.",
            ],
        }
    )
    (args.output_root / "yaw_control_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(summary["policy_summary"]), indent=2, ensure_ascii=False))
    print(f"summary: {args.output_root / 'yaw_control_summary.json'}")


if __name__ == "__main__":
    main()
