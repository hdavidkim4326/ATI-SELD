#!/usr/bin/env python3
"""Train a multi-class physical-rotation DOA regressor on the 4:30 set.

This extends task905 from "male speech only" to the three local classes:
Male speech, Bell, and Knock.  The frozen task903 SED gate and feature
pipeline are reused; only the compact DOA regressor is calibrated.

Use only static-single recordings for training/validation.  Overlap and moving
recordings are intentionally kept for evaluation/diagnostics, because the
current compact regressor is a single active class/frame model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from train_task903_local_sed_gate import DCASE_TO_LOCAL_CLASS, aggregate_feature_frames
from train_task904_results3_doa_calibrated import (
    Results3Split,
    json_safe,
    parse_take_list,
    read_manifest,
    train_one_split,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root
        / "today_offline_20260429/metadata/430_physical_experiment/static_single_train_manifest.csv",
    )
    parser.add_argument(
        "--feat-dir",
        type=Path,
        default=root
        / "today_offline_20260429/work/430_static_single_task903_eval/cache/seld_feat_label/foa_eval_norm",
    )
    parser.add_argument(
        "--sed-gate-path",
        type=Path,
        default=root / "physical_seld_results_runs_903/local_sed_gate/task903_local_sed_gate_v1/model.pt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "physical_seld_results_runs_906/430_physical_multiclass_doa_calibrated",
    )
    parser.add_argument("--job-id", default="task906_430_holdout_take3")
    parser.add_argument("--train-takes", default="1,2")
    parser.add_argument("--val-takes", default="3")
    parser.add_argument("--feature-group", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=906)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_multiclass_metadata(metadata_csv: Path, num_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.zeros(num_frames, dtype=np.int64)
    az = np.full(num_frames, np.nan, dtype=np.float32)
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            dcase_class = int(float(row[1]))
            local_class = DCASE_TO_LOCAL_CLASS.get(dcase_class)
            if local_class is not None and 0 <= frame < num_frames:
                # task906 uses only static-single files, so there should be one
                # active local class per frame.
                y[frame] = int(local_class)
                az[frame] = float(row[3])
    return y, az


def load_430_split(
    rows: Iterable[Dict[str, str]],
    takes: Sequence[int],
    feat_dir: Path,
    feature_group: int,
) -> Results3Split:
    take_set = {int(t) for t in takes}
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    azs: List[np.ndarray] = []
    rotations: List[np.ndarray] = []
    split_takes: List[np.ndarray] = []
    file_ids: List[str] = []
    frame_indices: List[np.ndarray] = []

    for row in rows:
        if row.get("scenario_type") != "static_single":
            continue
        take = int(float(row["take"]))
        if take not in take_set:
            continue
        file_id = row["file_id"]
        feature_path = feat_dir / f"{file_id}.npy"
        if not feature_path.exists():
            raise FileNotFoundError(f"Missing feature file for {file_id}: {feature_path}")
        feature = np.load(feature_path)
        num_frames = int(feature.shape[0] // feature_group)
        x = aggregate_feature_frames(feature, num_frames, group=feature_group)
        y, az = load_multiclass_metadata(Path(row["metadata_csv"]), x.shape[0])
        angle = int(float(row["angle_deg"]))
        xs.append(x)
        ys.append(y)
        azs.append(az)
        file_ids.extend([file_id] * x.shape[0])
        frame_indices.append(np.arange(x.shape[0], dtype=np.int64))
        rotations.append(np.full(x.shape[0], angle, dtype=np.int64))
        split_takes.append(np.full(x.shape[0], take, dtype=np.int64))

    if not xs:
        raise RuntimeError(f"No 4:30 static-single files found for takes={sorted(take_set)}")

    return Results3Split(
        x_raw=np.concatenate(xs, axis=0).astype(np.float32),
        y_local=np.concatenate(ys, axis=0),
        azimuth_deg=np.concatenate(azs, axis=0),
        file_ids=file_ids,
        frame_indices=np.concatenate(frame_indices, axis=0),
        rotations=np.concatenate(rotations, axis=0),
        takes=np.concatenate(split_takes, axis=0),
    )


def build_uniform_angle_sampler(rotations: np.ndarray) -> WeightedRandomSampler:
    # Monkey-patched into task904's namespace when needed by train_one_split.
    counts = {}
    for rot in rotations.tolist():
        counts[int(rot)] = counts.get(int(rot), 0) + 1
    weights = np.array([1.0 / max(counts[int(rot)], 1) for rot in rotations], dtype=np.float64)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(rotations),
        replacement=True,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    rows = read_manifest(args.manifest)
    train_takes = parse_take_list(args.train_takes)
    val_takes = parse_take_list(args.val_takes)
    overlap = set(train_takes) & set(val_takes)
    if overlap:
        raise ValueError(f"train/val takes must be disjoint; overlap={sorted(overlap)}")

    out_dir = args.output_root / args.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_430_split(rows, train_takes, args.feat_dir, args.feature_group)
    val = load_430_split(rows, val_takes, args.feat_dir, args.feature_group)

    print(f"device={device}")
    print(f"train_takes={train_takes} train_files={len(set(train.file_ids))} active={int((train.y_local > 0).sum())}")
    print(f"val_takes={val_takes} val_files={len(set(val.file_ids))} active={int((val.y_local > 0).sum())}")
    metrics = train_one_split(args, train, val, device, out_dir)
    metrics["physical_rotation_dataset"] = {
        "manifest": str(args.manifest),
        "feature_dir": str(args.feat_dir),
        "angle_policy": "target azimuth = physical angle in 4:30 filename",
        "source": "today_offline_20260429/inputs/4:30 static_single files",
        "classes": "Male speech, Bell, Knock",
        "excluded_from_training": "static_overlap and moving_single files",
    }

    model_path = Path(metrics["outputs"]["doa_model"])
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu")
        checkpoint["calibration_source"] = "4:30 physical rotation static-single multi-class"
        checkpoint["physical_rotation_dataset"] = metrics["physical_rotation_dataset"]
        torch.save(checkpoint, model_path)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(metrics), f, indent=2, ensure_ascii=False)
    print(json.dumps(json_safe(metrics), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
