#!/usr/bin/env python3
"""Train a 4:30-domain local SED gate with take-level holdout.

The previous task903 SED gate was trained on an earlier physical mini dataset.
It can detect some local events, but the 4:30 recordings have different levels,
noise, and event shapes.  This task keeps the same compact SED architecture and
feature representation, but re-trains the gate on the 4:30 static-single files.

Only static-single files are used for training/validation.  Overlap and moving
scenes remain held out as stress/eval material.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from train_task903_local_sed_gate import (
    DCASE_TO_LOCAL_CLASS,
    LOCAL_CLASS_NAMES,
    SedGate,
    aggregate_feature_frames,
    class_counts,
    compute_metrics,
    json_safe,
    predict,
    write_predictions,
)
from train_task904_results3_doa_calibrated import parse_take_list, read_manifest


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "today_offline_20260429/metadata/430_physical_experiment/static_single_train_manifest.csv",
    )
    parser.add_argument(
        "--feat-dir",
        type=Path,
        default=root / "today_offline_20260429/work/430_static_single_task903_eval/cache/seld_feat_label/foa_eval_norm",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "physical_seld_results_runs_907/430_sed_gate",
    )
    parser.add_argument("--job-id", default="task907_430_sed_holdout_take3")
    parser.add_argument("--train-takes", default="1,2")
    parser.add_argument("--val-takes", default="3")
    parser.add_argument("--feature-group", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=907)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--sample-bg-ratio",
        type=float,
        default=1.25,
        help="Weighted-sampler epoch size as active_frames * (1 + ratio).",
    )
    parser.add_argument(
        "--knock-weight-mult",
        type=float,
        default=1.35,
        help="Extra loss weight for knock, which was the weakest class in task906.",
    )
    return parser.parse_args()


class SplitData:
    def __init__(self, x: np.ndarray, y: np.ndarray, file_ids: List[str], frame_indices: np.ndarray):
        self.x = x
        self.y = y
        self.file_ids = file_ids
        self.frame_indices = frame_indices


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_frame_labels(metadata_csv: Path, num_frames: int) -> np.ndarray:
    labels = np.zeros(num_frames, dtype=np.int64)
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            dcase_class = int(float(row[1]))
            local_class = DCASE_TO_LOCAL_CLASS.get(dcase_class)
            if local_class is not None and 0 <= frame < num_frames:
                labels[frame] = int(local_class)
    return labels


def load_split(
    rows: Iterable[Dict[str, str]],
    takes: Sequence[int],
    feat_dir: Path,
    feature_group: int,
) -> SplitData:
    take_set = {int(t) for t in takes}
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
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
            raise FileNotFoundError(f"Missing feature for {file_id}: {feature_path}")
        feature = np.load(feature_path)
        num_frames = int(feature.shape[0] // feature_group)
        x = aggregate_feature_frames(feature, num_frames, group=feature_group)
        y = load_frame_labels(Path(row["metadata_csv"]), x.shape[0])
        xs.append(x)
        ys.append(y)
        file_ids.extend([file_id] * x.shape[0])
        frame_indices.append(np.arange(x.shape[0], dtype=np.int64))

    if not xs:
        raise RuntimeError(f"No static-single files found for takes={sorted(take_set)}")

    return SplitData(
        x=np.concatenate(xs, axis=0).astype(np.float32),
        y=np.concatenate(ys, axis=0).astype(np.int64),
        file_ids=file_ids,
        frame_indices=np.concatenate(frame_indices, axis=0),
    )


def standardize(train: SplitData, val: SplitData) -> Tuple[SplitData, SplitData, np.ndarray, np.ndarray]:
    # Use all frames so the gate sees the true background distribution.
    mean = train.x.mean(axis=0, keepdims=True)
    std = np.maximum(train.x.std(axis=0, keepdims=True), 1e-5)
    train.x = ((train.x - mean) / std).astype(np.float32)
    val.x = ((val.x - mean) / std).astype(np.float32)
    return train, val, mean.astype(np.float32), std.astype(np.float32)


def build_sampler(y: np.ndarray, sample_bg_ratio: float) -> WeightedRandomSampler:
    counts = np.bincount(y, minlength=len(LOCAL_CLASS_NAMES)).astype(np.float64)
    active_count = max(1.0, float(len(y) - counts[0]))
    num_samples = int(active_count * (1.0 + sample_bg_ratio))
    weights_per_class = 1.0 / np.maximum(counts, 1.0)
    sample_weights = weights_per_class[y]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=max(num_samples, len(LOCAL_CLASS_NAMES) * 128),
        replacement=True,
    )


def class_weight_tensor(y: np.ndarray, knock_weight_mult: float, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(LOCAL_CLASS_NAMES)).astype(np.float32)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    weights[3] *= float(knock_weight_mult)
    weights = weights / weights.mean()
    return torch.from_numpy(weights.astype(np.float32)).to(device)


def active_macro_without_background(metrics: Dict[str, object]) -> float:
    return float(metrics["macro_active_f1"])


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    rows = read_manifest(args.manifest)
    train_takes = parse_take_list(args.train_takes)
    val_takes = parse_take_list(args.val_takes)
    overlap = set(train_takes) & set(val_takes)
    if overlap:
        raise ValueError(f"train/val takes must be disjoint; overlap={sorted(overlap)}")

    train = load_split(rows, train_takes, args.feat_dir, args.feature_group)
    val = load_split(rows, val_takes, args.feat_dir, args.feature_group)
    train, val, mean, std = standardize(train, val)

    out_dir = args.output_root / args.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    print(f"device={device}")
    print(f"train_takes={train_takes} frames={len(train.y)} counts={class_counts(train.y)}")
    print(f"val_takes={val_takes} frames={len(val.y)} counts={class_counts(val.y)}")

    train_ds = TensorDataset(torch.from_numpy(train.x), torch.from_numpy(train.y))
    sampler = build_sampler(train.y, args.sample_bg_ratio)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)

    model = SedGate(train.x.shape[1], args.hidden_dim, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(train.y, args.knock_weight_mult, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = -1.0
    best_epoch = -1
    stale = 0
    history = []
    model_path = out_dir / "model.pt"

    for epoch in range(int(args.epochs)):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_pred, val_prob = predict(model, val.x, device, args.batch_size)
        metrics = compute_metrics(val.y, val_pred)
        metric = active_macro_without_background(metrics)
        row = {
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)),
            **metrics,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} loss={row['train_loss']:.4f} "
            f"macro_active_f1={metric:.3f} "
            f"male={metrics['per_class']['male_speech']['f1']:.3f} "
            f"bell={metrics['per_class']['bell']['f1']:.3f} "
            f"knock={metrics['per_class']['knock']['f1']:.3f}"
        )
        if metric > best_metric:
            best_metric = metric
            best_epoch = int(epoch)
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": int(train.x.shape[1]),
                    "hidden_dim": int(args.hidden_dim),
                    "dropout": float(args.dropout),
                    "mean": mean,
                    "std": std,
                    "local_class_names": LOCAL_CLASS_NAMES,
                    "calibration_source": "4:30 physical static-single SED gate",
                    "train_takes": train_takes,
                    "val_takes": val_takes,
                    "feature_group": int(args.feature_group),
                    "args": json_safe(vars(args)),
                    "history_best": row,
                },
                model_path,
            )
        else:
            stale += 1
            if stale >= int(args.patience):
                print(f"early_stop epoch={epoch} best_epoch={best_epoch} best_macro_active_f1={best_metric:.3f}")
                break

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    val_pred, val_prob = predict(model, val.x, device, args.batch_size)
    final_metrics = compute_metrics(val.y, val_pred)
    final_metrics.update(
        {
            "best_epoch": best_epoch,
            "best_macro_active_f1": best_metric,
            "train_counts": class_counts(train.y),
            "val_counts": class_counts(val.y),
            "config": json_safe(vars(args)),
            "outputs": {
                "model": str(model_path),
                "history": str(out_dir / "history.json"),
                "val_frame_predictions": str(out_dir / "val_frame_predictions.csv"),
            },
        }
    )

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(final_metrics), f, indent=2, ensure_ascii=False)
    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(history), f, indent=2, ensure_ascii=False)
    write_predictions(out_dir / "val_frame_predictions.csv", val, val_pred, val_prob)
    print("saved", model_path)
    print(json.dumps(json_safe(final_metrics), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
