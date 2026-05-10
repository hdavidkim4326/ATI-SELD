#!/usr/bin/env python3
"""Train a small local SED gate for the physical FOA mini dataset.

This is intentionally separate from the frozen/DCASE SELD head.  The local
recordings are tiny, but the three local sound classes are acoustically
distinct.  A compact SED gate is therefore a better first diagnostic than
forcing the full 13-class multi-ACCDOA head to relearn sparse local events.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


LOCAL_CLASS_TO_DCASE = {
    0: -1,   # background
    1: 1,    # Male speech
    2: 11,   # Bell
    3: 12,   # Knock
}
DCASE_TO_LOCAL_CLASS = {v: k for k, v in LOCAL_CLASS_TO_DCASE.items() if v >= 0}
LOCAL_CLASS_NAMES = {
    0: "background",
    1: "male_speech",
    2: "bell",
    3: "knock",
}


@dataclass
class SplitData:
    x: np.ndarray
    y: np.ndarray
    file_ids: List[str]
    frame_indices: np.ndarray


class SedGate(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_dataset = root / "physical_seld_results_2024"
    default_cache = root / "physical_seld_results_cache_adaptive" / "seld_feat_label"
    default_out = root / "physical_seld_results_runs_903" / "local_sed_gate"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=default_dataset)
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument("--output-root", type=Path, default=default_out)
    parser.add_argument("--job-id", default="task903_local_sed_gate")
    parser.add_argument("--train-fold", default="3")
    parser.add_argument("--val-fold", default="4")
    parser.add_argument("--feature-group", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=903)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--sample-bg-ratio",
        type=float,
        default=2.0,
        help="Weighted-sampler epoch size as active_frames * (1 + ratio).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_frame_labels(metadata_csv: Path, num_frames: int) -> np.ndarray:
    labels = np.zeros(num_frames, dtype=np.int64)
    with metadata_csv.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            dcase_class = int(float(row[1]))
            local_class = DCASE_TO_LOCAL_CLASS.get(dcase_class)
            if local_class is not None and 0 <= frame < num_frames:
                labels[frame] = local_class
    return labels


def aggregate_feature_frames(feature: np.ndarray, num_label_frames: int, group: int) -> np.ndarray:
    usable_frames = min(num_label_frames, feature.shape[0] // group)
    trimmed = feature[: usable_frames * group].reshape(usable_frames, group, feature.shape[1])
    mean = trimmed.mean(axis=1)
    std = trimmed.std(axis=1)
    peak = np.max(np.abs(trimmed), axis=1)
    return np.concatenate([mean, std, peak], axis=1).astype(np.float32)


def load_split(rows: Iterable[Dict[str, str]], fold: str, cache_root: Path, feature_group: int) -> SplitData:
    feat_dir = cache_root / "foa_dev_norm"
    label_dir = cache_root / "foa_dev_adpit_label"
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    file_ids: List[str] = []
    frame_indices: List[np.ndarray] = []

    for row in rows:
        if row["fold"] != fold:
            continue
        file_id = row["file_id"]
        feat_path = feat_dir / f"{file_id}.npy"
        label_path = label_dir / f"{file_id}.npy"
        metadata_path = Path(row["metadata_csv"])
        feature = np.load(feat_path)
        label_ref = np.load(label_path)
        x = aggregate_feature_frames(feature, int(label_ref.shape[0]), group=feature_group)
        y = load_frame_labels(metadata_path, x.shape[0])
        xs.append(x)
        ys.append(y)
        file_ids.extend([file_id] * x.shape[0])
        frame_indices.append(np.arange(x.shape[0], dtype=np.int64))

    if not xs:
        raise RuntimeError(f"No files found for fold {fold}")

    return SplitData(
        x=np.concatenate(xs, axis=0),
        y=np.concatenate(ys, axis=0),
        file_ids=file_ids,
        frame_indices=np.concatenate(frame_indices, axis=0),
    )


def standardize(train: SplitData, val: SplitData) -> Tuple[SplitData, SplitData, np.ndarray, np.ndarray]:
    mean = train.x.mean(axis=0, keepdims=True)
    std = train.x.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-5)
    train.x = ((train.x - mean) / std).astype(np.float32)
    val.x = ((val.x - mean) / std).astype(np.float32)
    return train, val, mean.astype(np.float32), std.astype(np.float32)


def class_counts(y: np.ndarray) -> Dict[str, int]:
    return {LOCAL_CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(LOCAL_CLASS_NAMES))}


def build_sampler(y: np.ndarray, sample_bg_ratio: float) -> WeightedRandomSampler:
    counts = np.bincount(y, minlength=len(LOCAL_CLASS_NAMES)).astype(np.float64)
    active_count = max(1.0, float(len(y) - counts[0]))
    num_samples = int(active_count * (1.0 + sample_bg_ratio))
    weights_per_class = 1.0 / np.maximum(counts, 1.0)
    sample_weights = weights_per_class[y]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=max(num_samples, len(LOCAL_CLASS_NAMES) * 64),
        replacement=True,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    per_class = {}
    active_f1s = []
    for cls in range(len(LOCAL_CLASS_NAMES)):
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[LOCAL_CLASS_NAMES[cls]] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if cls != 0:
            active_f1s.append(f1)
    return {
        "macro_active_f1": float(np.mean(active_f1s)),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": per_class,
        "pred_counts": class_counts(y_pred),
        "true_counts": class_counts(y_true),
    }


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    prob = np.concatenate(probs, axis=0)
    return prob.argmax(axis=1).astype(np.int64), prob


def write_predictions(out_path: Path, split: SplitData, y_pred: np.ndarray, probs: np.ndarray) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "frame", "true_local_class", "pred_local_class", "pred_name", "score"])
        for file_id, frame, true_cls, pred_cls, prob in zip(
            split.file_ids,
            split.frame_indices,
            split.y,
            y_pred,
            probs,
        ):
            writer.writerow([
                file_id,
                int(frame),
                int(true_cls),
                int(pred_cls),
                LOCAL_CLASS_NAMES[int(pred_cls)],
                f"{float(prob[int(pred_cls)]):.6f}",
            ])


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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    manifest_path = args.dataset_root / "physical_seld_results_manifest.csv"
    rows = read_manifest(manifest_path)
    train = load_split(rows, args.train_fold, args.cache_root, args.feature_group)
    val = load_split(rows, args.val_fold, args.cache_root, args.feature_group)
    train, val, mean, std = standardize(train, val)

    out_dir = args.output_root / args.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    print(f"device={device}")
    print(f"train frames={len(train.y)} counts={class_counts(train.y)}")
    print(f"val frames={len(val.y)} counts={class_counts(val.y)}")

    train_ds = TensorDataset(torch.from_numpy(train.x), torch.from_numpy(train.y))
    sampler = build_sampler(train.y, args.sample_bg_ratio)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)

    model = SedGate(train.x.shape[1], args.hidden_dim, args.dropout).to(device)
    counts = np.bincount(train.y, minlength=len(LOCAL_CLASS_NAMES)).astype(np.float32)
    class_weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = -1.0
    best_epoch = -1
    stale_epochs = 0
    history = []
    model_path = out_dir / "model.pt"

    for epoch in range(args.epochs):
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
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(np.mean(losses))
        history.append(metrics)
        macro_f1 = metrics["macro_active_f1"]
        print(
            f"epoch={epoch:03d} loss={metrics['train_loss']:.4f} "
            f"val_macro_active_f1={macro_f1:.3f} "
            f"male={metrics['per_class']['male_speech']['f1']:.3f} "
            f"bell={metrics['per_class']['bell']['f1']:.3f} "
            f"knock={metrics['per_class']['knock']['f1']:.3f}"
        )
        if macro_f1 > best_metric:
            best_metric = macro_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": train.x.shape[1],
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "mean": mean,
                    "std": std,
                    "local_class_to_dcase": LOCAL_CLASS_TO_DCASE,
                    "local_class_names": LOCAL_CLASS_NAMES,
                    "args": vars(args),
                },
                model_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch} best_macro_active_f1={best_metric:.3f}")
                break

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    val_pred, val_prob = predict(model, val.x, device, args.batch_size)
    final_metrics = compute_metrics(val.y, val_pred)
    final_metrics.update({
        "best_epoch": best_epoch,
        "best_macro_active_f1": best_metric,
        "class_weights": class_weights.tolist(),
        "train_counts": class_counts(train.y),
        "val_counts": class_counts(val.y),
        "config": json_safe(vars(args)),
    })

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(json_safe(final_metrics), f, indent=2)
    with (out_dir / "history.json").open("w") as f:
        json.dump(json_safe(history), f, indent=2)
    write_predictions(out_dir / "val_frame_predictions.csv", val, val_pred, val_prob)

    print("saved", model_path)
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()
