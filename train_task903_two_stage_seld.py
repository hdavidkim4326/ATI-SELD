#!/usr/bin/env python3
"""Two-stage local SELD for the physical FOA mini dataset.

Stage 1 uses the local SED gate trained by train_task903_local_sed_gate.py.
Stage 2 trains a compact DOA regressor on oracle-active frames, then attaches
azimuth estimates to the SED gate's predicted active frame/class output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from train_task903_local_sed_gate import (
    DCASE_TO_LOCAL_CLASS,
    LOCAL_CLASS_NAMES,
    LOCAL_CLASS_TO_DCASE,
    SedGate,
    aggregate_feature_frames,
    class_counts,
    compute_metrics as compute_sed_metrics,
    json_safe,
    read_manifest,
)


@dataclass
class FrameSplit:
    x_raw: np.ndarray
    y_local: np.ndarray
    azimuth_deg: np.ndarray
    file_ids: List[str]
    frame_indices: np.ndarray


class DoaRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y / torch.clamp(torch.linalg.norm(y, dim=-1, keepdim=True), min=1e-6)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_dataset = root / "physical_seld_results_2024"
    default_cache = root / "physical_seld_results_cache_adaptive" / "seld_feat_label"
    default_out = root / "physical_seld_results_runs_903" / "two_stage_seld"
    default_gate = (
        root
        / "physical_seld_results_runs_903"
        / "local_sed_gate"
        / "task903_local_sed_gate_v1"
        / "model.pt"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=default_dataset)
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument("--sed-gate-path", type=Path, default=default_gate)
    parser.add_argument("--output-root", type=Path, default=default_out)
    parser.add_argument("--job-id", default="task903_two_stage_v1")
    parser.add_argument("--train-fold", default="3")
    parser.add_argument("--val-fold", default="4")
    parser.add_argument("--feature-group", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1903)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--min-sed-score",
        type=float,
        default=0.0,
        help="Optional confidence gate. 0 keeps argmax active predictions.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def angle_to_unit(azimuth_deg: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(azimuth_deg)
    return np.stack([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)


def unit_to_angle_deg(unit: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.arctan2(unit[:, 1], unit[:, 0])).astype(np.float32)


def angular_error_deg(pred_deg: np.ndarray, true_deg: np.ndarray) -> np.ndarray:
    return np.abs((pred_deg - true_deg + 180.0) % 360.0 - 180.0)


def load_metadata(metadata_csv: Path, num_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.zeros(num_frames, dtype=np.int64)
    az = np.full(num_frames, np.nan, dtype=np.float32)
    with metadata_csv.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            dcase_class = int(float(row[1]))
            local_class = DCASE_TO_LOCAL_CLASS.get(dcase_class)
            if local_class is not None and 0 <= frame < num_frames:
                y[frame] = local_class
                az[frame] = float(row[3])
    return y, az


def load_split(rows: Iterable[Dict[str, str]], fold: str, cache_root: Path, feature_group: int) -> FrameSplit:
    feat_dir = cache_root / "foa_dev_norm"
    label_dir = cache_root / "foa_dev_adpit_label"
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    azs: List[np.ndarray] = []
    file_ids: List[str] = []
    frame_indices: List[np.ndarray] = []
    for row in rows:
        if row["fold"] != fold:
            continue
        file_id = row["file_id"]
        feature = np.load(feat_dir / f"{file_id}.npy")
        label_ref = np.load(label_dir / f"{file_id}.npy")
        x = aggregate_feature_frames(feature, int(label_ref.shape[0]), group=feature_group)
        y, az = load_metadata(Path(row["metadata_csv"]), x.shape[0])
        xs.append(x)
        ys.append(y)
        azs.append(az)
        file_ids.extend([file_id] * x.shape[0])
        frame_indices.append(np.arange(x.shape[0], dtype=np.int64))
    if not xs:
        raise RuntimeError(f"No files found for fold {fold}")
    return FrameSplit(
        x_raw=np.concatenate(xs, axis=0).astype(np.float32),
        y_local=np.concatenate(ys, axis=0),
        azimuth_deg=np.concatenate(azs, axis=0),
        file_ids=file_ids,
        frame_indices=np.concatenate(frame_indices, axis=0),
    )


def standardize_active(train_x: np.ndarray, val_x: np.ndarray, active_mask: np.ndarray):
    active_x = train_x[active_mask]
    mean = active_x.mean(axis=0, keepdims=True)
    std = np.maximum(active_x.std(axis=0, keepdims=True), 1e-5)
    return (
        ((train_x - mean) / std).astype(np.float32),
        ((val_x - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def append_class_onehot(x: np.ndarray, y_local: np.ndarray) -> np.ndarray:
    onehot = np.zeros((len(y_local), len(LOCAL_CLASS_NAMES)), dtype=np.float32)
    onehot[np.arange(len(y_local)), y_local] = 1.0
    return np.concatenate([x, onehot], axis=1).astype(np.float32)


def build_active_sampler(y_local: np.ndarray) -> WeightedRandomSampler:
    counts = np.bincount(y_local, minlength=len(LOCAL_CLASS_NAMES)).astype(np.float64)
    weights_per_class = 1.0 / np.maximum(counts, 1.0)
    sample_weights = weights_per_class[y_local]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(y_local),
        replacement=True,
    )


def cosine_angle_loss(pred_unit: torch.Tensor, target_unit: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.sum(pred_unit * target_unit, dim=-1)).mean()


@torch.no_grad()
def predict_sed_gate(
    gate_path: Path,
    split: FrameSplit,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    checkpoint = torch.load(gate_path, map_location=device)
    model = SedGate(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    mean = checkpoint["mean"]
    std = checkpoint["std"]
    x = ((split.x_raw - mean) / std).astype(np.float32)
    probs = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    prob = np.concatenate(probs, axis=0)
    return prob.argmax(axis=1).astype(np.int64), prob


@torch.no_grad()
def predict_doa(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_doa_regressor(
    train: FrameSplit,
    val: FrameSplit,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> Tuple[DoaRegressor, Dict[str, object], np.ndarray, np.ndarray]:
    active_train = train.y_local > 0
    active_val = val.y_local > 0
    train_x_std, val_x_std, mean, std = standardize_active(train.x_raw, val.x_raw, active_train)
    x_train = append_class_onehot(train_x_std[active_train], train.y_local[active_train])
    y_train_class = train.y_local[active_train]
    target_train = angle_to_unit(train.azimuth_deg[active_train])
    x_val_oracle = append_class_onehot(val_x_std[active_val], val.y_local[active_val])
    target_val = val.azimuth_deg[active_val]

    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(target_train))
    sampler = build_active_sampler(y_train_class)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)
    model = DoaRegressor(x_train.shape[1], args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_err = float("inf")
    best_epoch = -1
    stale = 0
    history = []
    model_path = out_dir / "doa_model.pt"
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = cosine_angle_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        pred_val_unit = predict_doa(model, x_val_oracle, device, args.batch_size)
        pred_val_az = unit_to_angle_deg(pred_val_unit)
        err = angular_error_deg(pred_val_az, target_val)
        per_class = {}
        for cls in [1, 2, 3]:
            mask = val.y_local[active_val] == cls
            per_class[LOCAL_CLASS_NAMES[cls]] = float(err[mask].mean()) if mask.any() else None
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "oracle_active_mean_angular_error": float(err.mean()),
            "oracle_active_median_angular_error": float(np.median(err)),
            "per_class_oracle_active_error": per_class,
        }
        history.append(row)
        print(
            f"doa_epoch={epoch:03d} loss={row['train_loss']:.4f} "
            f"oracle_val_mae={row['oracle_active_mean_angular_error']:.2f} "
            f"male={per_class['male_speech']:.2f} bell={per_class['bell']:.2f} knock={per_class['knock']:.2f}"
        )
        if row["oracle_active_mean_angular_error"] < best_err:
            best_err = row["oracle_active_mean_angular_error"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": x_train.shape[1],
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "mean": mean,
                    "std": std,
                    "feature_group": args.feature_group,
                    "local_class_names": LOCAL_CLASS_NAMES,
                    "history_best": row,
                },
                model_path,
            )
        else:
            stale += 1
            if stale >= args.patience:
                print(f"doa_early_stop epoch={epoch} best_epoch={best_epoch} best_mae={best_err:.2f}")
                break

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    with (out_dir / "doa_history.json").open("w") as f:
        json.dump(json_safe(history), f, indent=2)
    return model, {"best_epoch": best_epoch, "best_oracle_active_mae": best_err}, mean, std


def write_two_stage_csvs(
    out_dir: Path,
    split: FrameSplit,
    pred_local: np.ndarray,
    sed_probs: np.ndarray,
    pred_azimuth: np.ndarray,
    min_sed_score: float,
) -> None:
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows_by_file: Dict[str, List[List[object]]] = {}
    active_idx = np.where(pred_local > 0)[0]
    for idx in active_idx:
        cls = int(pred_local[idx])
        score = float(sed_probs[idx, cls])
        if score < min_sed_score:
            continue
        dcase_class = LOCAL_CLASS_TO_DCASE[cls]
        az = float(pred_azimuth[idx])
        rad = math.radians(az)
        rows_by_file.setdefault(split.file_ids[idx], []).append(
            [
                int(split.frame_indices[idx]),
                int(dcase_class),
                0,
                f"{math.cos(rad):.6f}",
                f"{math.sin(rad):.6f}",
                "0.000000",
                "1.000000",
            ]
        )
    for file_id in sorted(set(split.file_ids)):
        with (pred_dir / f"{file_id}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            for row in sorted(rows_by_file.get(file_id, []), key=lambda x: (x[0], x[1])):
                writer.writerow(row)


def evaluate_two_stage(
    split: FrameSplit,
    pred_local: np.ndarray,
    pred_azimuth: np.ndarray,
    sed_probs: np.ndarray,
    min_sed_score: float,
) -> Dict[str, object]:
    gated_pred = pred_local.copy()
    active_pred = gated_pred > 0
    low_conf = np.zeros_like(active_pred, dtype=bool)
    for cls in [1, 2, 3]:
        low_conf |= (gated_pred == cls) & (sed_probs[:, cls] < min_sed_score)
    gated_pred[low_conf] = 0
    sed_metrics = compute_sed_metrics(split.y_local, gated_pred)
    doa_by_class = {}
    exact_active = (split.y_local > 0) & (gated_pred == split.y_local)
    for cls in [1, 2, 3]:
        mask = exact_active & (split.y_local == cls)
        if mask.any():
            err = angular_error_deg(pred_azimuth[mask], split.azimuth_deg[mask])
            doa_by_class[LOCAL_CLASS_NAMES[cls]] = {
                "tp_frames": int(mask.sum()),
                "mean_angular_error": float(err.mean()),
                "median_angular_error": float(np.median(err)),
            }
        else:
            doa_by_class[LOCAL_CLASS_NAMES[cls]] = {
                "tp_frames": 0,
                "mean_angular_error": None,
                "median_angular_error": None,
            }
    all_err = angular_error_deg(pred_azimuth[exact_active], split.azimuth_deg[exact_active]) if exact_active.any() else np.array([])
    return {
        "sed": sed_metrics,
        "doa_on_exact_sed_tp": {
            "tp_frames": int(exact_active.sum()),
            "mean_angular_error": float(all_err.mean()) if len(all_err) else None,
            "median_angular_error": float(np.median(all_err)) if len(all_err) else None,
            "per_class": doa_by_class,
        },
    }


def write_frame_debug(
    out_path: Path,
    split: FrameSplit,
    pred_local: np.ndarray,
    sed_probs: np.ndarray,
    pred_azimuth: np.ndarray,
) -> None:
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file_id",
            "frame",
            "true_local",
            "pred_local",
            "pred_name",
            "pred_sed_score",
            "true_azimuth_deg",
            "pred_azimuth_deg",
            "angular_error_deg_if_tp",
        ])
        for i in range(len(pred_local)):
            true_cls = int(split.y_local[i])
            pred_cls = int(pred_local[i])
            true_az = split.azimuth_deg[i]
            pred_az = float(pred_azimuth[i])
            err = ""
            if true_cls > 0 and true_cls == pred_cls and not np.isnan(true_az):
                err = f"{float(angular_error_deg(np.array([pred_az]), np.array([true_az]))[0]):.3f}"
            writer.writerow([
                split.file_ids[i],
                int(split.frame_indices[i]),
                true_cls,
                pred_cls,
                LOCAL_CLASS_NAMES[pred_cls],
                f"{float(sed_probs[i, pred_cls]):.6f}",
                "" if np.isnan(true_az) else f"{float(true_az):.3f}",
                f"{pred_az:.3f}",
                err,
            ])


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    rows = read_manifest(args.dataset_root / "physical_seld_results_manifest.csv")
    train = load_split(rows, args.train_fold, args.cache_root, args.feature_group)
    val = load_split(rows, args.val_fold, args.cache_root, args.feature_group)

    out_dir = args.output_root / args.job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}")
    print(f"train counts={class_counts(train.y_local)}")
    print(f"val counts={class_counts(val.y_local)}")
    print(f"sed_gate={args.sed_gate_path}")

    sed_pred, sed_probs = predict_sed_gate(args.sed_gate_path, val, device, args.batch_size)
    sed_metrics = compute_sed_metrics(val.y_local, sed_pred)
    print("stage1_sed", json.dumps(json_safe(sed_metrics), indent=2))

    doa_model, doa_summary, doa_mean, doa_std = train_doa_regressor(train, val, args, device, out_dir)

    val_x_std = ((val.x_raw - doa_mean) / doa_std).astype(np.float32)
    pred_doa_input = append_class_onehot(val_x_std, sed_pred)
    pred_unit = predict_doa(doa_model, pred_doa_input, device, args.batch_size)
    pred_azimuth = unit_to_angle_deg(pred_unit)

    write_two_stage_csvs(out_dir, val, sed_pred, sed_probs, pred_azimuth, args.min_sed_score)
    write_frame_debug(out_dir / "val_two_stage_frame_debug.csv", val, sed_pred, sed_probs, pred_azimuth)
    metrics = evaluate_two_stage(val, sed_pred, pred_azimuth, sed_probs, args.min_sed_score)
    metrics.update({
        "doa_training": doa_summary,
        "config": json_safe(vars(args)),
        "outputs": {
            "prediction_dir": str(out_dir / "predictions"),
            "frame_debug_csv": str(out_dir / "val_two_stage_frame_debug.csv"),
            "doa_model": str(out_dir / "doa_model.pt"),
        },
    })
    with (out_dir / "metrics.json").open("w") as f:
        json.dump(json_safe(metrics), f, indent=2)
    print(json.dumps(json_safe(metrics), indent=2))


if __name__ == "__main__":
    main()
