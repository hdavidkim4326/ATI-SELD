#!/usr/bin/env python3
"""Drop-in inference for the task903 two-stage local SELD model.

Put 4-channel FOA wav files under an input directory, then this script prepares
temporary eval features, runs the local SED gate and DOA regressor, and writes
SELD-style CSVs plus human-readable JSON summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parent
ATI_REPO = (ROOT.parent / "ATI_Audio_Prior").resolve()
if str(ATI_REPO) not in sys.path:
    sys.path.insert(0, str(ATI_REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cls_feature_class  # noqa: E402
import parameters  # noqa: E402
from train_task903_local_sed_gate import (  # noqa: E402
    LOCAL_CLASS_NAMES,
    LOCAL_CLASS_TO_DCASE,
    SedGate,
    aggregate_feature_frames,
)
from train_task903_two_stage_seld import (  # noqa: E402
    DoaRegressor,
    append_class_onehot,
    predict_doa,
    unit_to_angle_deg,
)


CHANNEL_ORDERS = {
    "wxyz": (0, 1, 2, 3),
    # Sennheiser AMBEO software/converter ambiX-style export is commonly W,Y,Z,X.
    "ambix": (0, 3, 1, 2),
}
LOCAL_TO_NAME = {
    0: "background",
    1: "Male speech",
    2: "Bell",
    3: "Knock",
}
DCASE_TO_NAME = {
    1: "Male speech",
    11: "Bell",
    12: "Knock",
}


def parse_args() -> argparse.Namespace:
    default_run = ROOT / "today_offline_20260429"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=default_run / "inputs")
    parser.add_argument("--output-root", type=Path, default=default_run / "outputs" / "task903_two_stage_dropin")
    parser.add_argument("--work-root", type=Path, default=default_run / "work" / "task903_two_stage_dropin")
    parser.add_argument(
        "--sed-gate-path",
        type=Path,
        default=ROOT / "physical_seld_results_runs_903/local_sed_gate/task903_local_sed_gate_v1/model.pt",
    )
    parser.add_argument(
        "--doa-model-path",
        type=Path,
        default=ROOT / "physical_seld_results_runs_903/two_stage_seld/task903_two_stage_v1/doa_model.pt",
    )
    parser.add_argument(
        "--source-wts",
        type=Path,
        default=ROOT / "physical_seld_results_cache_adaptive/seld_feat_label/foa_wts",
    )
    parser.add_argument("--channel-order", choices=sorted(CHANNEL_ORDERS), default="ambix")
    parser.add_argument("--target-sample-rate", type=int, default=24000)
    parser.add_argument(
        "--yaw-candidates",
        default="0",
        help="Comma-separated virtual yaw rotations in deg, e.g. '-90,-60,-30,0,30,60,90'.",
    )
    parser.add_argument("--min-sed-score", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clean", action="store_true", help="Remove previous work/output directories first.")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def wrap_deg(angle: float) -> float:
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def parse_yaw_candidates(text: str) -> List[float]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    return vals or [0.0]


def safe_stem(path: Path) -> str:
    stem = path.stem.strip().replace(" ", "_")
    stem = re.sub(r"[^A-Za-z0-9_.+\-]+", "_", stem)
    return stem.strip("_") or "clip"


def audio_to_float(audio: np.ndarray) -> np.ndarray:
    if audio.dtype.kind == "f":
        return audio.astype(np.float64)
    if audio.dtype.kind in ("i", "u"):
        info = np.iinfo(audio.dtype)
        return audio.astype(np.float64) / float(max(abs(info.min), info.max))
    raise ValueError(f"Unsupported audio dtype: {audio.dtype}")


def float_to_int16(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return audio.astype(np.float64)
    gcd = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(audio, int(dst_sr) // gcd, int(src_sr) // gcd, axis=0)


def rotate_wxyz_yaw(audio_wxyz: np.ndarray, yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    out = np.array(audio_wxyz, copy=True)
    x = audio_wxyz[:, 1].copy()
    y = audio_wxyz[:, 2].copy()
    out[:, 1] = c * x - s * y
    out[:, 2] = s * x + c * y
    return out


def discover_wavs(input_root: Path) -> List[Path]:
    input_root = input_root.resolve()
    if not input_root.exists():
        ensure_dir(input_root)
        return []
    wavs = []
    for path in sorted(input_root.rglob("*.wav")):
        parts = {p.lower() for p in path.parts}
        if "__macosx" in parts or any(p.startswith("_temp") for p in parts) or path.name.startswith("._"):
            continue
        wavs.append(path)
    return wavs


def parse_filename_metadata(path: Path) -> Dict[str, object]:
    text = path.stem.lower().replace(" ", "_")
    path_text = "/".join(part.lower().replace(" ", "_") for part in path.parts)
    meta: Dict[str, object] = {}
    if "bell" in path_text:
        meta["class_hint"] = "Bell"
    elif "knock" in path_text:
        meta["class_hint"] = "Knock"
    elif "male" in path_text or "voice" in path_text or "speech" in path_text:
        meta["class_hint"] = "Male speech"

    patterns = {
        "source_angle_deg": r"(?:src|source|az)([+-]?\d+)",
        "physical_angle_deg": r"phys([+-]?\d+)",
        "mic_yaw_deg": r"(?:micyaw|mic_yaw|yaw)([+-]?\d+)",
        "rotation_deg": r"(?:rot|rotation)([+-]?\d+)",
        "take": r"(?:take|rep)(\d+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            meta[key] = int(match.group(1))

    # Results3-style names use the source angle as a bare token before take:
    #   "male voice_0deg_take1_rot-30deg.wav"
    # The rot token is the digital yaw applied after recording, so keep this
    # separate from rotation_deg.
    bare_source = re.search(r"(?:^|_)(?P<angle>[+-]?\d+)deg(?:_|-)?take\d+", text)
    if bare_source and "source_angle_deg" not in meta and "physical_angle_deg" not in meta:
        meta["source_angle_deg"] = int(bare_source.group("angle"))

    # Compact field-note format used in the 2026-04-29 upload:
    #   "4:29 1--90-1.wav" -> class_code=1, angle=-90, take=1
    #   "4:29 1-0.wav"     -> class_code=1, angle=0,   take=1
    compact = re.search(r"(?:^|[_\s])(?P<class_code>[123])-(?P<angle>[+-]?\d+)(?:-(?P<take>\d+))?$", text)
    if compact:
        class_map = {
            "1": "Male speech",
            "2": "Bell",
            "3": "Knock",
        }
        meta.setdefault("class_hint", class_map.get(compact.group("class_code")))
        meta.setdefault("recorded_angle_deg", int(compact.group("angle")))
        meta.setdefault("source_angle_deg", int(compact.group("angle")))
        meta.setdefault("take", int(compact.group("take") or 1))

    source_angle = meta.get("source_angle_deg", meta.get("physical_angle_deg"))
    if source_angle is not None:
        meta["source_angle_for_eval_deg"] = float(source_angle)
    return meta


def prepare_eval_dataset(args: argparse.Namespace, yaw_candidates: List[float]) -> Tuple[Path, Path, List[Dict[str, object]]]:
    dataset_root = args.work_root / "dataset"
    audio_dir = dataset_root / "foa_eval" / "dropin"
    cache_root = args.work_root / "cache" / "seld_feat_label"
    if args.clean:
        shutil.rmtree(args.work_root, ignore_errors=True)
        shutil.rmtree(args.output_root, ignore_errors=True)
    ensure_dir(audio_dir)
    ensure_dir(cache_root)
    shutil.copy2(args.source_wts, cache_root / "foa_wts")

    rows = []
    channel_order = CHANNEL_ORDERS[args.channel_order]
    wavs = discover_wavs(args.input_root)
    if not wavs:
        raise FileNotFoundError(
            f"No wav files found under {args.input_root}. Put 4-channel FOA wav files there first."
        )

    used_ids = Counter()
    for wav_path in wavs:
        sample_rate, audio = wavfile.read(str(wav_path))
        if getattr(audio, "ndim", 0) != 2 or int(audio.shape[1]) < 4:
            print(f"[skip] {wav_path}: expected 4+ channel wav, got {getattr(audio, 'shape', None)}")
            continue
        audio_wxyz = audio_to_float(audio[:, channel_order])
        audio_wxyz = resample_audio(audio_wxyz, int(sample_rate), int(args.target_sample_rate))
        base_id = safe_stem(wav_path)
        used_ids[base_id] += 1
        if used_ids[base_id] > 1:
            base_id = f"{base_id}_{used_ids[base_id]}"
        filename_meta = parse_filename_metadata(wav_path)

        for yaw in yaw_candidates:
            file_id = f"{base_id}_vyaw{int(yaw):+d}"
            out_wav = audio_dir / f"{file_id}.wav"
            rotated = rotate_wxyz_yaw(audio_wxyz, yaw)
            wavfile.write(str(out_wav), int(args.target_sample_rate), float_to_int16(rotated))
            expected_plus = None
            if filename_meta.get("source_angle_for_eval_deg") is not None:
                file_rotation = float(filename_meta.get("rotation_deg", 0.0) or 0.0)
                expected_plus = wrap_deg(
                    float(filename_meta["source_angle_for_eval_deg"]) + file_rotation + float(yaw)
                )
            rows.append(
                {
                    "file_id": file_id,
                    "source_wav": str(wav_path),
                    "prepared_wav": str(out_wav),
                    "source_sample_rate": int(sample_rate),
                    "prepared_sample_rate": int(args.target_sample_rate),
                    "duration_sec": round(float(audio_wxyz.shape[0] / float(args.target_sample_rate)), 4),
                    "input_channel_order": args.channel_order,
                    "virtual_yaw_deg": float(yaw),
                    "expected_azimuth_plus_virtual_yaw_deg": expected_plus,
                    **filename_meta,
                }
            )
    if not rows:
        raise RuntimeError(f"No valid 4-channel wav files found under {args.input_root}")

    manifest = args.output_root / "prepared_inputs_manifest.csv"
    ensure_dir(args.output_root)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return dataset_root, cache_root, rows


def extract_features(dataset_root: Path, cache_root: Path, source_wts: Path) -> Path:
    params = parameters.get_params("3")
    params["mode"] = "eval"
    params["dataset"] = "foa"
    params["dataset_dir"] = str(dataset_root.resolve())
    params["feat_label_dir"] = str(cache_root.resolve())
    params["l2_enable"] = False
    params["normalized_wts_file_override"] = str(source_wts.resolve())
    feature_cls = cls_feature_class.FeatureClass(params, is_eval=True)
    feature_cls.extract_all_feature()
    feature_cls.preprocess_features()
    return Path(feature_cls.get_normalized_feat_dir()).resolve()


@torch.no_grad()
def load_sed_gate(path: Path, device: torch.device) -> Tuple[SedGate, Dict[str, object]]:
    checkpoint = torch.load(path, map_location=device)
    model = SedGate(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def load_doa_model(path: Path, device: torch.device) -> Tuple[DoaRegressor, Dict[str, object]]:
    checkpoint = torch.load(path, map_location=device)
    model = DoaRegressor(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_sed(model: SedGate, checkpoint: Dict[str, object], x: np.ndarray, device: torch.device, batch_size: int):
    x_std = ((x - checkpoint["mean"]) / checkpoint["std"]).astype(np.float32)
    probs = []
    for start in range(0, len(x_std), batch_size):
        xb = torch.from_numpy(x_std[start : start + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=-1).cpu().numpy())
    prob = np.concatenate(probs, axis=0)
    return prob.argmax(axis=1).astype(np.int64), prob


def circular_mean_deg(values: Iterable[float]):
    vals = [float(v) for v in values]
    if not vals:
        return None
    rad = np.deg2rad(vals)
    return wrap_deg(math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad))))))


def merge_segments(frames: Iterable[int], gap_frames: int = 1):
    frames = sorted(set(int(f) for f in frames))
    if not frames:
        return []
    segments = []
    start = end = frames[0]
    for frame in frames[1:]:
        if frame - end <= gap_frames:
            end = frame
        else:
            segments.append((start, end))
            start = end = frame
    segments.append((start, end))
    return segments


def run_two_stage(args: argparse.Namespace, feat_dir: Path, manifest_rows: List[Dict[str, object]]):
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    sed_model, sed_ckpt = load_sed_gate(args.sed_gate_path, device)
    doa_model, doa_ckpt = load_doa_model(args.doa_model_path, device)
    pred_dir = ensure_dir(args.output_root / "predictions")
    detail_dir = ensure_dir(args.output_root / "details")
    row_by_id = {row["file_id"]: row for row in manifest_rows}
    all_summary = []

    for feat_path in sorted(feat_dir.glob("*.npy")):
        file_id = feat_path.stem
        feat = np.load(feat_path)
        nb_label_frames = int(feat.shape[0] // 5)
        x = aggregate_feature_frames(feat, nb_label_frames, group=5)
        sed_pred, sed_probs = predict_sed(sed_model, sed_ckpt, x, device, args.batch_size)

        x_doa = ((x - doa_ckpt["mean"]) / doa_ckpt["std"]).astype(np.float32)
        doa_input = append_class_onehot(x_doa, sed_pred)
        pred_unit = predict_doa(doa_model, doa_input, device, args.batch_size)
        pred_az = unit_to_angle_deg(pred_unit)

        csv_rows = []
        event_rows = []
        for frame_idx, local_cls in enumerate(sed_pred):
            local_cls = int(local_cls)
            if local_cls == 0:
                continue
            score = float(sed_probs[frame_idx, local_cls])
            if score < float(args.min_sed_score):
                continue
            dcase_class = int(LOCAL_CLASS_TO_DCASE[local_cls])
            az = float(pred_az[frame_idx])
            rad = math.radians(az)
            x_cart = math.cos(rad)
            y_cart = math.sin(rad)
            csv_rows.append([frame_idx, dcase_class, 0, x_cart, y_cart, 0.0, 1.0])
            event_rows.append(
                {
                    "frame": int(frame_idx),
                    "time_sec": round(frame_idx * 0.1, 3),
                    "local_class": int(local_cls),
                    "class_id": dcase_class,
                    "class_name": DCASE_TO_NAME.get(dcase_class, f"class_{dcase_class}"),
                    "sed_score": round(score, 6),
                    "azimuth_deg": round(az, 3),
                }
            )

        with (pred_dir / f"{file_id}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for row in csv_rows:
                writer.writerow([
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    f"{float(row[3]):.6f}",
                    f"{float(row[4]):.6f}",
                    f"{float(row[5]):.6f}",
                    f"{float(row[6]):.6f}",
                ])

        class_counts = Counter(row["class_name"] for row in event_rows)
        segments = {}
        for class_name in sorted(class_counts):
            rows = [row for row in event_rows if row["class_name"] == class_name]
            segs = []
            for start, end in merge_segments([row["frame"] for row in rows]):
                seg_rows = [row for row in rows if start <= row["frame"] <= end]
                segs.append(
                    {
                        "start_frame": int(start),
                        "end_frame": int(end),
                        "start_time_sec": round(start * 0.1, 3),
                        "end_time_sec": round((end + 1) * 0.1, 3),
                        "active_frame_count": len({row["frame"] for row in seg_rows}),
                        "mean_azimuth_deg": round(circular_mean_deg([row["azimuth_deg"] for row in seg_rows]), 3),
                        "mean_sed_score": round(float(np.mean([row["sed_score"] for row in seg_rows])), 4),
                    }
                )
            segments[class_name] = segs

        meta = row_by_id.get(file_id, {})
        expected = meta.get("expected_azimuth_plus_virtual_yaw_deg")
        expected_err = None
        active_az = [row["azimuth_deg"] for row in event_rows]
        mean_az = circular_mean_deg(active_az)
        if expected not in (None, "") and mean_az is not None:
            expected_err = abs(wrap_deg(float(mean_az) - float(expected)))
        detail = {
            "file_id": file_id,
            "source_wav": meta.get("source_wav"),
            "virtual_yaw_deg": meta.get("virtual_yaw_deg"),
            "class_hint": meta.get("class_hint"),
            "expected_azimuth_plus_virtual_yaw_deg": expected,
            "mean_predicted_azimuth_deg": None if mean_az is None else round(mean_az, 3),
            "mean_azimuth_error_vs_expected_deg": None if expected_err is None else round(expected_err, 3),
            "num_label_frames": int(nb_label_frames),
            "event_row_count": int(len(event_rows)),
            "predicted_class_counts": dict(class_counts),
            "segments": segments,
            "event_preview": event_rows[:30],
        }
        with (detail_dir / f"{file_id}_details.json").open("w", encoding="utf-8") as f:
            json.dump(detail, f, indent=2, ensure_ascii=False)
        all_summary.append(detail)

    summary = {
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "channel_order": args.channel_order,
        "min_sed_score": float(args.min_sed_score),
        "num_prepared_files": len(manifest_rows),
        "num_predicted_files": len(all_summary),
        "files": all_summary,
    }
    with (args.output_root / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    args = parse_args()
    yaw_candidates = parse_yaw_candidates(args.yaw_candidates)
    dataset_root, cache_root, rows = prepare_eval_dataset(args, yaw_candidates)
    feat_dir = extract_features(dataset_root, cache_root, args.source_wts)
    summary = run_two_stage(args, feat_dir, rows)
    print(json.dumps({
        "num_files": summary["num_predicted_files"],
        "output_root": summary["output_root"],
        "summary_json": str((args.output_root / "run_summary.json").resolve()),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
