#!/usr/bin/env python3
"""Prepare a yaw-augmented static-single dataset for task909.

The task907/task906 evaluator works well at yaw0 but collapses when the input
is digitally yaw-rotated.  This script creates a training/evaluation cache in
which every static-single recording is augmented with virtual FOA yaw rotations
and the metadata azimuth is shifted by the same control yaw:

    target_azimuth = physical_angle + digital_yaw

The resulting manifest is compatible with train_task907_430_sed_gate.py and
train_task906_430_physical_doa_calibrated.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_task903_two_stage_dropin import (  # noqa: E402
    CHANNEL_ORDERS,
    audio_to_float,
    extract_features,
    float_to_int16,
    resample_audio,
    rotate_wxyz_yaw,
    wrap_deg,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/430_physical_experiment/static_single_train_manifest.csv",
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/430_yaw_augmented_static_single",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=ROOT / "today_offline_20260429/work/430_yaw_augmented_static_single",
    )
    parser.add_argument(
        "--source-wts",
        type=Path,
        default=ROOT / "physical_seld_results_cache_adaptive/seld_feat_label/foa_wts",
    )
    parser.add_argument(
        "--yaw-candidates",
        default="-90,-60,-30,0,30,60,90",
        help="Comma-separated digital yaw augmentation candidates.",
    )
    parser.add_argument(
        "--rotation-sign",
        type=float,
        default=1.0,
        help="Apply rotate_wxyz_yaw(audio, rotation_sign * yaw). Label still uses +yaw.",
    )
    parser.add_argument("--channel-order", choices=sorted(CHANNEL_ORDERS), default="ambix")
    parser.add_argument("--target-sample-rate", type=int, default=24000)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--extract-features", action="store_true")
    return parser.parse_args()


def parse_yaw_candidates(text: str) -> List[float]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    return vals or [0.0]


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def source_id_from_file_id(file_id: str) -> str:
    return file_id[:-7] if file_id.endswith("_vyaw+0") else file_id


def load_metadata_rows(metadata_csv: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row:
                rows.append(row)
    return rows


def write_shifted_metadata(
    output_csv: Path,
    source_metadata_rows: Sequence[Sequence[str]],
    yaw_deg: float,
) -> Tuple[int, float | None]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    azimuths = []
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in source_metadata_rows:
            shifted = list(row)
            shifted_az = wrap_deg(float(shifted[3]) + float(yaw_deg))
            shifted[3] = f"{shifted_az:.6f}"
            azimuths.append(shifted_az)
            writer.writerow(shifted)
    if not azimuths:
        return 0, None
    rad = np.deg2rad(np.asarray(azimuths, dtype=np.float64))
    mean_az = wrap_deg(float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))))
    return len(source_metadata_rows), mean_az


def main() -> None:
    args = parse_args()
    yaws = parse_yaw_candidates(args.yaw_candidates)
    if args.clean:
        shutil.rmtree(args.metadata_root, ignore_errors=True)
        shutil.rmtree(args.work_root, ignore_errors=True)

    audio_dir = args.work_root / "dataset" / "foa_eval" / "yaw_augmented"
    cache_root = args.work_root / "cache" / "seld_feat_label"
    metadata_dir = args.metadata_root / "metadata_csv"
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    input_rows = [row for row in read_manifest(args.manifest) if row.get("scenario_type") == "static_single"]
    channel_order = CHANNEL_ORDERS[args.channel_order]
    rows: List[Dict[str, object]] = []

    for row in input_rows:
        source_wav = Path(row["source_wav"])
        sample_rate, audio = wavfile.read(str(source_wav))
        if getattr(audio, "ndim", 0) != 2 or int(audio.shape[1]) < 4:
            raise ValueError(f"{source_wav} is not a 4-channel FOA file: {getattr(audio, 'shape', None)}")
        audio_wxyz = audio_to_float(audio[:, channel_order])
        audio_wxyz = resample_audio(audio_wxyz, int(sample_rate), int(args.target_sample_rate))
        metadata_rows = load_metadata_rows(Path(row["metadata_csv"]))
        source_id = source_id_from_file_id(row["file_id"])
        physical_angle = float(row["angle_deg"])

        for yaw in yaws:
            yaw_int = int(round(float(yaw)))
            file_id = f"{source_id}_yaug{yaw_int:+d}"
            output_wav = audio_dir / f"{file_id}.wav"
            rotated = rotate_wxyz_yaw(audio_wxyz, float(args.rotation_sign) * float(yaw))
            wavfile.write(str(output_wav), int(args.target_sample_rate), float_to_int16(rotated))

            metadata_csv = metadata_dir / f"{file_id}.csv"
            active_count, mean_target_az = write_shifted_metadata(metadata_csv, metadata_rows, float(yaw))
            target_angle = wrap_deg(physical_angle + float(yaw))
            rows.append(
                {
                    "file_id": file_id,
                    "source_id": source_id,
                    "source_wav": str(source_wav),
                    "prepared_wav": str(output_wav),
                    "metadata_csv": str(metadata_csv),
                    "scenario_type": "static_single",
                    "class_codes": row["class_codes"],
                    "local_class_ids": row["local_class_ids"],
                    "dcase_class_ids": row["dcase_class_ids"],
                    "class_labels": row["class_labels"],
                    "class_slugs": row["class_slugs"],
                    "physical_angle_deg": physical_angle,
                    "digital_yaw_deg": float(yaw),
                    "rotation_sign": float(args.rotation_sign),
                    "angle_deg": target_angle,
                    "mean_target_azimuth_deg": mean_target_az,
                    "start_angle_deg": "",
                    "end_angle_deg": "",
                    "take": int(float(row["take"])),
                    "usable_for_doa_training": True,
                    "usable_for_l2_eval": True,
                    "source_sample_rate": int(sample_rate),
                    "prepared_sample_rate_for_labels": int(args.target_sample_rate),
                    "duration_sec": round(float(audio_wxyz.shape[0]) / float(args.target_sample_rate), 4),
                    "active_frame_count": int(active_count),
                    "notes": "yaw-augmented static-single training row",
                }
            )

    manifest_csv = args.metadata_root / "yaw_augmented_static_single_manifest.csv"
    write_manifest(manifest_csv, rows)
    report = {
        "manifest": str(manifest_csv),
        "metadata_root": str(args.metadata_root),
        "work_root": str(args.work_root),
        "audio_dir": str(audio_dir),
        "cache_root": str(cache_root),
        "input_manifest": str(args.manifest),
        "input_static_single_files": len(input_rows),
        "yaw_candidates": yaws,
        "rotation_sign": float(args.rotation_sign),
        "num_augmented_files": len(rows),
        "feature_dir_norm": None,
    }

    if args.extract_features:
        feat_dir = extract_features(args.work_root / "dataset", cache_root, args.source_wts)
        report["feature_dir_norm"] = str(feat_dir)

    args.metadata_root.mkdir(parents=True, exist_ok=True)
    (args.metadata_root / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
