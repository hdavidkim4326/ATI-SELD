#!/usr/bin/env python3
"""Prepare metadata for the 2026-04-30 physical FOA recordings.

The 4:30 folder uses compact field-note names:

    4:30 1--30-1.wav        # class 1, -30 deg, take 1
    4:30 -30-1,3.wav        # overlap at -30 deg, classes 1 and 3
    4:30 1-(120->-30).wav   # moving source, class 1, 120 deg to -30 deg

Class codes follow the local physical experiment convention:
1=Male speech, 2=Bell, 3=Knock.

This script writes:
  - per-file DCASE-style metadata CSV files
  - an all-file manifest
  - a static-single training manifest
  - an eval manifest containing static, overlap, and moving scenes
  - a symlink folder containing only static-single files for task903/task906
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


CLASS_CODE = {
    "1": {"local_id": 1, "dcase_id": 1, "label": "Male speech", "slug": "male_speech"},
    "2": {"local_id": 2, "dcase_id": 11, "label": "Bell", "slug": "bell"},
    "3": {"local_id": 3, "dcase_id": 12, "label": "Knock", "slug": "knock"},
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=root / "today_offline_20260429/inputs/4:30",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "today_offline_20260429/metadata/430_physical_experiment",
    )
    parser.add_argument(
        "--static-single-link-root",
        type=Path,
        default=root / "today_offline_20260429/work/430_static_single_inputs",
    )
    parser.add_argument("--target-sample-rate", type=int, default=24000)
    parser.add_argument("--label-hop-s", type=float, default=0.1)
    parser.add_argument("--distance-m", type=float, default=1.0)
    parser.add_argument("--elevation-deg", type=float, default=0.0)
    parser.add_argument("--energy-percentile", type=float, default=65.0)
    parser.add_argument("--peak-ratio", type=float, default=0.18)
    parser.add_argument("--min-active-frames", type=int, default=5)
    parser.add_argument(
        "--no-symlinks",
        action="store_true",
        help="Do not refresh the static-single symlink folder.",
    )
    return parser.parse_args()


def wrap_deg(angle: float) -> float:
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def safe_stem(path: Path) -> str:
    stem = path.stem.strip().replace(" ", "_")
    stem = re.sub(r"[^A-Za-z0-9_.+\-]+", "_", stem)
    return stem.strip("_") or "clip"


def strip_prefix(stem: str) -> str:
    return re.sub(r"^\s*\d+:\d+\s*", "", stem.strip())


def audio_to_float(audio: np.ndarray) -> np.ndarray:
    if audio.dtype.kind == "f":
        return audio.astype(np.float64)
    if audio.dtype.kind in ("i", "u"):
        info = np.iinfo(audio.dtype)
        return audio.astype(np.float64) / float(max(abs(info.min), info.max))
    raise ValueError(f"Unsupported audio dtype: {audio.dtype}")


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return audio
    gcd = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(audio, int(dst_sr) // gcd, int(src_sr) // gcd, axis=0)


def discover_wavs(input_root: Path) -> List[Path]:
    wavs = []
    for wav_path in sorted(input_root.rglob("*.wav")):
        parts = {p.lower() for p in wav_path.parts}
        if "__macosx" in parts or wav_path.name.startswith("._"):
            continue
        wavs.append(wav_path)
    return wavs


def parse_codes(codes_text: str) -> List[str]:
    codes = [code.strip() for code in codes_text.split(",") if code.strip()]
    unknown = [code for code in codes if code not in CLASS_CODE]
    if unknown:
        raise ValueError(f"Unknown class code(s): {unknown}")
    return codes


def parse_recording_name(path: Path) -> Dict[str, object]:
    token = strip_prefix(path.stem)

    single = re.fullmatch(r"(?P<class_code>[123])-(?P<angle>-?\d+)-(?P<take>\d+)", token)
    if single:
        code = single.group("class_code")
        angle = int(single.group("angle"))
        return {
            "scenario_type": "static_single",
            "class_codes": [code],
            "angle_deg": angle,
            "take": int(single.group("take")),
        }

    moving = re.fullmatch(r"(?P<class_code>[123])-\((?P<start>-?\d+)->(?P<end>-?\d+)\)", token)
    if moving:
        code = moving.group("class_code")
        return {
            "scenario_type": "moving_single",
            "class_codes": [code],
            "start_angle_deg": int(moving.group("start")),
            "end_angle_deg": int(moving.group("end")),
            "take": 1,
        }

    overlap_angle_first = re.fullmatch(r"(?P<angle>-?\d+)-(?P<class_codes>[123](?:,[123])+)", token)
    if overlap_angle_first:
        return {
            "scenario_type": "static_overlap",
            "class_codes": parse_codes(overlap_angle_first.group("class_codes")),
            "angle_deg": int(overlap_angle_first.group("angle")),
            "take": 1,
        }

    overlap_class_first = re.fullmatch(r"(?P<class_codes>[123](?:,[123])+)-(?P<angle>-?\d+)", token)
    if overlap_class_first:
        return {
            "scenario_type": "static_overlap",
            "class_codes": parse_codes(overlap_class_first.group("class_codes")),
            "angle_deg": int(overlap_class_first.group("angle")),
            "take": 1,
        }

    raise ValueError(f"Cannot parse 4:30 recording filename: {path.name}")


def active_frames_from_w(
    audio: np.ndarray,
    sample_rate: int,
    label_hop_s: float,
    percentile: float,
    peak_ratio: float,
    min_active_frames: int,
) -> Tuple[List[int], float, float]:
    hop = int(round(float(sample_rate) * float(label_hop_s)))
    nb_frames = int(audio.shape[0] // hop)
    if nb_frames <= 0:
        return [], 0.0, 0.0
    w = audio[: nb_frames * hop, 0].reshape(nb_frames, hop)
    rms = np.sqrt(np.mean(np.square(w), axis=1))
    peak = float(np.max(rms)) if len(rms) else 0.0
    if peak <= 0:
        return [], 0.0, 0.0
    threshold = max(float(np.percentile(rms, percentile)), peak * float(peak_ratio))
    frames = np.flatnonzero(rms >= threshold).astype(int).tolist()
    if len(frames) < int(min_active_frames):
        order = np.argsort(rms)[::-1][: int(min_active_frames)]
        frames = sorted(int(x) for x in order)
    return frames, threshold, peak


def interpolate_angle(frame: int, frames: Sequence[int], start_deg: float, end_deg: float) -> float:
    if not frames:
        return wrap_deg(start_deg)
    first = int(frames[0])
    last = int(frames[-1])
    if first == last:
        return wrap_deg(start_deg)
    frac = (int(frame) - first) / float(last - first)
    # Follow the explicitly written direction rather than shortest circular arc.
    return wrap_deg(float(start_deg) + frac * (float(end_deg) - float(start_deg)))


def row_class_fields(class_codes: Sequence[str]) -> Dict[str, str]:
    return {
        "class_codes": ",".join(class_codes),
        "local_class_ids": ",".join(str(CLASS_CODE[code]["local_id"]) for code in class_codes),
        "dcase_class_ids": ",".join(str(CLASS_CODE[code]["dcase_id"]) for code in class_codes),
        "class_labels": "|".join(str(CLASS_CODE[code]["label"]) for code in class_codes),
        "class_slugs": "|".join(str(CLASS_CODE[code]["slug"]) for code in class_codes),
    }


def write_manifest(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def refresh_static_links(rows: Iterable[Dict[str, object]], link_root: Path) -> None:
    link_root.mkdir(parents=True, exist_ok=True)
    for old in link_root.glob("*.wav"):
        old.unlink()
    for row in rows:
        if row["scenario_type"] != "static_single":
            continue
        src = Path(str(row["source_wav"])).resolve()
        dst = link_root / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)


def main() -> None:
    args = parse_args()
    metadata_dir = args.output_root / "metadata_csv"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    parse_errors: List[Dict[str, str]] = []
    used_file_ids: Counter[str] = Counter()

    for wav_path in discover_wavs(args.input_root):
        try:
            parsed = parse_recording_name(wav_path)
        except ValueError as exc:
            parse_errors.append({"source_wav": str(wav_path), "error": str(exc)})
            continue

        sample_rate, audio = wavfile.read(str(wav_path))
        if getattr(audio, "ndim", 0) != 2 or int(audio.shape[1]) < 4:
            parse_errors.append({"source_wav": str(wav_path), "error": f"not 4-channel: {getattr(audio, 'shape', None)}"})
            continue
        audio_float = audio_to_float(audio[:, :4])
        audio_24k = resample_audio(audio_float, int(sample_rate), int(args.target_sample_rate))
        active_frames, threshold, peak = active_frames_from_w(
            audio_24k,
            int(args.target_sample_rate),
            float(args.label_hop_s),
            float(args.energy_percentile),
            float(args.peak_ratio),
            int(args.min_active_frames),
        )

        base_id = f"{safe_stem(wav_path)}_vyaw+0"
        used_file_ids[base_id] += 1
        file_id = base_id if used_file_ids[base_id] == 1 else f"{base_id}_{used_file_ids[base_id]}"
        metadata_csv = metadata_dir / f"{file_id}.csv"
        class_codes = list(parsed["class_codes"])
        with metadata_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for frame in active_frames:
                if parsed["scenario_type"] == "moving_single":
                    azimuth = interpolate_angle(
                        frame,
                        active_frames,
                        float(parsed["start_angle_deg"]),
                        float(parsed["end_angle_deg"]),
                    )
                else:
                    azimuth = wrap_deg(float(parsed["angle_deg"]))
                for code in class_codes:
                    writer.writerow(
                        [
                            int(frame),
                            int(CLASS_CODE[code]["dcase_id"]),
                            0,
                            float(azimuth),
                            float(args.elevation_deg),
                            float(args.distance_m),
                        ]
                    )

        row = {
            "file_id": file_id,
            "source_wav": str(wav_path),
            "metadata_csv": str(metadata_csv),
            "scenario_type": parsed["scenario_type"],
            **row_class_fields(class_codes),
            "angle_deg": parsed.get("angle_deg"),
            "start_angle_deg": parsed.get("start_angle_deg"),
            "end_angle_deg": parsed.get("end_angle_deg"),
            "take": parsed.get("take", 1),
            "usable_for_doa_training": parsed["scenario_type"] == "static_single",
            "usable_for_l2_eval": True,
            "source_sample_rate": int(sample_rate),
            "prepared_sample_rate_for_labels": int(args.target_sample_rate),
            "duration_sec": round(float(audio_24k.shape[0]) / float(args.target_sample_rate), 4),
            "active_frame_count": int(len(active_frames)),
            "first_active_frame": active_frames[0] if active_frames else None,
            "last_active_frame": active_frames[-1] if active_frames else None,
            "active_threshold_rms": threshold,
            "active_peak_rms": peak,
            "notes": "",
        }
        rows.append(row)

    if not rows:
        raise RuntimeError(f"No valid 4:30 wav files found under {args.input_root}")

    static_single_rows = [row for row in rows if row["scenario_type"] == "static_single"]
    eval_rows = list(rows)
    write_manifest(args.output_root / "recording_manifest.csv", rows)
    write_manifest(args.output_root / "static_single_train_manifest.csv", static_single_rows)
    write_manifest(args.output_root / "eval_scene_manifest.csv", eval_rows)

    if not args.no_symlinks:
        refresh_static_links(static_single_rows, args.static_single_link_root)

    scenario_counts = Counter(row["scenario_type"] for row in rows)
    class_counts = Counter()
    angle_counts: Dict[str, Counter[int]] = defaultdict(Counter)
    take_counts = Counter()
    for row in rows:
        take_counts[str(row["take"])] += 1
        angle = row.get("angle_deg")
        for code in str(row["class_codes"]).split(","):
            class_counts[CLASS_CODE[code]["slug"]] += 1
            if angle not in (None, ""):
                angle_counts[CLASS_CODE[code]["slug"]][int(float(angle))] += 1

    warnings = []
    if any(row["class_codes"] == "1,3" for row in rows):
        warnings.append(
            "Class code rule says 1,3 = Male speech + Knock. If this was meant to be Male speech + Bell, rename/use 1,2 or edit the manifest."
        )

    report = {
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "static_single_link_root": None if args.no_symlinks else str(args.static_single_link_root),
        "num_valid_files": len(rows),
        "num_parse_errors": len(parse_errors),
        "scenario_counts": dict(scenario_counts),
        "class_file_counts": dict(class_counts),
        "take_counts": dict(take_counts),
        "angle_counts_by_class": {key: dict(counter) for key, counter in angle_counts.items()},
        "manifests": {
            "all": str(args.output_root / "recording_manifest.csv"),
            "static_single_train": str(args.output_root / "static_single_train_manifest.csv"),
            "eval_scene": str(args.output_root / "eval_scene_manifest.csv"),
            "metadata_dir": str(metadata_dir),
        },
        "parse_errors": parse_errors,
        "warnings": warnings,
        "label_policy": {
            "static_single": "label azimuth = physical angle in filename",
            "static_overlap": "same physical angle is assigned to each listed class",
            "moving_single": "angle is linearly interpolated from start to end over detected active frames",
        },
    }
    (args.output_root / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output_root / "README.md").write_text(
        "# 4:30 physical FOA experiment metadata\n\n"
        "이 폴더는 `today_offline_20260429/inputs/4:30` 녹음 파일을 학습/평가에 쓰기 위해 정리한 결과입니다.\n\n"
        "- `recording_manifest.csv`: 전체 파일 목록과 파싱 결과입니다.\n"
        "- `static_single_train_manifest.csv`: 단일 소스, 고정 각도 파일만 모은 DOA 학습용 manifest입니다.\n"
        "- `eval_scene_manifest.csv`: 단일/동시/이동 scene을 모두 포함한 평가용 manifest입니다.\n"
        "- `metadata_csv/`: DCASE 스타일 frame-level metadata입니다.\n\n"
        "주의: 현재 task906 DOA calibration은 `static_single_train_manifest.csv`만 사용합니다. "
        "동시 소리와 이동 소리는 입력 제어/eval 난이도 세트로 분리해 두었습니다.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
