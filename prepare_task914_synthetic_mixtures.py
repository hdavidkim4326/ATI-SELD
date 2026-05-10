#!/usr/bin/env python3
"""Task914A: synthesize overlap and moving-like FOA eval scenes.

This script reuses real single-source FOA recordings from the 4:30 physical
dataset and composes harder evaluation scenes without additional recording:

* static_overlap: two real sources are mixed with controlled onset/SNR.
* moving_single: same-class real recordings at multiple physical angles are
  sequenced in one file to create a discrete moving-source stress test.

The output manifest follows the existing 4:30 physical manifest schema, so it
can be passed directly to run_430_yaw_control_eval.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.io import wavfile


ROOT = Path(__file__).resolve().parent
FRAME_HOP_S = 0.1

CLASS_INFO: Dict[str, Dict[str, object]] = {
    "1": {"local_id": 1, "dcase_id": 1, "label": "Male speech", "slug": "male_speech"},
    "2": {"local_id": 2, "dcase_id": 11, "label": "Bell", "slug": "bell"},
    "3": {"local_id": 3, "dcase_id": 12, "label": "Knock", "slug": "knock"},
}


@dataclass(frozen=True)
class ComponentSpec:
    class_code: str
    angle_deg: int
    take: int
    start_sec: float
    gain_db: float = 0.0
    track: int = 0


@dataclass
class Segment:
    row: Dict[str, str]
    sample_rate: int
    audio: np.ndarray
    metadata_rows: List[List[object]]
    crop_start_frame: int
    crop_end_frame: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/430_physical_experiment/static_single_train_manifest.csv",
    )
    parser.add_argument(
        "--output-audio-dir",
        type=Path,
        default=ROOT / "today_offline_20260429/inputs/task914_synthetic_mixtures",
    )
    parser.add_argument(
        "--output-metadata-dir",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task914_synthetic_mixtures/metadata_csv",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task914_synthetic_mixtures/synthetic_eval_manifest.csv",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task914_synthetic_mixtures/task914_synthetic_summary.json",
    )
    parser.add_argument("--pre-context-sec", type=float, default=0.35)
    parser.add_argument("--post-context-sec", type=float, default=0.35)
    parser.add_argument("--peak-target", type=float, default=0.90)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def audio_to_float(audio: np.ndarray) -> np.ndarray:
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        return audio.astype(np.float32) / float(max(abs(info.min), info.max))
    return np.clip(audio.astype(np.float32), -1.0, 1.0)


def float_to_int32(audio: np.ndarray, peak_target: float) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio * min(1.0, float(peak_target) / peak)
    audio = np.clip(audio, -1.0, 1.0)
    return np.round(audio * np.iinfo(np.int32).max).astype(np.int32)


def read_metadata(path: Path) -> List[List[object]]:
    rows: List[List[object]] = []
    with path.open(newline="", encoding="utf-8") as f:
        for raw in csv.reader(f):
            if not raw:
                continue
            rows.append(
                [
                    int(float(raw[0])),
                    int(float(raw[1])),
                    int(float(raw[2])),
                    float(raw[3]),
                    float(raw[4]),
                    float(raw[5]),
                ]
            )
    return rows


def write_metadata(path: Path, rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_index(rows: Iterable[Dict[str, str]]) -> Dict[Tuple[str, int, int], Dict[str, str]]:
    index: Dict[Tuple[str, int, int], Dict[str, str]] = {}
    for row in rows:
        if row.get("scenario_type") != "static_single":
            continue
        class_codes = str(row.get("class_codes", "")).split(",")
        if len(class_codes) != 1:
            continue
        key = (class_codes[0], int(float(row["angle_deg"])), int(float(row["take"])))
        index[key] = row
    return index


def load_segment(
    row: Dict[str, str],
    pre_context_sec: float,
    post_context_sec: float,
) -> Segment:
    wav_path = ROOT / row["source_wav"]
    metadata_path = ROOT / row["metadata_csv"]
    sample_rate, raw_audio = wavfile.read(str(wav_path))
    if raw_audio.ndim != 2 or raw_audio.shape[1] != 4:
        raise ValueError(f"Expected 4-channel FOA audio, got {raw_audio.shape} for {wav_path}")

    first_frame = int(float(row["first_active_frame"]))
    last_frame = int(float(row["last_active_frame"]))
    pre_frames = int(math.ceil(pre_context_sec / FRAME_HOP_S))
    post_frames = int(math.ceil(post_context_sec / FRAME_HOP_S))
    duration_frames = int(math.ceil((raw_audio.shape[0] / float(sample_rate)) / FRAME_HOP_S))
    crop_start_frame = max(0, first_frame - pre_frames)
    crop_end_frame = min(duration_frames, last_frame + 1 + post_frames)
    sample_start = int(round(crop_start_frame * FRAME_HOP_S * sample_rate))
    sample_end = min(raw_audio.shape[0], int(round(crop_end_frame * FRAME_HOP_S * sample_rate)))

    metadata_rows = [
        meta
        for meta in read_metadata(metadata_path)
        if crop_start_frame <= int(meta[0]) < crop_end_frame
    ]
    return Segment(
        row=row,
        sample_rate=int(sample_rate),
        audio=audio_to_float(raw_audio[sample_start:sample_end, :4]),
        metadata_rows=metadata_rows,
        crop_start_frame=crop_start_frame,
        crop_end_frame=crop_end_frame,
    )


def class_fields(class_codes: Sequence[str]) -> Dict[str, str]:
    return {
        "class_codes": ",".join(class_codes),
        "local_class_ids": ",".join(str(CLASS_INFO[c]["local_id"]) for c in class_codes),
        "dcase_class_ids": ",".join(str(CLASS_INFO[c]["dcase_id"]) for c in class_codes),
        "class_labels": "|".join(str(CLASS_INFO[c]["label"]) for c in class_codes),
        "class_slugs": "|".join(str(CLASS_INFO[c]["slug"]) for c in class_codes),
    }


def compose_scene(
    scene_id: str,
    scenario_type: str,
    components: Sequence[ComponentSpec],
    index: Dict[Tuple[str, int, int], Dict[str, str]],
    args: argparse.Namespace,
    notes: str,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    loaded: List[Tuple[ComponentSpec, Segment]] = []
    for comp in components:
        key = (comp.class_code, int(comp.angle_deg), int(comp.take))
        if key not in index:
            raise KeyError(f"Missing source component {key}")
        loaded.append((comp, load_segment(index[key], args.pre_context_sec, args.post_context_sec)))

    sample_rates = {segment.sample_rate for _, segment in loaded}
    if len(sample_rates) != 1:
        raise ValueError(f"Cannot mix different sample rates: {sample_rates}")
    sample_rate = sample_rates.pop()
    n_channels = 4
    end_samples = [
        int(round(comp.start_sec * sample_rate)) + segment.audio.shape[0]
        for comp, segment in loaded
    ]
    canvas_samples = max(end_samples) + int(round(0.65 * sample_rate))
    canvas = np.zeros((canvas_samples, n_channels), dtype=np.float32)
    metadata_rows: List[List[object]] = []

    component_summaries: List[Dict[str, object]] = []
    for comp, segment in loaded:
        start_sample = int(round(comp.start_sec * sample_rate))
        gain = float(10.0 ** (comp.gain_db / 20.0))
        canvas[start_sample : start_sample + segment.audio.shape[0], :] += segment.audio * gain
        start_frame = int(round(comp.start_sec / FRAME_HOP_S))
        for meta in segment.metadata_rows:
            shifted = list(meta)
            shifted[0] = int(meta[0]) - int(segment.crop_start_frame) + start_frame
            shifted[2] = int(comp.track)
            metadata_rows.append(shifted)
        component_summaries.append(
            {
                "class_code": comp.class_code,
                "class_slug": CLASS_INFO[comp.class_code]["slug"],
                "angle_deg": int(comp.angle_deg),
                "take": int(comp.take),
                "start_sec": float(comp.start_sec),
                "gain_db": float(comp.gain_db),
                "track": int(comp.track),
                "source_wav": segment.row["source_wav"],
                "source_file_id": segment.row["file_id"],
                "crop_start_frame": int(segment.crop_start_frame),
                "crop_end_frame": int(segment.crop_end_frame),
            }
        )

    metadata_rows.sort(key=lambda row: (int(row[0]), int(row[2]), int(row[1])))
    if not metadata_rows:
        raise RuntimeError(f"No metadata rows generated for {scene_id}")

    wav_path = args.output_audio_dir / f"{scene_id}.wav"
    meta_path = args.output_metadata_dir / f"{scene_id}_vyaw+0.csv"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), sample_rate, float_to_int32(canvas, args.peak_target))
    write_metadata(meta_path, metadata_rows)

    class_codes = sorted({comp.class_code for comp in components}, key=int)
    angles = [int(comp.angle_deg) for comp in components]
    takes = sorted({int(comp.take) for comp in components})
    first_active = min(int(row[0]) for row in metadata_rows)
    last_active = max(int(row[0]) for row in metadata_rows)
    duration_sec = round(float(canvas.shape[0]) / float(sample_rate), 4)
    row = {
        "file_id": f"{scene_id}_vyaw+0",
        "source_wav": rel(wav_path),
        "metadata_csv": rel(meta_path),
        "scenario_type": scenario_type,
        **class_fields(class_codes),
        "angle_deg": "|".join(str(angle) for angle in angles) if scenario_type == "static_overlap" else "",
        "start_angle_deg": str(angles[0]) if scenario_type == "moving_single" else "",
        "end_angle_deg": str(angles[-1]) if scenario_type == "moving_single" else "",
        "take": str(takes[0]),
        "usable_for_doa_training": "0",
        "usable_for_l2_eval": "1",
        "source_sample_rate": str(sample_rate),
        "prepared_sample_rate_for_labels": "24000",
        "duration_sec": f"{duration_sec:.4f}",
        "active_frame_count": str(len({int(meta[0]) for meta in metadata_rows})),
        "first_active_frame": str(first_active),
        "last_active_frame": str(last_active),
        "active_threshold_rms": "",
        "active_peak_rms": "",
        "notes": notes,
    }
    summary = {
        "file_id": row["file_id"],
        "scenario_type": scenario_type,
        "duration_sec": duration_sec,
        "active_frame_count": int(row["active_frame_count"]),
        "first_active_frame": first_active,
        "last_active_frame": last_active,
        "components": component_summaries,
        "wav": row["source_wav"],
        "metadata_csv": row["metadata_csv"],
        "notes": notes,
    }
    return row, summary


def overlap_recipes() -> List[Tuple[str, List[ComponentSpec], str]]:
    pair_plans = [
        ("mb", ("1", "2"), [(-60, 60), (-120, 30), (0, 120)]),
        ("mk", ("1", "3"), [(-90, 30), (-150, 60), (30, 150)]),
        ("bk", ("2", "3"), [(-120, 0), (-30, 90), (60, 150)]),
    ]
    patterns = [
        ("full", 1.00, 1.00, 0.0, -3.0),
        ("partial", 0.75, 1.85, 0.0, -6.0),
    ]
    recipes: List[Tuple[str, List[ComponentSpec], str]] = []
    for take in [1, 2, 3]:
        for pair_tag, (c1, c2), angle_pairs in pair_plans:
            a1, a2 = angle_pairs[take - 1]
            for pattern_name, s1, s2, g1, g2 in patterns:
                scene_id = f"task914_syn_overlap_{pair_tag}_take{take}_{pattern_name}"
                specs = [
                    ComponentSpec(c1, a1, take, s1, g1, 0),
                    ComponentSpec(c2, a2, take, s2, g2, 1),
                ]
                notes = (
                    f"synthetic_overlap_from_real_static_single; onset={pattern_name}; "
                    f"component2_gain_db={g2}"
                )
                recipes.append((scene_id, specs, notes))
    return recipes


def moving_recipes() -> List[Tuple[str, List[ComponentSpec], str]]:
    angle_paths = {
        "1": [(-120, 0, 120), (120, 0, -120), (-90, 30, 150)],
        "2": [(-90, 0, 90), (90, 0, -90), (-150, -30, 90)],
        "3": [(-150, 0, 150), (150, 0, -150), (-120, 30, 120)],
    }
    offsets = [0.65, 2.95, 5.25]
    recipes: List[Tuple[str, List[ComponentSpec], str]] = []
    for class_code, paths in angle_paths.items():
        slug = str(CLASS_INFO[class_code]["slug"])
        for take, angles in enumerate(paths, start=1):
            scene_id = f"task914_syn_moving_{slug}_take{take}"
            specs = [
                ComponentSpec(class_code, int(angle), take, offsets[idx], 0.0, 0)
                for idx, angle in enumerate(angles)
            ]
            notes = (
                "synthetic_moving_single_from_real_static_single; "
                "discrete angle sequence, not continuous physical motion"
            )
            recipes.append((scene_id, specs, notes))
    return recipes


def main() -> None:
    args = parse_args()
    if args.clean:
        shutil.rmtree(args.output_audio_dir, ignore_errors=True)
        shutil.rmtree(args.output_metadata_dir.parent, ignore_errors=True)
    args.output_audio_dir.mkdir(parents=True, exist_ok=True)
    args.output_metadata_dir.mkdir(parents=True, exist_ok=True)

    source_rows = read_manifest(args.source_manifest)
    index = build_index(source_rows)
    if not index:
        raise RuntimeError(f"No usable static-single rows found in {args.source_manifest}")

    manifest_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []

    for scene_id, specs, notes in overlap_recipes():
        row, summary = compose_scene(scene_id, "static_overlap", specs, index, args, notes)
        manifest_rows.append(row)
        summaries.append(summary)

    for scene_id, specs, notes in moving_recipes():
        row, summary = compose_scene(scene_id, "moving_single", specs, index, args, notes)
        manifest_rows.append(row)
        summaries.append(summary)

    write_csv(args.manifest_out, manifest_rows)
    scenario_counts: Dict[str, int] = {}
    for row in manifest_rows:
        scenario = str(row["scenario_type"])
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1

    summary_doc = {
        "task": "task914A_synthetic_mixtures",
        "source_manifest": rel(args.source_manifest),
        "manifest": rel(args.manifest_out),
        "audio_dir": rel(args.output_audio_dir),
        "metadata_dir": rel(args.output_metadata_dir),
        "n_files": len(manifest_rows),
        "scenario_counts": scenario_counts,
        "class_mapping": CLASS_INFO,
        "notes": [
            "All source components are real 4-channel FOA static-single recordings.",
            "The overlap scenes are linear FOA mixtures with controlled onset and SNR.",
            "The moving scenes are discrete angle sequences, not continuous physical motion.",
            "Rows are marked usable_for_l2_eval=1 and usable_for_doa_training=0.",
        ],
        "scenes": summaries,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary_doc[k] for k in ["n_files", "scenario_counts", "manifest"]}, indent=2))


if __name__ == "__main__":
    main()
