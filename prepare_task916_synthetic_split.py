#!/usr/bin/env python3
"""Task916: build a second synthetic stress split from the same real FOA pool.

Task914 used one set of overlap/moving-like recipes.  This script deliberately
uses different angle pairs, onset patterns, and gain balances so Task915 can be
tested as an external rule rather than only on the diagnostics set that shaped
it.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from prepare_task914_synthetic_mixtures import (
    CLASS_INFO,
    ROOT,
    ComponentSpec,
    build_index,
    compose_scene,
    read_manifest,
    rel,
    write_csv,
)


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
        default=ROOT / "today_offline_20260429/inputs/task916_synthetic_mixtures",
    )
    parser.add_argument(
        "--output-metadata-dir",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task916_synthetic_mixtures/metadata_csv",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task916_synthetic_mixtures/synthetic_eval_manifest.csv",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=ROOT / "today_offline_20260429/metadata/task916_synthetic_mixtures/task916_synthetic_summary.json",
    )
    parser.add_argument("--pre-context-sec", type=float, default=0.30)
    parser.add_argument("--post-context-sec", type=float, default=0.30)
    parser.add_argument("--peak-target", type=float, default=0.90)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def overlap_recipes() -> List[Tuple[str, List[ComponentSpec], str]]:
    pair_plans = [
        ("mb", ("1", "2"), [(-150, -30), (30, 150), (-90, 90)]),
        ("mk", ("1", "3"), [(-120, 60), (0, 150), (-60, 120)]),
        ("bk", ("2", "3"), [(-150, 30), (-60, 120), (0, 150)]),
    ]
    patterns = [
        ("near_full", 0.80, 1.05, 0.0, -1.5),
        ("late_weak", 0.65, 2.35, 0.0, -9.0),
    ]
    recipes: List[Tuple[str, List[ComponentSpec], str]] = []
    for take in [1, 2, 3]:
        for pair_tag, (c1, c2), angle_pairs in pair_plans:
            a1, a2 = angle_pairs[take - 1]
            for pattern_name, s1, s2, g1, g2 in patterns:
                scene_id = f"task916_syn_overlap_{pair_tag}_take{take}_{pattern_name}"
                specs = [
                    ComponentSpec(c1, a1, take, s1, g1, 0),
                    ComponentSpec(c2, a2, take, s2, g2, 1),
                ]
                notes = (
                    f"task916_external_synthetic_overlap; onset={pattern_name}; "
                    f"component2_gain_db={g2}; recipes_different_from_task914"
                )
                recipes.append((scene_id, specs, notes))
    return recipes


def moving_recipes() -> List[Tuple[str, List[ComponentSpec], str]]:
    angle_paths = {
        "1": [(-150, -30, 90), (150, 30, -90), (-60, 60, 150)],
        "2": [(-120, -30, 60), (120, 30, -60), (-150, 0, 150)],
        "3": [(-90, 0, 90), (90, -30, -150), (-150, 60, 120)],
    }
    offsets = [0.55, 2.65, 4.75]
    recipes: List[Tuple[str, List[ComponentSpec], str]] = []
    for class_code, paths in angle_paths.items():
        slug = str(CLASS_INFO[class_code]["slug"])
        for take, angles in enumerate(paths, start=1):
            scene_id = f"task916_syn_moving_{slug}_take{take}"
            specs = [
                ComponentSpec(class_code, int(angle), take, offsets[idx], 0.0, 0)
                for idx, angle in enumerate(angles)
            ]
            notes = (
                "task916_external_synthetic_moving; discrete angle sequence; "
                "recipes_different_from_task914"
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
        "task": "task916_external_synthetic_split",
        "source_manifest": rel(args.source_manifest),
        "manifest": rel(args.manifest_out),
        "audio_dir": rel(args.output_audio_dir),
        "metadata_dir": rel(args.output_metadata_dir),
        "n_files": len(manifest_rows),
        "scenario_counts": scenario_counts,
        "class_mapping": CLASS_INFO,
        "notes": [
            "All source components are real 4-channel FOA static-single recordings.",
            "Recipes intentionally differ from Task914 to test Task915 rule transfer.",
            "Rows are marked usable_for_l2_eval=1 and usable_for_doa_training=0.",
        ],
        "scenes": summaries,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary_doc[k] for k in ["n_files", "scenario_counts", "manifest"]}, indent=2))


if __name__ == "__main__":
    main()
