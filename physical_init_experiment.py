#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from physical_offline.dataset import ensure_experiment_tree, materialize_dataset_from_manifests, validate_dataset_layout
from physical_offline.constants import REPO_ROOT


def main():
    parser = argparse.ArgumentParser(description="Create or materialize a physical FOA experiment tree")
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--clip-manifest", default="")
    parser.add_argument("--event-manifest", default="")
    parser.add_argument("--copy-audio", action="store_true")
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()

    layout = ensure_experiment_tree(args.experiment_root)
    response = {
        "experiment_root": str(Path(args.experiment_root).resolve()),
        "layout": {key: str(value) for key, value in layout.items()},
        "templates": {
            "clip_manifest": str(REPO_ROOT / "physical_offline" / "templates" / "pilot_clip_manifest.csv"),
            "event_manifest": str(REPO_ROOT / "physical_offline" / "templates" / "pilot_event_manifest.csv"),
            "calibration_checklist": str(REPO_ROOT / "physical_offline" / "checklists" / "calibration_checklist.md"),
        },
    }
    if args.materialize:
        if not args.clip_manifest or not args.event_manifest:
            raise ValueError("--materialize requires --clip-manifest and --event-manifest")
        materialized = materialize_dataset_from_manifests(
            experiment_root=args.experiment_root,
            clip_manifest_path=args.clip_manifest,
            event_manifest_path=args.event_manifest,
            copy_audio=bool(args.copy_audio),
        )
        response["materialized"] = {
            "dataset_root": materialized["dataset_root"],
            "feat_label_root": materialized["feat_label_root"],
            "subset_manifest_path": materialized["subset_manifest_path"],
            "num_clips": len(materialized["clip_rows"]),
            "num_events": len(materialized["event_rows"]),
        }
        response["validation"] = validate_dataset_layout(
            args.experiment_root,
            clip_manifest_path=args.clip_manifest,
            event_manifest_path=args.event_manifest,
        )
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()

