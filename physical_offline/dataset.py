import csv
import os
import shutil
from pathlib import Path

from physical_offline.constants import EXPERIMENT_LAYOUT
from physical_offline.manifest import (
    clip_rows_by_id,
    group_events_by_clip,
    load_clip_manifest,
    load_event_manifest,
    write_subset_manifest,
)


def default_layout(experiment_root):
    root = Path(experiment_root).resolve()
    dataset_root = root / EXPERIMENT_LAYOUT["dataset_root"]
    return {
        "experiment_root": root,
        "dataset_root": dataset_root,
        "feat_label_root": root / EXPERIMENT_LAYOUT["feat_label_root"],
        "manifests_root": root / EXPERIMENT_LAYOUT["manifests_root"],
        "rollouts_root": root / EXPERIMENT_LAYOUT["rollouts_root"],
        "eval_root": root / EXPERIMENT_LAYOUT["eval_root"],
        "reports_root": root / EXPERIMENT_LAYOUT["reports_root"],
        "calibration_root": root / EXPERIMENT_LAYOUT["calibration_root"],
        "audio_root": dataset_root / "foa_dev",
        "metadata_root": dataset_root / "metadata_dev",
    }


def ensure_experiment_tree(experiment_root):
    layout = default_layout(experiment_root)
    for key, path in layout.items():
        if key.endswith("_root") or key == "dataset_root":
            Path(path).mkdir(parents=True, exist_ok=True)
    return layout


def _link_or_copy(src, dst, copy_audio=False):
    src = Path(src).resolve()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src:
            return
        if dst.is_file() and not dst.is_symlink() and src.is_file():
            return
        dst.unlink()
    if copy_audio:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src)


def _event_rows_to_dcase_rows(event_rows, label_hop_len_s):
    expanded = []
    for row in sorted(event_rows, key=lambda item: (item["onset_sec"], item["offset_sec"], item["source_id"])):
        start_frame = max(0, int(row["onset_sec"] // label_hop_len_s))
        end_frame = max(start_frame + 1, int(-(-row["offset_sec"] // label_hop_len_s)))
        for frame_idx in range(start_frame, end_frame):
            expanded.append(
                (
                    int(frame_idx),
                    int(row["class_idx"]),
                    int(row["source_id"]),
                    float(row["azimuth_deg"]),
                    float(row["elevation_deg"]),
                    float(row["distance_m"]),
                )
            )
    expanded.sort(key=lambda item: (item[0], item[1], item[2]))
    return expanded


def _write_metadata_csv(path, event_rows, label_hop_len_s=0.1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dcase_rows = _event_rows_to_dcase_rows(event_rows, label_hop_len_s=label_hop_len_s)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for row in dcase_rows:
            writer.writerow(row)


def materialize_dataset_from_manifests(
    experiment_root,
    clip_manifest_path,
    event_manifest_path,
    copy_audio=False,
    subset_tag="physical_all",
    label_hop_len_s=0.1,
):
    layout = ensure_experiment_tree(experiment_root)
    clip_rows = load_clip_manifest(clip_manifest_path)
    event_rows = load_event_manifest(event_manifest_path)
    clip_by_id = clip_rows_by_id(clip_rows)
    events_by_clip = group_events_by_clip(event_rows)

    for clip_id, clip_row in clip_by_id.items():
        audio_dst = layout["audio_root"] / clip_row["audio_subdir"] / f"{clip_id}.wav"
        metadata_dst = layout["metadata_root"] / clip_row["metadata_subdir"] / f"{clip_id}.csv"
        _link_or_copy(clip_row["raw_audio_path"], audio_dst, copy_audio=copy_audio)
        _write_metadata_csv(metadata_dst, events_by_clip.get(clip_id, []), label_hop_len_s=label_hop_len_s)

    subset_manifest_path = layout["manifests_root"] / "all_files.json"
    subset_payload = write_subset_manifest(subset_manifest_path, clip_rows, tag=subset_tag)
    return {
        **layout,
        "clip_manifest_path": str(Path(clip_manifest_path).resolve()),
        "event_manifest_path": str(Path(event_manifest_path).resolve()),
        "subset_manifest_path": str(subset_manifest_path),
        "subset_payload": subset_payload,
        "clip_rows": clip_rows,
        "event_rows": event_rows,
    }


def validate_dataset_layout(experiment_root, clip_manifest_path="", event_manifest_path=""):
    layout = default_layout(experiment_root)
    audio_root = layout["audio_root"]
    metadata_root = layout["metadata_root"]
    if not audio_root.is_dir():
        raise FileNotFoundError(f"missing audio root: {audio_root}")
    if not metadata_root.is_dir():
        raise FileNotFoundError(f"missing metadata root: {metadata_root}")

    clip_rows = load_clip_manifest(clip_manifest_path) if clip_manifest_path else []
    event_rows = load_event_manifest(event_manifest_path) if event_manifest_path else []
    if clip_rows:
        events_by_clip = group_events_by_clip(event_rows)
        for row in clip_rows:
            audio_path = audio_root / row["audio_subdir"] / f"{row['clip_id']}.wav"
            metadata_path = metadata_root / row["metadata_subdir"] / f"{row['clip_id']}.csv"
            if not audio_path.exists():
                raise FileNotFoundError(f"missing linked audio for {row['clip_id']}: {audio_path}")
            if not metadata_path.exists():
                raise FileNotFoundError(f"missing metadata for {row['clip_id']}: {metadata_path}")
            if row["clip_id"] not in events_by_clip:
                raise ValueError(f"{row['clip_id']} has no matching event rows")

    return {
        "audio_root": str(audio_root),
        "metadata_root": str(metadata_root),
        "num_audio_files": sum(1 for _ in audio_root.rglob("*.wav")),
        "num_metadata_files": sum(1 for _ in metadata_root.rglob("*.csv")),
        "num_manifest_clips": len(clip_rows),
        "num_manifest_events": len(event_rows),
    }

