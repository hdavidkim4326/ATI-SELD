import csv
import json
import re
from pathlib import Path

from physical_offline.constants import REQUIRED_CLIP_FIELDS, REQUIRED_EVENT_FIELDS


FILE_ID_RE = re.compile(r"^fold[34]_[A-Za-z0-9][A-Za-z0-9_]*$")


def _read_csv_rows(path):
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    if not rows and reader.fieldnames is None:
        raise ValueError(f"{path} is not a CSV with a header row")
    return rows, list(reader.fieldnames or [])


def _ensure_columns(path, fieldnames, required):
    missing = [name for name in required if name not in fieldnames]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")


def _float_or_default(value, default=0.0):
    text = "" if value is None else str(value).strip()
    if not text:
        return float(default)
    return float(text)


def _int_or_default(value, default=0):
    text = "" if value is None else str(value).strip()
    if not text:
        return int(default)
    return int(float(text))


def _normalize_text(value, default=""):
    text = "" if value is None else str(value).strip()
    return text if text else default


def _normalize_clip_row(raw):
    row = dict(raw)
    row["clip_id"] = _normalize_text(row.get("clip_id"))
    row["raw_audio_path"] = _normalize_text(row.get("raw_audio_path"))
    row["room_id"] = _normalize_text(row.get("room_id"))
    row["scene_type"] = _normalize_text(row.get("scene_type"))
    row["mic_id"] = _normalize_text(row.get("mic_id"))
    row["foa_format"] = _normalize_text(row.get("foa_format"))
    row["foa_convention"] = _normalize_text(row.get("foa_convention"), "ACN_SN3D_WXYZ")
    row["yaw_recorded_deg"] = _float_or_default(row.get("yaw_recorded_deg"), 0.0)
    row["source_class"] = _normalize_text(row.get("source_class"))
    row["source_class_idx"] = _int_or_default(row.get("source_class_idx"), -1)
    row["source_azimuth_deg"] = _float_or_default(row.get("source_azimuth_deg"), 0.0)
    row["source_distance_m"] = _float_or_default(row.get("source_distance_m"), 0.0)
    row["source_elevation_deg"] = _float_or_default(row.get("source_elevation_deg"), 0.0)
    row["repeat_id"] = _int_or_default(row.get("repeat_id"), 0)
    row["overlap_flag"] = _int_or_default(row.get("overlap_flag"), 0)
    row["split"] = _normalize_text(row.get("split"), "val")
    row["notes"] = _normalize_text(row.get("notes"))
    row["audio_subdir"] = _normalize_text(row.get("audio_subdir"), "dev-train-physical")
    row["metadata_subdir"] = _normalize_text(row.get("metadata_subdir"), row["audio_subdir"])
    row["group_id"] = _normalize_text(row.get("group_id"), row["room_id"] or row["clip_id"])
    return row


def _normalize_event_row(raw):
    row = dict(raw)
    row["clip_id"] = _normalize_text(row.get("clip_id"))
    row["onset_sec"] = _float_or_default(row.get("onset_sec"), 0.0)
    row["offset_sec"] = _float_or_default(row.get("offset_sec"), 0.0)
    row["class_idx"] = _int_or_default(row.get("class_idx"), -1)
    row["class_name"] = _normalize_text(row.get("class_name"))
    row["source_id"] = _int_or_default(row.get("source_id"), 0)
    row["track_idx"] = _int_or_default(row.get("track_idx"), row["source_id"])
    row["azimuth_deg"] = _float_or_default(row.get("azimuth_deg"), 0.0)
    row["elevation_deg"] = _float_or_default(row.get("elevation_deg"), 0.0)
    row["distance_m"] = _float_or_default(row.get("distance_m"), 0.0)
    return row


def load_clip_manifest(path):
    rows, fieldnames = _read_csv_rows(path)
    _ensure_columns(path, fieldnames, REQUIRED_CLIP_FIELDS)
    normalized = [_normalize_clip_row(row) for row in rows]
    seen = set()
    for row in normalized:
        clip_id = row["clip_id"]
        if not FILE_ID_RE.match(clip_id):
            raise ValueError(
                f"clip_id {clip_id!r} must follow DCASE-style naming such as fold4_room1_mix001"
            )
        if clip_id in seen:
            raise ValueError(f"duplicate clip_id in {path}: {clip_id}")
        seen.add(clip_id)
        if not row["raw_audio_path"]:
            raise ValueError(f"clip {clip_id} is missing raw_audio_path")
    return normalized


def load_event_manifest(path):
    rows, fieldnames = _read_csv_rows(path)
    _ensure_columns(path, fieldnames, REQUIRED_EVENT_FIELDS)
    normalized = [_normalize_event_row(row) for row in rows]
    for row in normalized:
        if not FILE_ID_RE.match(row["clip_id"]):
            raise ValueError(f"event row clip_id {row['clip_id']!r} is invalid")
        if row["offset_sec"] <= row["onset_sec"]:
            raise ValueError(
                f"event for {row['clip_id']} must satisfy offset_sec > onset_sec "
                f"(got {row['onset_sec']} -> {row['offset_sec']})"
            )
        if row["class_idx"] < 0:
            raise ValueError(f"event for {row['clip_id']} must have non-negative class_idx")
    return normalized


def clip_rows_by_id(rows):
    return {row["clip_id"]: row for row in rows}


def group_events_by_clip(event_rows):
    grouped = {}
    for row in event_rows:
        grouped.setdefault(row["clip_id"], []).append(row)
    return grouped


def subset_manifest_payload(clip_rows, tag="physical_all"):
    train_ids = [row["clip_id"] for row in clip_rows if row["clip_id"].startswith("fold3_")]
    val_ids = [row["clip_id"] for row in clip_rows if row["clip_id"].startswith("fold4_")]
    all_ids = [row["clip_id"] for row in clip_rows]
    return {
        "tag": tag,
        "train_file_ids": train_ids,
        "val_file_ids": val_ids,
        "all_file_ids": all_ids,
    }


def write_subset_manifest(path, clip_rows, tag="physical_all"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = subset_manifest_payload(clip_rows, tag=tag)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload

