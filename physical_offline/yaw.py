import csv
import math
import os
from pathlib import Path

import numpy as np

import parameters
from build_task63_dataset import compute_segment_observation
from cls_feature_class import FeatureClass
from physical_offline.constants import DEFAULT_ACTION_YAWS_DEG


EPS = 1e-8


def wrap_angle_deg(angle_deg):
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def yaw_deg_to_bin(yaw_deg, bin_step_deg, nb_bins):
    yaw_deg = wrap_angle_deg(yaw_deg)
    yaw_bin = int(math.floor((yaw_deg + 180.0) / max(float(bin_step_deg), EPS)))
    return min(max(yaw_bin, 0), int(nb_bins) - 1)


def _base_params(teacher_task_id, dataset_root, feat_label_dir):
    params = parameters.get_params(str(teacher_task_id))
    params["dataset_dir"] = str(Path(dataset_root).resolve())
    params["feat_label_dir"] = str(Path(feat_label_dir).resolve())
    return params


def make_feature_class(teacher_task_id, dataset_root, feat_label_dir, enable_oracle=False):
    params = _base_params(teacher_task_id, dataset_root, feat_label_dir)
    if not enable_oracle:
        params["l2_enable"] = False
    return FeatureClass(params, is_eval=False)


def allowed_file_ids_from_subset(subset_manifest_path):
    if not subset_manifest_path:
        return None
    import json

    with open(subset_manifest_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    keys = ["all_file_ids", "file_ids", "files", "train_file_ids", "val_file_ids"]
    file_ids = []
    for key in keys:
        value = payload.get(key, [])
        if isinstance(value, list):
            file_ids.extend(value)
    return sorted({os.path.splitext(os.path.basename(str(item)))[0] for item in file_ids})


def write_rollout_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file_id",
        "segment_idx",
        "start_label_frame",
        "start_time_s",
        "duration_frames",
        "yaw_rad",
        "yaw_deg",
        "yaw_bin",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def yaw_sequence_to_rows(file_id, yaw_deg_sequence, update_frames, label_hop_len_s, bin_step_deg, nb_bins):
    rows = []
    for segment_idx, yaw_deg in enumerate(yaw_deg_sequence):
        yaw_deg = wrap_angle_deg(yaw_deg)
        start_label_frame = int(segment_idx) * int(update_frames)
        rows.append(
            {
                "file_id": file_id,
                "segment_idx": int(segment_idx),
                "start_label_frame": int(start_label_frame),
                "start_time_s": float(start_label_frame) * float(label_hop_len_s),
                "duration_frames": int(update_frames),
                "yaw_rad": float(np.deg2rad(yaw_deg)),
                "yaw_deg": float(yaw_deg),
                "yaw_bin": int(yaw_deg_to_bin(yaw_deg, bin_step_deg, nb_bins)),
            }
        )
    return rows


def _iter_target_files(feature_cls, allowed_file_ids=None):
    allowed = None if not allowed_file_ids else set(allowed_file_ids)
    for file_id, wav_path in feature_cls._iter_audio_files():
        if allowed is not None and file_id not in allowed:
            continue
        yield file_id, wav_path


def _segment_count_from_frames(nb_label_frames, update_frames):
    if nb_label_frames <= 0:
        return 0
    return int(math.ceil(float(nb_label_frames) / float(update_frames)))


def generate_fixed_rollout_dir(
    teacher_task_id,
    dataset_root,
    feat_label_dir,
    output_dir,
    yaw_deg,
    subset_manifest_path="",
):
    feature_cls = make_feature_class(teacher_task_id, dataset_root, feat_label_dir, enable_oracle=False)
    feature_cls.get_frame_stats()
    params = _base_params(teacher_task_id, dataset_root, feat_label_dir)
    allowed = allowed_file_ids_from_subset(subset_manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for file_id, _ in _iter_target_files(feature_cls, allowed):
        nb_label_frames = int(feature_cls._filewise_frames[file_id][1])
        nb_segments = _segment_count_from_frames(nb_label_frames, int(params["oracle_update_frames"]))
        rows = yaw_sequence_to_rows(
            file_id=file_id,
            yaw_deg_sequence=[float(yaw_deg)] * nb_segments,
            update_frames=int(params["oracle_update_frames"]),
            label_hop_len_s=float(params["label_hop_len_s"]),
            bin_step_deg=float(params["teacher_yaw_bin_step_deg"]),
            nb_bins=int(math.ceil(360.0 / float(params["teacher_yaw_bin_step_deg"]))),
        )
        write_rollout_csv(output_dir / f"{file_id}.csv", rows)
    return str(output_dir)


def generate_oracle_rollout_dir(
    teacher_task_id,
    dataset_root,
    feat_label_dir,
    output_dir,
    subset_manifest_path="",
):
    feature_cls = make_feature_class(teacher_task_id, dataset_root, feat_label_dir, enable_oracle=True)
    params = _base_params(teacher_task_id, dataset_root, feat_label_dir)
    allowed = allowed_file_ids_from_subset(subset_manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    update_frames = int(params["oracle_update_frames"])
    bin_step_deg = float(params["teacher_yaw_bin_step_deg"])
    nb_bins = int(math.ceil(360.0 / bin_step_deg))
    for file_id, _ in _iter_target_files(feature_cls, allowed):
        yaw_label = np.asarray(feature_cls._compute_oracle_yaw_label(file_id, None), dtype=np.float32)
        yaw_deg_sequence = []
        for start_frame in range(0, len(yaw_label), update_frames):
            yaw_deg_sequence.append(float(np.rad2deg(yaw_label[start_frame])))
        rows = yaw_sequence_to_rows(
            file_id=file_id,
            yaw_deg_sequence=yaw_deg_sequence,
            update_frames=update_frames,
            label_hop_len_s=float(params["label_hop_len_s"]),
            bin_step_deg=bin_step_deg,
            nb_bins=nb_bins,
        )
        write_rollout_csv(output_dir / f"{file_id}.csv", rows)
    return str(output_dir)


def _nearest_candidate_yaw(target_yaw_deg, candidate_yaws_deg):
    candidate_yaws_deg = np.asarray(candidate_yaws_deg, dtype=np.float32)
    diffs = np.asarray([abs(wrap_angle_deg(target_yaw_deg - cand)) for cand in candidate_yaws_deg], dtype=np.float32)
    return float(candidate_yaws_deg[int(np.argmin(diffs))])


def generate_heuristic_rollout_dir(
    teacher_task_id,
    dataset_root,
    feat_label_dir,
    output_dir,
    subset_manifest_path="",
    candidate_yaws_deg=DEFAULT_ACTION_YAWS_DEG,
    hold_deadband_deg=15.0,
):
    feature_cls = make_feature_class(teacher_task_id, dataset_root, feat_label_dir, enable_oracle=False)
    feature_cls.get_frame_stats()
    params = _base_params(teacher_task_id, dataset_root, feat_label_dir)
    allowed = allowed_file_ids_from_subset(subset_manifest_path)
    update_frames = int(params["oracle_update_frames"])
    feat_frames_per_label = max(1, int(round(feature_cls._label_hop_len / float(feature_cls._hop_len))))
    bin_step_deg = float(params["teacher_yaw_bin_step_deg"])
    nb_bins = int(math.ceil(360.0 / bin_step_deg))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file_id, wav_path in _iter_target_files(feature_cls, allowed):
        audio, _ = feature_cls._load_audio(wav_path)
        nb_feat_frames = int(len(audio) / float(feature_cls._hop_len))
        spec = feature_cls._spectrogram(audio, nb_feat_frames)
        nb_label_frames = int(feature_cls._filewise_frames[file_id][1])
        yaw_deg_sequence = []
        prev_yaw_deg = 0.0
        for start_label_frame in range(0, nb_label_frames, update_frames):
            duration_frames = min(update_frames, nb_label_frames - start_label_frame)
            start_feat = int(start_label_frame) * feat_frames_per_label
            expected_feat_frames = int(duration_frames) * feat_frames_per_label
            spec_seg = spec[start_feat:start_feat + expected_feat_frames]
            if spec_seg.shape[0] == 0:
                yaw_deg_sequence.append(prev_yaw_deg)
                continue
            _, _, dom_doa, _ = compute_segment_observation(
                feature_cls=feature_cls,
                spec_seg=spec_seg,
                nb_bins=nb_bins,
                bin_step_deg=bin_step_deg,
            )
            dom_yaw_deg = float(np.rad2deg(np.arctan2(float(dom_doa[0]), float(dom_doa[1]) + EPS)))
            nearest = _nearest_candidate_yaw(dom_yaw_deg, candidate_yaws_deg)
            if abs(wrap_angle_deg(nearest - prev_yaw_deg)) <= float(hold_deadband_deg):
                nearest = prev_yaw_deg
            yaw_deg_sequence.append(nearest)
            prev_yaw_deg = nearest
        rows = yaw_sequence_to_rows(
            file_id=file_id,
            yaw_deg_sequence=yaw_deg_sequence,
            update_frames=update_frames,
            label_hop_len_s=float(params["label_hop_len_s"]),
            bin_step_deg=bin_step_deg,
            nb_bins=nb_bins,
        )
        write_rollout_csv(output_dir / f"{file_id}.csv", rows)
    return str(output_dir)

