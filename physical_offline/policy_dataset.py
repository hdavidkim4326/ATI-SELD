import json
import math
from pathlib import Path
from time import strftime

import torch

import parameters
from build_task63_dataset import (
    TASK640_HOLD_NEAR_BEST_MARGIN,
    TASK640_PATCH_SEGMENTS,
    Task635LocalEvaluator,
    augment_task640_targets,
    build_file_entry,
    iter_audio_files,
    load_teacher_rows,
    task636_action_metadata,
)
from cls_feature_class import FeatureClass
from physical_offline.constants import DEFAULT_ACTION_YAWS_DEG


def _subset_ids(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    file_ids = []
    for key in ("all_file_ids", "file_ids", "files", "train_file_ids", "val_file_ids"):
        value = payload.get(key, [])
        if isinstance(value, list):
            file_ids.extend(value)
    return sorted({str(item) for item in file_ids})


def _ensure_reference_artifacts(feature_cls):
    norm_dir = Path(feature_cls.get_normalized_feat_dir())
    label_dir = Path(feature_cls.get_label_dir())
    weights_path = Path(feature_cls.get_normalized_wts_file())
    need_build = (
        not norm_dir.is_dir()
        or not any(item.suffix == ".npy" for item in norm_dir.iterdir())
        or not label_dir.is_dir()
        or not any(item.suffix == ".npy" for item in label_dir.iterdir())
        or not weights_path.is_file()
    )
    if need_build:
        feature_cls.extract_all_feature()
        feature_cls.preprocess_features()
        feature_cls.extract_all_labels()


def build_task640_policy_dataset(
    teacher_task_id,
    dataset_root,
    feat_label_dir,
    oracle_rollout_dir,
    output_path,
    subset_manifest_path="",
    l3_prior_dir="",
    evaluator_job_id="",
    action_yaw_degs=DEFAULT_ACTION_YAWS_DEG,
    patch_segments=TASK640_PATCH_SEGMENTS,
    hold_near_best_margin=TASK640_HOLD_NEAR_BEST_MARGIN,
    overwrite=False,
):
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists. Use --overwrite to rebuild.")

    params = parameters.get_params(str(teacher_task_id))
    params["dataset_dir"] = str(Path(dataset_root).resolve())
    params["feat_label_dir"] = str(Path(feat_label_dir).resolve())
    params["teacher_export_enable"] = False
    if l3_prior_dir:
        params["l3_prior_dir"] = str(Path(l3_prior_dir).resolve())

    feature_cls = FeatureClass(params, is_eval=False)
    _ensure_reference_artifacts(feature_cls)
    if l3_prior_dir:
        feature_cls._l3_prior_csv_by_file = feature_cls._index_l3_prior_csv_files()
        feature_cls._l3_prior_cache = {}

    evaluator = Task635LocalEvaluator(
        feature_cls=feature_cls,
        teacher_task_id=str(teacher_task_id),
        evaluator_job_id=str(evaluator_job_id or f"oracle{teacher_task_id}"),
        device_arg="auto",
    )
    action_meta = task636_action_metadata(action_yaw_degs)
    bin_step_deg = float(params.get("teacher_yaw_bin_step_deg", 10.0))
    nb_bins = max(1, int(math.ceil(360.0 / bin_step_deg)))
    allowed_ids = _subset_ids(subset_manifest_path)
    allowed_set = None if not allowed_ids else set(allowed_ids)

    files_payload = {}
    for file_id, wav_path in iter_audio_files(feature_cls):
        if allowed_set is not None and file_id not in allowed_set:
            continue
        teacher_csv = Path(oracle_rollout_dir).resolve() / f"{file_id}.csv"
        if not teacher_csv.is_file():
            raise FileNotFoundError(f"missing oracle rollout csv for {file_id}: {teacher_csv}")
        teacher_rows = load_teacher_rows(str(teacher_csv))
        l3_preds = feature_cls._load_l3_preds_for_file(file_id) if l3_prior_dir else None
        file_entry, spec_full = build_file_entry(
            feature_cls=feature_cls,
            file_id=file_id,
            wav_path=wav_path,
            teacher_rows=teacher_rows,
            nb_bins=nb_bins,
            bin_step_deg=bin_step_deg,
            l3_preds=l3_preds,
        )
        desc_file = feature_cls._load_gt_desc_cartesian_for_file(file_id)
        file_entry = augment_task640_targets(
            file_entry=file_entry,
            feature_cls=feature_cls,
            spec_full=spec_full,
            desc_file=desc_file,
            evaluator=evaluator,
            nb_bins=nb_bins,
            bin_step_deg=bin_step_deg,
            action_meta=action_meta,
            patch_segments=patch_segments,
            hold_near_best_margin=hold_near_best_margin,
        )
        files_payload[file_id] = file_entry

    payload = {
        "meta": {
            "teacher_task_id": str(teacher_task_id),
            "teacher_action_dir": str(Path(oracle_rollout_dir).resolve()),
            "subset_manifest_path": str(Path(subset_manifest_path).resolve()) if subset_manifest_path else "",
            "update_frames": int(params["oracle_update_frames"]),
            "label_hop_len_s": float(params["label_hop_len_s"]),
            "hop_len_s": float(params["hop_len_s"]),
            "bin_step_deg": float(bin_step_deg),
            "nb_bins": int(nb_bins),
            "neutral_bin": int(nb_bins // 2),
            "l3_conf_available": bool(l3_prior_dir),
            "task640_available": True,
            "task640_action_names": list(action_meta["names"]),
            "task640_action_yaw_deg": list(action_meta["yaw_deg"]),
            "task640_action_yaw_rad": list(action_meta["yaw_rad"]),
            "task640_action_is_hold": list(action_meta["is_hold"]),
            "task640_action_count": int(len(action_meta["names"])),
            "task640_prev_yaw_deg": list(action_meta["yaw_deg"][1:]),
            "task640_prev_yaw_rad": list(action_meta["yaw_rad"][1:]),
            "task640_patch_segments": int(patch_segments),
            "task640_hold_near_best_margin": float(hold_near_best_margin),
            "task640_switch_cost_default": 0.001,
            "created_at": strftime("%Y-%m-%d %H:%M:%S"),
        },
        "files": files_payload,
    }
    torch.save(payload, output_path)
    return str(output_path)

