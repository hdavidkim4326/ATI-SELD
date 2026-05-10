from pathlib import Path

import numpy as np
import torch

import ati_infer
import parameters
import seldnet_model
from cls_feature_class import FeatureClass
from physical_offline.l3_eval import pick_device


def compare_clip_pair(
    teacher_task_id,
    dataset_root,
    feat_label_dir,
    reference_file_id,
    comparison_file_id,
    model_dir="",
    device="auto",
):
    params = parameters.get_params(str(teacher_task_id))
    params["dataset_dir"] = str(Path(dataset_root).resolve())
    params["feat_label_dir"] = str(Path(feat_label_dir).resolve())
    params["l2_enable"] = False
    if model_dir:
        params["model_dir"] = str(Path(model_dir).resolve())

    feature_cls = FeatureClass(params, is_eval=False)
    norm_dir = Path(feature_cls.get_normalized_feat_dir())
    if not norm_dir.is_dir() or not any(item.suffix == ".npy" for item in norm_dir.iterdir()):
        feature_cls.extract_all_feature()
        feature_cls.preprocess_features()
        feature_cls.extract_all_labels()

    ref_path = norm_dir / f"{reference_file_id}.npy"
    cmp_path = norm_dir / f"{comparison_file_id}.npy"
    ref_feat = np.load(ref_path)
    cmp_feat = np.load(cmp_path)
    min_frames = min(ref_feat.shape[0], cmp_feat.shape[0])
    ref_feat = ref_feat[:min_frames]
    cmp_feat = cmp_feat[:min_frames]

    ref_flat = ref_feat.reshape(-1)
    cmp_flat = cmp_feat.reshape(-1)
    feat_cos = float(np.dot(ref_flat, cmp_flat) / (np.linalg.norm(ref_flat) * np.linalg.norm(cmp_flat) + 1e-8))
    feat_mae = float(np.mean(np.abs(ref_feat - cmp_feat)))

    device_obj = pick_device(device)
    seq_ref = ati_infer._load_feature_sequences(str(ref_path), params["feature_sequence_length"], feature_cls.get_nb_mel_bins())
    seq_cmp = ati_infer._load_feature_sequences(str(cmp_path), params["feature_sequence_length"], feature_cls.get_nb_mel_bins())
    data_in = (1, seq_ref.shape[1], seq_ref.shape[2], seq_ref.shape[3])
    out_dim = params["unique_classes"] * 3 * 4 if params["multi_accdoa"] else params["unique_classes"] * 4
    data_out = (1, params["label_sequence_length"], out_dim)
    model = seldnet_model.SeldModel(data_in, data_out, params).to(device_obj)
    model_path = Path(params["model_dir"]) / (
        f"{teacher_task_id}_oracle{teacher_task_id}_{params['mode']}_split0_"
        f"{'multiaccdoa' if params['multi_accdoa'] else 'accdoa'}_{params['dataset']}_model.h5"
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    out_ref = ati_infer._run_model(model, seq_ref, device_obj)
    out_cmp = ati_infer._run_model(model, seq_cmp, device_obj)
    min_seq = min(out_ref.shape[0], out_cmp.shape[0])
    out_ref = out_ref[:min_seq]
    out_cmp = out_cmp[:min_seq]
    out_mse = float(np.mean((out_ref - out_cmp) ** 2))
    out_mae = float(np.mean(np.abs(out_ref - out_cmp)))
    return {
        "reference_file_id": reference_file_id,
        "comparison_file_id": comparison_file_id,
        "feature_frame_count": int(min_frames),
        "feature_mae": feat_mae,
        "feature_cosine": feat_cos,
        "model_output_mse": out_mse,
        "model_output_mae": out_mae,
        "reference_feature_path": str(ref_path),
        "comparison_feature_path": str(cmp_path),
        "model_path": str(model_path),
    }

