import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn

import cls_data_generator
import cls_feature_class
import parameters
import seldnet_model
import train_seldnet
from cls_compute_seld_results import ComputeSELDResults
from task63_policy import sanitize_tag


def pick_device(device_arg):
    if str(device_arg) != "auto":
        return torch.device(str(device_arg))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_splits_from_file_ids(file_ids):
    splits = set()
    for file_id in file_ids or []:
        text = str(file_id)
        if text.startswith("fold3_"):
            splits.add(3)
        elif text.startswith("fold4_"):
            splits.add(4)
    return sorted(splits)


class FrozenL3Evaluator:
    def __init__(
        self,
        teacher_task_id,
        dataset_root,
        feat_label_dir,
        evaluator_job_id="",
        model_dir="",
        device="auto",
        results_root="",
    ):
        self.teacher_task_id = str(teacher_task_id)
        self.dataset_root = str(Path(dataset_root).resolve())
        self.feat_label_dir = str(Path(feat_label_dir).resolve())
        self.evaluator_job_id = str(evaluator_job_id or f"oracle{self.teacher_task_id}")
        self.model_dir = str(model_dir).strip()
        self.results_root = str(Path(results_root).resolve()) if results_root else ""
        self.device = pick_device(device)

    def _base_params(self, enable_external_yaw=False, rollout_dir="", oracle_suffix_tag="", subset_file_ids=None):
        params = parameters.get_params(self.teacher_task_id)
        params["dataset_dir"] = self.dataset_root
        params["feat_label_dir"] = self.feat_label_dir
        if self.model_dir:
            params["model_dir"] = self.model_dir
        if self.results_root:
            params["dcase_output_dir"] = self.results_root
        if subset_file_ids:
            params["allowed_file_ids"] = sorted({str(item) for item in subset_file_ids})
        if enable_external_yaw:
            params["l2_enable"] = True
            params["l2_mode"] = "foa_external_yaw"
            params["yaw_action_dir"] = str(Path(rollout_dir).resolve())
            params["teacher_export_enable"] = False
            params["oracle_suffix"] = sanitize_tag(
                oracle_suffix_tag or f"physical_external_{self.teacher_task_id}"
            )
        else:
            params["l2_enable"] = False
        return params

    def ensure_reference_features(self, subset_file_ids=None):
        params = self._base_params(enable_external_yaw=False, subset_file_ids=subset_file_ids)
        feature_cls = cls_feature_class.FeatureClass(params, is_eval=False)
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
        return feature_cls.get_normalized_wts_file()

    def _load_model(self, params, data_in, data_out):
        model = seldnet_model.SeldModel(data_in, data_out, params).to(self.device)
        model_path = os.path.join(
            params["model_dir"],
            "{}_{}_{}_split0_{}_{}_model.h5".format(
                self.teacher_task_id,
                self.evaluator_job_id,
                params["mode"],
                "multiaccdoa" if params["multi_accdoa"] else "accdoa",
                params["dataset"],
            ),
        )
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        return model_path, model

    def _compute_per_file_metrics(self, score_obj, output_dir):
        rows = []
        output_dir = Path(output_dir)
        single_root = output_dir / "_single_eval"
        single_root.mkdir(parents=True, exist_ok=True)
        for csv_path in sorted(output_dir.glob("*.csv")):
            file_id = csv_path.stem
            one_dir = single_root / file_id
            one_dir.mkdir(parents=True, exist_ok=True)
            link_path = one_dir / csv_path.name
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(csv_path.resolve())
            ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(str(one_dir))
            rows.append(
                {
                    "file_id": file_id,
                    "SELD": float(seld_scr),
                    "ER": float(ER),
                    "F_score": float(F),
                    "AngularError": float(LE),
                    "DistanceError": float(DistE),
                    "RelativeDistanceError": float(RelDistE),
                    "LR": float(LR),
                }
            )
        return rows

    def evaluate_rollout_dir(
        self,
        rollout_dir,
        output_dir,
        subset_file_ids=None,
        subset_tag="physical",
        oracle_suffix_tag="",
        force_rebuild=False,
    ):
        rollout_dir = str(Path(rollout_dir).resolve())
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        normalized_wts = self.ensure_reference_features(subset_file_ids=subset_file_ids)
        eval_params = self._base_params(
            enable_external_yaw=True,
            rollout_dir=rollout_dir,
            oracle_suffix_tag=oracle_suffix_tag or f"physical_{subset_tag}",
            subset_file_ids=subset_file_ids,
        )
        eval_params["normalized_wts_file_override"] = normalized_wts

        feature_cls = cls_feature_class.FeatureClass(eval_params, is_eval=False)
        norm_dir = Path(feature_cls.get_normalized_feat_dir())
        label_dir = Path(feature_cls.get_label_dir())
        need_build = force_rebuild
        if not norm_dir.is_dir() or not any(item.suffix == ".npy" for item in norm_dir.iterdir()):
            need_build = True
        if not label_dir.is_dir() or not any(item.suffix == ".npy" for item in label_dir.iterdir()):
            need_build = True
        if need_build:
            feature_cls.extract_all_feature()
            feature_cls.preprocess_features()
            feature_cls.extract_all_labels()

        eval_splits = infer_splits_from_file_ids(subset_file_ids)
        if not eval_splits:
            eval_splits = [3, 4]

        data_gen = cls_data_generator.DataGenerator(
            params=eval_params,
            split=eval_splits,
            shuffle=False,
            per_file=True,
        )
        data_in, data_out = data_gen.get_data_sizes()
        model_path, model = self._load_model(eval_params, data_in, data_out)
        criterion = seldnet_model.MSELoss_ADPIT() if eval_params["multi_accdoa"] else nn.MSELoss()

        cls_feature_class.delete_and_create_folder(str(output_dir))
        test_loss = train_seldnet.test_epoch(
            data_gen,
            model,
            criterion,
            str(output_dir),
            eval_params,
            self.device,
        )
        score_obj = ComputeSELDResults(eval_params)
        ER, F, LE, DistE, RelDistE, LR, seld_scr, _ = score_obj.get_SELD_Results(str(output_dir))
        per_file_metrics = self._compute_per_file_metrics(score_obj, output_dir)
        return {
            "task_id": self.teacher_task_id,
            "job_id": self.evaluator_job_id,
            "model_path": model_path,
            "output_dir": str(output_dir),
            "rollout_dir": rollout_dir,
            "test_loss": float(test_loss),
            "SELD": float(seld_scr),
            "F_score": float(F),
            "AngularError": float(LE),
            "DistanceError": float(DistE),
            "RelativeDistanceError": float(RelDistE),
            "ER": float(ER),
            "LR": float(LR),
            "per_file_metrics": per_file_metrics,
        }

    def write_summary(self, path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

