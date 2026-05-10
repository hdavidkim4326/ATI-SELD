from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_AUDIO_SUBDIR = "dev-train-physical"
DEFAULT_METADATA_SUBDIR = "dev-train-physical"

DEFAULT_FIXED_YAWS_DEG = (-60.0, -30.0, 0.0, 30.0, 60.0)
DEFAULT_DIAGNOSTIC_YAWS_DEG = (-15.0, 15.0)
DEFAULT_ACTION_YAWS_DEG = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)

DEFAULT_TASK702_VARIANT = "cls_h1_h128_selectorA"

REQUIRED_CLIP_FIELDS = (
    "clip_id",
    "raw_audio_path",
    "room_id",
    "scene_type",
    "mic_id",
    "foa_format",
    "yaw_recorded_deg",
    "repeat_id",
)

REQUIRED_EVENT_FIELDS = (
    "clip_id",
    "onset_sec",
    "offset_sec",
    "class_idx",
    "source_id",
    "azimuth_deg",
    "elevation_deg",
    "distance_m",
)

EXPERIMENT_LAYOUT = {
    "dataset_root": "dataset",
    "feat_label_root": "cache/seld_feat_label",
    "manifests_root": "manifests",
    "rollouts_root": "rollouts",
    "eval_root": "eval",
    "reports_root": "reports",
    "calibration_root": "calibration",
}

