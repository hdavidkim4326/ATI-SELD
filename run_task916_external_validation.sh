#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-/home/hdavidkim/miniconda3/envs/seld/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export CUDA_VISIBLE_DEVICES

"$PYTHON_BIN" prepare_task916_synthetic_split.py --clean

"$PYTHON_BIN" run_430_yaw_control_eval.py \
  --manifest today_offline_20260429/metadata/task916_synthetic_mixtures/synthetic_eval_manifest.csv \
  --output-root physical_seld_results_runs_916/external_synthetic_yaw_eval \
  --work-root today_offline_20260429/work/task916_external_synthetic_yaw_eval \
  --sed-root physical_seld_results_runs_909/430_yaw_augmented_sed_gate \
  --doa-root physical_seld_results_runs_909/430_yaw_augmented_doa \
  --scenario-filter all \
  --eval-takes 1,2,3 \
  --clean

"$PYTHON_BIN" train_task912_frame_feature_selector.py \
  --yaw-sweep-rows physical_seld_results_runs_916/external_synthetic_yaw_eval/yaw_sweep_rows.csv \
  --control-file-summary physical_seld_results_runs_916/external_synthetic_yaw_eval/control_file_summary.csv \
  --prepared-manifest physical_seld_results_runs_916/external_synthetic_yaw_eval/prepared_yaw_manifest.csv \
  --feature-dir today_offline_20260429/work/task916_external_synthetic_yaw_eval/cache/seld_feat_label/foa_eval_norm \
  --sed-root physical_seld_results_runs_909/430_yaw_augmented_sed_gate \
  --doa-root physical_seld_results_runs_909/430_yaw_augmented_doa \
  --output-root physical_seld_results_runs_916/external_synthetic_frame_features \
  --rebuild-frame-features \
  --device cuda

"$PYTHON_BIN" eval_task914_static_task913_k4.py \
  --eval-yaw-sweep-rows physical_seld_results_runs_916/external_synthetic_yaw_eval/yaw_sweep_rows.csv \
  --eval-control-file-summary physical_seld_results_runs_916/external_synthetic_yaw_eval/control_file_summary.csv \
  --eval-frame-features physical_seld_results_runs_916/external_synthetic_frame_features/task912_frame_features.csv \
  --output-root physical_seld_results_runs_916/static_task913_k4_on_external_synthetic

"$PYTHON_BIN" eval_task915_synthetic_guard.py \
  --base-predictions physical_seld_results_runs_916/static_task913_k4_on_external_synthetic/task914_static_task913_k4_file_predictions.csv \
  --frame-features physical_seld_results_runs_916/external_synthetic_frame_features/task912_frame_features.csv \
  --output-root physical_seld_results_runs_916/external_synthetic_guard

"$PYTHON_BIN" summarize_task916_external_validation.py
