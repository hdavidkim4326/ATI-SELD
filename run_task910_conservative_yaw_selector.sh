#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

YAW_SWEEP_ROWS="${YAW_SWEEP_ROWS:-physical_seld_results_runs_909/430_yaw_augmented_control_eval/yaw_sweep_rows.csv}"
CONTROL_FILE_SUMMARY="${CONTROL_FILE_SUMMARY:-physical_seld_results_runs_909/430_yaw_augmented_control_eval/control_file_summary.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-physical_seld_results_runs_910/conservative_yaw_selector}"
HOLDOUT_TAKES="${HOLDOUT_TAKES:-1,2,3}"
FALSE_CORRECTION_PENALTY="${FALSE_CORRECTION_PENALTY:-2.0}"
MIN_TRAIN_INTERVENTION_RATE="${MIN_TRAIN_INTERVENTION_RATE:-0.02}"
RIDGE_LAMBDAS="${RIDGE_LAMBDAS:-0.01,0.03,0.1,0.3,1,3,10,30,100}"
MOVEMENT_COSTS="${MOVEMENT_COSTS:-0,0.5,1,2,3,4,5,6,8,10}"
GAIN_THRESHOLDS="${GAIN_THRESHOLDS:-0,0.5,1,1.5,2,3,4,5,6,8,10}"
MARGIN_THRESHOLDS="${MARGIN_THRESHOLDS:-0,0.25,0.5,1,1.5,2,3,4,5}"

python train_task910_conservative_yaw_selector.py \
  --yaw-sweep-rows "${YAW_SWEEP_ROWS}" \
  --control-file-summary "${CONTROL_FILE_SUMMARY}" \
  --output-root "${OUTPUT_ROOT}" \
  --holdout-takes "${HOLDOUT_TAKES}" \
  --false-correction-penalty "${FALSE_CORRECTION_PENALTY}" \
  --min-train-intervention-rate "${MIN_TRAIN_INTERVENTION_RATE}" \
  --ridge-lambdas "${RIDGE_LAMBDAS}" \
  --movement-costs "${MOVEMENT_COSTS}" \
  --gain-thresholds "${GAIN_THRESHOLDS}" \
  --margin-thresholds "${MARGIN_THRESHOLDS}"
