#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEFAULT_SELD_PYTHON="/home/hdavidkim/miniconda3/envs/seld/bin/python"
if [[ -x "$DEFAULT_SELD_PYTHON" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_SELD_PYTHON}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi
MANIFEST="${MANIFEST:-today_offline_20260429/metadata/task914_synthetic_mixtures/synthetic_eval_manifest.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-physical_seld_results_runs_914/synthetic_mixture_yaw_eval}"
WORK_ROOT="${WORK_ROOT:-today_offline_20260429/work/task914_synthetic_mixture_yaw_eval}"

"$PYTHON_BIN" run_430_yaw_control_eval.py \
  --manifest "$MANIFEST" \
  --output-root "$OUTPUT_ROOT" \
  --work-root "$WORK_ROOT" \
  --sed-root physical_seld_results_runs_909/430_yaw_augmented_sed_gate \
  --doa-root physical_seld_results_runs_909/430_yaw_augmented_doa \
  --scenario-filter all \
  --eval-takes 1,2,3 \
  --clean \
  "$@"
