#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task700_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.005}"
GAMMA="${GAMMA:-0.9}"
HORIZONS="${HORIZONS:-1,3,5}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

FEATURE_PATH="${FEATURE_PATH:-results_l2/task700_features/${JOB_ID}/feature_bank.pt}"
if [[ ! -f "$FEATURE_PATH" ]]; then
  RUN_MODE="$RUN_MODE" TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" ./build_task700_features.sh
fi

TARGET_DIR="results_l2/task700_targets/${JOB_ID}"
OUTPUT_PATH="${OUTPUT_PATH:-${TARGET_DIR}/target_cache.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${TARGET_DIR}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${TARGET_DIR}/summary.md}"
SUMMARY_CSV="${SUMMARY_CSV:-${TARGET_DIR}/summary.csv}"

"${PYTHON_BIN[@]}" task700_pipeline.py build-targets \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --feature-path "$FEATURE_PATH" \
  --gamma "$GAMMA" \
  --horizons "$HORIZONS" \
  --output-path "$OUTPUT_PATH" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --summary-csv "$SUMMARY_CSV"
