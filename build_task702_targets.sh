#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
TAU_POS="${TAU_POS:-0.01}"
TAU_NEG="${TAU_NEG:-0.01}"
HORIZONS="${HORIZONS:-1,3}"
JOB_ID="${JOB_ID:-task702_${RUN_MODE}_t${TEACHER_TASK_ID}}"

TASK700_JOB_ID="${TASK700_JOB_ID:-task700_${RUN_MODE}_t${TEACHER_TASK_ID}}"
TASK700_TARGET_PATH="${TASK700_TARGET_PATH:-results_l2/task700_targets/${TASK700_JOB_ID}/target_cache.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task702_targets/${JOB_ID}}"
OUTPUT_PATH="${OUTPUT_PATH:-${OUTPUT_ROOT}/target_payload.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${OUTPUT_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${OUTPUT_ROOT}/summary.md}"
CLASS_DISTRIBUTION_CSV="${CLASS_DISTRIBUTION_CSV:-${OUTPUT_ROOT}/class_distribution.csv}"
COVERAGE_CSV="${COVERAGE_CSV:-${OUTPUT_ROOT}/good_set_coverage.csv}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

mkdir -p "$OUTPUT_ROOT"
"${PYTHON_BIN[@]}" task702_pipeline.py build-targets \
  --task700-target-path "$TASK700_TARGET_PATH" \
  --output-path "$OUTPUT_PATH" \
  --tau-pos "$TAU_POS" \
  --tau-neg "$TAU_NEG" \
  --horizons "$HORIZONS" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --class-distribution-csv "$CLASS_DISTRIBUTION_CSV" \
  --coverage-csv "$COVERAGE_CSV"
