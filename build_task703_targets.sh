#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
GATE_POS_MARGIN="${GATE_POS_MARGIN:-0.02}"
KEEP_MARGIN="${KEEP_MARGIN:-0.005}"
CHOOSER_MARGIN="${CHOOSER_MARGIN:-0.01}"
HORIZONS="${HORIZONS:-1}"
JOB_ID="${JOB_ID:-task703_${RUN_MODE}_t${TEACHER_TASK_ID}}"

TASK700_JOB_ID="${TASK700_JOB_ID:-task700_${RUN_MODE}_t${TEACHER_TASK_ID}}"
TASK700_TARGET_PATH="${TASK700_TARGET_PATH:-results_l2/task700_targets/${TASK700_JOB_ID}/target_cache.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task703_targets/${JOB_ID}}"
OUTPUT_PATH="${OUTPUT_PATH:-${OUTPUT_ROOT}/target_payload.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${OUTPUT_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${OUTPUT_ROOT}/summary.md}"
TARGET_STATS_CSV="${TARGET_STATS_CSV:-${OUTPUT_ROOT}/target_stats.csv}"
COVERAGE_CSV="${COVERAGE_CSV:-${OUTPUT_ROOT}/coverage.csv}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

mkdir -p "$OUTPUT_ROOT"
"${PYTHON_BIN[@]}" task703_pipeline.py build-targets \
  --task700-target-path "$TASK700_TARGET_PATH" \
  --output-path "$OUTPUT_PATH" \
  --gate-pos-margin "$GATE_POS_MARGIN" \
  --keep-margin "$KEEP_MARGIN" \
  --chooser-margin "$CHOOSER_MARGIN" \
  --horizons "$HORIZONS" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --target-stats-csv "$TARGET_STATS_CSV" \
  --coverage-csv "$COVERAGE_CSV"
