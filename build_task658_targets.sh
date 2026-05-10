#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-${RUN_MODE}_t${TEACHER_TASK_ID}}"
SOURCE_JOB_ID="${SOURCE_JOB_ID:-${RUN_MODE}_t${TEACHER_TASK_ID}}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

SOURCE_PAYLOAD_PATH="${SOURCE_PAYLOAD_PATH:-results_l2/task657_targets/${SOURCE_JOB_ID}/targets.pt}"
OUT_DIR="results_l2/task658_targets/${JOB_ID}"
mkdir -p "$OUT_DIR"

"${PYTHON_BIN[@]}" task658_pipeline.py build_targets \
  --run-mode "$RUN_MODE" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --source-payload-path "$SOURCE_PAYLOAD_PATH" \
  --output-path "${OUT_DIR}/targets.pt" \
  --summary-json "${OUT_DIR}/summary.json" \
  --summary-md "${OUT_DIR}/summary.md" \
  --variant-stats-csv "${OUT_DIR}/target_variant_stats.csv" \
  --coverage-csv "${OUT_DIR}/train_val_coverage.csv" \
  --action-distribution-csv "${OUT_DIR}/action_distribution.csv" \
  --file-distribution-csv "${OUT_DIR}/file_distribution.csv" \
  --overlap-csv "${OUT_DIR}/success_failure_overlap.csv" \
  --example-cases-csv "${OUT_DIR}/example_cases.csv" \
  --scaling-csv "${OUT_DIR}/action_conditional_scaling.csv" \
  --bucket-breakdown-csv "${OUT_DIR}/per_action_bucket_breakdown.csv"
