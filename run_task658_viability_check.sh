#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_EPOCHS="${MAX_EPOCHS:-1}"
LR="${LR:-1e-3}"
THRESHOLD="${THRESHOLD:-0.2}"

RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" ./build_task658_targets.sh

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

BEST_VARIANT="$(${PYTHON_BIN[@]} -c "import csv; rows=list(csv.DictReader(open('results_l2/task658_targets/smoke_t${TEACHER_TASK_ID}/target_variant_stats.csv'))); rows=[r for r in rows if r['variant'] != 'soft_action_refined_ref']; rows=[r for r in rows if int(r['train_success_count']) > 0 and int(r['val_success_count']) > 0]; rows.sort(key=lambda r: (float(r['val_weighted_failure_overlap']), float(r['train_weighted_failure_overlap']), -int(r['train_success_count']), -float(r['train_mean_success_label']))); print(rows[0]['variant'] if rows else '')")"

if [[ -n "$BEST_VARIANT" ]]; then
  TEACHER_TASK_ID="$TEACHER_TASK_ID" VARIANT="$BEST_VARIANT" TARGET_JOB_ID="smoke_t${TEACHER_TASK_ID}" DEVICE_ARG="$DEVICE_ARG" BATCH_SIZE="$BATCH_SIZE" MAX_EPOCHS="$MAX_EPOCHS" LR="$LR" THRESHOLD="$THRESHOLD" ./train_task658_sanity.sh
fi

"${PYTHON_BIN[@]}" task658_pipeline.py package --teacher-task-id "$TEACHER_TASK_ID"
