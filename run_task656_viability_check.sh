#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
SWITCH_COST="${SWITCH_COST:-0.005}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_EPOCHS="${MAX_EPOCHS:-1}"
LR="${LR:-1e-3}"
SANITY_VARIANT="${SANITY_VARIANT:-soft_success_score}"
SANITY_THRESHOLD="${SANITY_THRESHOLD:-0.25}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

RUN_MODE=smoke \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="smoke_t${TEACHER_TASK_ID}" \
DEVICE_ARG="$DEVICE_ARG" \
SWITCH_COST="$SWITCH_COST" \
./build_task656_targets.sh

RUN_MODE=smallval \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="smallval_t${TEACHER_TASK_ID}" \
DEVICE_ARG="$DEVICE_ARG" \
SWITCH_COST="$SWITCH_COST" \
./build_task656_targets.sh

TEACHER_TASK_ID="$TEACHER_TASK_ID" \
VARIANT="$SANITY_VARIANT" \
TARGET_JOB_ID="smoke_t${TEACHER_TASK_ID}" \
DEVICE_ARG="$DEVICE_ARG" \
BATCH_SIZE="$BATCH_SIZE" \
MAX_EPOCHS="$MAX_EPOCHS" \
LR="$LR" \
THRESHOLD="$SANITY_THRESHOLD" \
./train_task656_sanity.sh

"${PYTHON_BIN[@]}" task656_pipeline.py package --teacher-task-id "$TEACHER_TASK_ID"
