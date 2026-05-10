#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task660_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
HORIZON="${HORIZON:-3}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

PLAN_PAYLOAD_PATH="${PLAN_PAYLOAD_PATH:-results_l2/task660_planner/${JOB_ID}/plan_payload.pt}"
MODEL_DIR="${MODEL_DIR:-policy_models/task660_${JOB_ID}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${MODEL_DIR}/best.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${MODEL_DIR}/train_summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${MODEL_DIR}/train_summary.md}"

"${PYTHON_BIN[@]}" task660_pipeline.py train \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --plan-payload-path "$PLAN_PAYLOAD_PATH" \
  --device "$DEVICE_ARG" \
  --hidden-dim "$HIDDEN_DIM" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --horizon "$HORIZON" \
  --checkpoint-path "$CHECKPOINT_PATH" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD"
