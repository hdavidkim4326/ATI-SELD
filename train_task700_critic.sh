#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task700_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_EPOCHS="${MAX_EPOCHS:-8}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
RANK_WEIGHT="${RANK_WEIGHT:-0.25}"
PAIR_MARGIN="${PAIR_MARGIN:-0.01}"
HORIZON="${HORIZON:-3}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

TARGET_PATH="${TARGET_PATH:-results_l2/task700_targets/${JOB_ID}/target_cache.pt}"
CRITIC_DIR="${CRITIC_DIR:-results_l2/task700_critic/${JOB_ID}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CRITIC_DIR}/best.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${CRITIC_DIR}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${CRITIC_DIR}/summary.md}"
PER_ACTION_RANK_CORR_CSV="${PER_ACTION_RANK_CORR_CSV:-${CRITIC_DIR}/per_action_rank_corr.csv}"
CRITIC_CALIBRATION_CSV="${CRITIC_CALIBRATION_CSV:-${CRITIC_DIR}/critic_calibration.csv}"

"${PYTHON_BIN[@]}" task700_pipeline.py train-critic \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --target-path "$TARGET_PATH" \
  --device "$DEVICE_ARG" \
  --hidden-dim "$HIDDEN_DIM" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --rank-weight "$RANK_WEIGHT" \
  --pair-margin "$PAIR_MARGIN" \
  --horizon "$HORIZON" \
  --checkpoint-path "$CHECKPOINT_PATH" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --per-action-rank-corr-csv "$PER_ACTION_RANK_CORR_CSV" \
  --critic-calibration-csv "$CRITIC_CALIBRATION_CSV"
