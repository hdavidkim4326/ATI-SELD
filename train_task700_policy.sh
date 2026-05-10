#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
HORIZON="${HORIZON:-1}"
DELTA_SCALE="${DELTA_SCALE:-1.0}"
SMOKE_JOB_ID="${SMOKE_JOB_ID:-task700_smoke_t${TEACHER_TASK_ID}}"
SMALLVAL_JOB_ID="${SMALLVAL_JOB_ID:-task700_smallval_t${TEACHER_TASK_ID}}"
TARGET_PATH="${TARGET_PATH:-results_l2/task700_targets/${SMOKE_JOB_ID}/target_cache.pt}"
SMALLVAL_TARGET_PATH="${SMALLVAL_TARGET_PATH:-results_l2/task700_targets/${SMALLVAL_JOB_ID}/target_cache.pt}"
POLICY_MODEL_ROOT="${POLICY_MODEL_ROOT:-policy_models/task700_${SMOKE_JOB_ID}}"
POLICY_EVAL_ROOT="${POLICY_EVAL_ROOT:-policy_eval/task700_${SMOKE_JOB_ID}}"
SUMMARY_JSON="${SUMMARY_JSON:-results_l2/task700_critic/${SMOKE_JOB_ID}/policy_improvement_summary.json}"
SUMMARY_MD="${SUMMARY_MD:-results_l2/task700_critic/${SMOKE_JOB_ID}/policy_improvement_summary.md}"
SMOKE_RESULTS_CSV="${SMOKE_RESULTS_CSV:-policy_eval/task700_sweep/smoke_policy_results.csv}"
SMALLVAL_RESULTS_CSV="${SMALLVAL_RESULTS_CSV:-policy_eval/task700_sweep/smallval_policy_results.csv}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

"${PYTHON_BIN[@]}" task700_pipeline.py train-policy \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --target-path "$TARGET_PATH" \
  --smallval-target-path "$SMALLVAL_TARGET_PATH" \
  --device "$DEVICE_ARG" \
  --hidden-dim "$HIDDEN_DIM" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --horizon "$HORIZON" \
  --delta-scale "$DELTA_SCALE" \
  --policy-model-root "$POLICY_MODEL_ROOT" \
  --policy-eval-root "$POLICY_EVAL_ROOT" \
  --smoke-results-csv "$SMOKE_RESULTS_CSV" \
  --smallval-results-csv "$SMALLVAL_RESULTS_CSV" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD"
