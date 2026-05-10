#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
VARIANT="${VARIANT:?VARIANT is required}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle612}"
RUN_SMALLVAL="${RUN_SMALLVAL:-0}"

SMOKE_JOB_ID="${SMOKE_JOB_ID:-task700_smoke_t${TEACHER_TASK_ID}}"
SMALLVAL_JOB_ID="${SMALLVAL_JOB_ID:-task700_smallval_t${TEACHER_TASK_ID}}"
DISTILL_ROOT="${DISTILL_ROOT:-results_l2/task701_distill/${VARIANT}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${DISTILL_ROOT}/best.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${DISTILL_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${DISTILL_ROOT}/summary.md}"
EVAL_ROOT="${EVAL_ROOT:-policy_eval/task701_${VARIANT}}"
SMOKE_TARGET_PATH="${SMOKE_TARGET_PATH:-results_l2/task700_targets/${SMOKE_JOB_ID}/target_cache.pt}"
SMALLVAL_TARGET_PATH="${SMALLVAL_TARGET_PATH:-results_l2/task700_targets/${SMALLVAL_JOB_ID}/target_cache.pt}"
CRITIC_CHECKPOINT="${CRITIC_CHECKPOINT:-results_l2/task700_critic/${SMOKE_JOB_ID}/best.pt}"
SMOKE_PLANNER_SUMMARY_JSON="${SMOKE_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/${SMOKE_JOB_ID}/summary.json}"
SMALLVAL_PLANNER_SUMMARY_JSON="${SMALLVAL_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/${SMALLVAL_JOB_ID}/summary.json}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

SMALLVAL_ARGS=()
if [[ "$RUN_SMALLVAL" == "1" ]]; then
  SMALLVAL_ARGS+=(--smallval-target-path "$SMALLVAL_TARGET_PATH")
  SMALLVAL_ARGS+=(--smallval-planner-summary-json "$SMALLVAL_PLANNER_SUMMARY_JSON")
fi

mkdir -p "$(dirname "$CHECKPOINT_PATH")" "$(dirname "$SUMMARY_JSON")" "$EVAL_ROOT"

"${PYTHON_BIN[@]}" task701_pipeline.py train-eval \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variant "$VARIANT" \
  --device "$DEVICE_ARG" \
  --hidden-dim "$HIDDEN_DIM" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --evaluator-job-id "$EVALUATOR_JOB_ID" \
  --smoke-target-path "$SMOKE_TARGET_PATH" \
  --critic-checkpoint "$CRITIC_CHECKPOINT" \
  --smoke-planner-summary-json "$SMOKE_PLANNER_SUMMARY_JSON" \
  --checkpoint-path "$CHECKPOINT_PATH" \
  --eval-root "$EVAL_ROOT" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  "${SMALLVAL_ARGS[@]}"
