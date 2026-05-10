#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
VARIANT="${VARIANT:?VARIANT is required}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
BATCH_SIZE="${BATCH_SIZE:-512}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle612}"
RUN_SMALLVAL="${RUN_SMALLVAL:-0}"

SMOKE_TARGET_JOB_ID="${SMOKE_TARGET_JOB_ID:-task702_smoke_t${TEACHER_TASK_ID}}"
SMALLVAL_TARGET_JOB_ID="${SMALLVAL_TARGET_JOB_ID:-task702_smallval_t${TEACHER_TASK_ID}}"
SMOKE_TARGET_PATH="${SMOKE_TARGET_PATH:-results_l2/task702_targets/${SMOKE_TARGET_JOB_ID}/target_payload.pt}"
SMALLVAL_TARGET_PATH="${SMALLVAL_TARGET_PATH:-results_l2/task702_targets/${SMALLVAL_TARGET_JOB_ID}/target_payload.pt}"
SMOKE_PLANNER_SUMMARY_JSON="${SMOKE_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/task700_smoke_t${TEACHER_TASK_ID}/summary.json}"
SMALLVAL_PLANNER_SUMMARY_JSON="${SMALLVAL_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/task700_smallval_t${TEACHER_TASK_ID}/summary.json}"
CLASSIFIER_ROOT="${CLASSIFIER_ROOT:-results_l2/task702_classifier/${VARIANT}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CLASSIFIER_ROOT}/best.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${CLASSIFIER_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${CLASSIFIER_ROOT}/summary.md}"
EVAL_ROOT="${EVAL_ROOT:-policy_eval/task702_${VARIANT}}"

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

mkdir -p "$(dirname "$CHECKPOINT_PATH")" "$EVAL_ROOT"
"${PYTHON_BIN[@]}" task702_pipeline.py train-eval \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variant "$VARIANT" \
  --device "$DEVICE_ARG" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --evaluator-job-id "$EVALUATOR_JOB_ID" \
  --smoke-target-path "$SMOKE_TARGET_PATH" \
  --smoke-planner-summary-json "$SMOKE_PLANNER_SUMMARY_JSON" \
  --checkpoint-path "$CHECKPOINT_PATH" \
  --eval-root "$EVAL_ROOT" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  "${SMALLVAL_ARGS[@]}"

cp "$SUMMARY_JSON" "$EVAL_ROOT/summary.json"
cp "$SUMMARY_MD" "$EVAL_ROOT/summary.md"
