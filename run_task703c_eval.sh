#!/usr/bin/env bash
set -euo pipefail

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-results_l2/task703_models/task703B_h1_h128_gm0p03_cm0p02/best.pt}"
SMOKE_TARGET_PATH="${SMOKE_TARGET_PATH:-results_l2/task703_targets/task703_smoke_strict_t612/target_payload.pt}"
SMALLVAL_TARGET_PATH="${SMALLVAL_TARGET_PATH:-results_l2/task703_targets/task703_smallval_strict_t612/target_payload.pt}"
SMOKE_PLANNER_SUMMARY_JSON="${SMOKE_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/task700_smoke_t612/summary.json}"
SMALLVAL_PLANNER_SUMMARY_JSON="${SMALLVAL_PLANNER_SUMMARY_JSON:-results_l2/task700_planner/task700_smallval_t612/summary.json}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle612}"
VARIANTS="${VARIANTS:-task703C_original,task703C_rightgate,task703C_reprweak,task703C_gateglobal}"
EVAL_ROOT="${EVAL_ROOT:-policy_eval/task703c_variants}"
SWEEP_ROOT="${SWEEP_ROOT:-policy_eval/task703c_sweep}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task703c_package}"

mkdir -p "${SWEEP_ROOT}" "${OUTPUT_ROOT}" "${EVAL_ROOT}"

conda run -n seld python task703c_pipeline.py run-series \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --device "${DEVICE_ARG}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --smoke-target-path "${SMOKE_TARGET_PATH}" \
  --smallval-target-path "${SMALLVAL_TARGET_PATH}" \
  --smoke-planner-summary-json "${SMOKE_PLANNER_SUMMARY_JSON}" \
  --smallval-planner-summary-json "${SMALLVAL_PLANNER_SUMMARY_JSON}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --variants "${VARIANTS}" \
  --eval-root "${EVAL_ROOT}" \
  --sweep-root "${SWEEP_ROOT}" \
  --output-root "${OUTPUT_ROOT}"
