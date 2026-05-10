#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task801_smoke_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
RUN_SMALLVAL=${RUN_SMALLVAL:-0}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

TRAIN_ROOT=${TRAIN_ROOT:-results_l2/task801_rl/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${TRAIN_ROOT}/best.pt}
EVAL_ROOT=${EVAL_ROOT:-policy_eval/task801_rlonly_${JOB_ID}}
SUMMARY_JSON=${SUMMARY_JSON:-${EVAL_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${EVAL_ROOT}/summary.md}
RESULTS_CSV=${RESULTS_CSV:-${EVAL_ROOT}/results.csv}

mkdir -p "${EVAL_ROOT}"

EXTRA_ARGS=()
if [[ "${RUN_SMALLVAL}" == "1" ]]; then
  EXTRA_ARGS+=(--run-smallval)
fi

conda run -n "${CONDA_ENV}" python task801_pipeline.py eval \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --eval-root "${EVAL_ROOT}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --results-csv "${RESULTS_CSV}" \
  --seed "${SEED}" \
  "${EXTRA_ARGS[@]}"
