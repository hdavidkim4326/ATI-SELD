#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

JOB_ID=${JOB_ID:-task850_smallval_dualv1distill_t612}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
CONDA_ENV=${CONDA_ENV:-seld}
LIVE_OUTPUT=${LIVE_OUTPUT:-1}
DEVICE_ARG=${DEVICE_ARG:-auto}

CHECKPOINT_PATH=${CHECKPOINT_PATH:-results_l2/task850_models/${JOB_ID}/best.pt}
DUAL_TEACHER_PATH=${DUAL_TEACHER_PATH:-results_l2/task850_dual_teacher/task850_smallval_dual_oracle_t${TEACHER_TASK_ID}/teacher.pt}
SIMULATOR_PATH=${SIMULATOR_PATH:-results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}_strongabs/simulator.pt}
EVAL_ROOT=${EVAL_ROOT:-results_l2/task850_diag/${JOB_ID}}
SUMMARY_JSON=${SUMMARY_JSON:-${EVAL_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${EVAL_ROOT}/summary.md}
RESULTS_CSV=${RESULTS_CSV:-${EVAL_ROOT}/results.csv}
BUDGET_TARGETS=${BUDGET_TARGETS:-0.05,0.10,0.20}
SEED=${SEED:-7}

CONDA_RUN_ARGS=(-n "${CONDA_ENV}")
if [[ "${LIVE_OUTPUT}" == "1" ]]; then
  CONDA_RUN_ARGS+=(--no-capture-output)
fi

mkdir -p "${EVAL_ROOT}"

conda run "${CONDA_RUN_ARGS[@]}" python task850_diagnostics.py \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --dual-teacher-path "${DUAL_TEACHER_PATH}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --evaluator-job-id "oracle612" \
  --device "${DEVICE_ARG}" \
  --eval-root "${EVAL_ROOT}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --results-csv "${RESULTS_CSV}" \
  --split-name "smallval" \
  --budget-targets "${BUDGET_TARGETS}" \
  --seed "${SEED}"
