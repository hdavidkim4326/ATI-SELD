#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task830c_abstain_hard_state_a_smoke_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
RUN_SMALLVAL=${RUN_SMALLVAL:-0}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--30,0,30}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-1.0}
SAMPLED_SEED=${SAMPLED_SEED:-19}
ANALYSIS_STEPS=${ANALYSIS_STEPS:-3}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

TRAIN_ROOT=${TRAIN_ROOT:-results_l2/task830_bandit/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${TRAIN_ROOT}/best.pt}
EVAL_ROOT=${EVAL_ROOT:-policy_eval/task830_bandit_${JOB_ID}}

mkdir -p "${EVAL_ROOT}"

EXTRA_ARGS=()
if [[ "${RUN_SMALLVAL}" == "1" ]]; then
  EXTRA_ARGS+=(--run-smallval)
fi

conda run -n "${CONDA_ENV}" python task830_pipeline.py eval \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --sample-temperature "${SAMPLE_TEMPERATURE}" \
  --sampled-seed "${SAMPLED_SEED}" \
  --analysis-steps "${ANALYSIS_STEPS}" \
  --eval-root "${EVAL_ROOT}" \
  --summary-json "${EVAL_ROOT}/summary.json" \
  --summary-md "${EVAL_ROOT}/summary.md" \
  --results-csv "${EVAL_ROOT}/results.csv" \
  --file-delta-csv "${EVAL_ROOT}/file_delta.csv" \
  --seed "${SEED}" \
  "${EXTRA_ARGS[@]}"
