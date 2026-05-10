#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
CURRENT_YAW_CHOICES_DEG=${CURRENT_YAW_CHOICES_DEG:--90,-75,-60,-45,-30,-15,0,15,30,45,60,75,90}
PREV_ACTION_IDS=${PREV_ACTION_IDS:-0,1,2}
STATE_VARIANTS=${STATE_VARIANTS:-baseline,state_a}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task830_bandit/dataset_smoke_t${TEACHER_TASK_ID}}
CONDA_ENV=${CONDA_ENV:-seld}

mkdir -p "${OUTPUT_ROOT}"

conda run -n "${CONDA_ENV}" python task830_pipeline.py build-dataset \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --simulator-path "results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --current-yaw-choices-deg="${CURRENT_YAW_CHOICES_DEG}" \
  --prev-action-ids "${PREV_ACTION_IDS}" \
  --state-variants "${STATE_VARIANTS}" \
  --dataset-npz "${OUTPUT_ROOT}/dataset.npz" \
  --metadata-csv "${OUTPUT_ROOT}/dataset_rows.csv" \
  --summary-json "${OUTPUT_ROOT}/dataset_summary.json"
