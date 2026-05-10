#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
DEVICE_ARG=${DEVICE_ARG:-auto}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--30,0,30}
SPLITS=${SPLITS:-smoke,smallval}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task823_actionspace}
CONDA_ENV=${CONDA_ENV:-seld}

mkdir -p "${OUTPUT_ROOT}"

conda run -n "${CONDA_ENV}" python task823_actionspace_analysis.py \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --splits "${SPLITS}" \
  --output-root "${OUTPUT_ROOT}"
