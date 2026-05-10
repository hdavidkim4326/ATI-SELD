#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
DEVICE_ARG=${DEVICE_ARG:-auto}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-1.25}
ANALYSIS_STEPS=${ANALYSIS_STEPS:-3}
OUT_ROOT=${OUT_ROOT:-results_l2/task810_811_shortcut_analysis}
CONDA_ENV=${CONDA_ENV:-seld}

mkdir -p "${OUT_ROOT}"

conda run -n "${CONDA_ENV}" python task810_811_shortcut_analysis.py \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --device "${DEVICE_ARG}" \
  --sample-temperature "${SAMPLE_TEMPERATURE}" \
  --analysis-steps "${ANALYSIS_STEPS}" \
  --output-root "${OUT_ROOT}"
