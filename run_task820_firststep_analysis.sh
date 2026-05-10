#!/usr/bin/env bash
set -euo pipefail
cd /home/hdavidkim/Audio/ATI_Audio_Prior
CONDA_ENV=${CONDA_ENV:-seld}
DEVICE_ARG=${DEVICE_ARG:-auto}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-results_l2/task820_rl/task820_smoke_t612/best.pt}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task820_firststep_analysis}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--30,0,30}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-1.25}
SPLITS=${SPLITS:-smoke,smallval}
conda run -n "${CONDA_ENV}" python task820_firststep_analysis.py \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --device "${DEVICE_ARG}" \
  --output-root "${OUTPUT_ROOT}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --sample-temperature "${SAMPLE_TEMPERATURE}" \
  --splits "${SPLITS}"
