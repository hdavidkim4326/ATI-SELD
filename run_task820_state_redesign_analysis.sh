#!/usr/bin/env bash
set -euo pipefail
cd /home/hdavidkim/Audio/ATI_Audio_Prior
CONDA_ENV=${CONDA_ENV:-seld}
DEVICE_ARG=${DEVICE_ARG:-auto}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task820_state_redesign}
conda run -n "${CONDA_ENV}" python task820_state_redesign_analysis.py \
  --device "${DEVICE_ARG}" \
  --output-root "${OUTPUT_ROOT}"
