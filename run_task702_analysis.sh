#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

PYTHON_BIN="${PYTHON_BIN:-/home/hdavidkim/miniconda3/envs/seld/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task702_analysis}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
RUN_THRESHOLD_SWEEP="${RUN_THRESHOLD_SWEEP:-1}"

CMD=(
  "$PYTHON_BIN" task702_analysis.py
  --repo-root /home/hdavidkim/Audio/ATI_Audio_Prior
  --output-root "$OUTPUT_ROOT"
  --teacher-task-id 612
  --device "$DEVICE_ARG"
)

if [[ "$RUN_THRESHOLD_SWEEP" == "1" ]]; then
  CMD+=(--run-threshold-sweep)
fi

"${CMD[@]}"
