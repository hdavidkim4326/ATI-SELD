#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEFAULT_SELD_PYTHON="/home/hdavidkim/miniconda3/envs/seld/bin/python"
if [[ -x "$DEFAULT_SELD_PYTHON" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_SELD_PYTHON}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

"$PYTHON_BIN" prepare_task914_synthetic_mixtures.py --clean "$@"

echo
echo "Synthetic manifest:"
echo "  today_offline_20260429/metadata/task914_synthetic_mixtures/synthetic_eval_manifest.csv"
echo
echo "Next optional eval command:"
echo "  bash run_task914_synthetic_stress_eval.sh"
