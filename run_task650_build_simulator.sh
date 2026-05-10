#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task650_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
BASE_SWITCH_COST="${BASE_SWITCH_COST:-0.005}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
  DEFAULT_BASE_CHECKPOINT="$(latest_match "policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt")"
  DEFAULT_BASE_CHECKPOINT="${DEFAULT_BASE_CHECKPOINT:-policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt}"
else
  DEFAULT_DATASET_PATH="/tmp/task640_smoke.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_BASE_CHECKPOINT="$(latest_match "policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt")"
  DEFAULT_BASE_CHECKPOINT="${DEFAULT_BASE_CHECKPOINT:-policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt}"
fi

DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$DEFAULT_BASE_CHECKPOINT}"

SIM_DIR="results_l2/task650_simulator/${JOB_ID}"
SIM_PATH="${SIM_PATH:-${SIM_DIR}/simulator.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${SIM_DIR}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${SIM_DIR}/summary.md}"

"${PYTHON_BIN[@]}" task650_pipeline.py build \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --dataset-path "$DATASET_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --base-switch-cost "$BASE_SWITCH_COST" \
  --device "$DEVICE_ARG" \
  --output-path "$SIM_PATH" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD"
