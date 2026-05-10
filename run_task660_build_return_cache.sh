#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task660_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.005}"
GAMMA="${GAMMA:-0.9}"
HORIZONS="${HORIZONS:-1,3,5}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

FULL_DATASET_DEFAULT="policy_datasets/task640_teacher${TEACHER_TASK_ID}_allprevyaw.pt"
FULL_CKPT_DEFAULT="$(latest_match "policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt")"
if [[ -z "$FULL_CKPT_DEFAULT" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    FULL_CKPT_DEFAULT="policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt"
  else
    FULL_CKPT_DEFAULT="policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt"
  fi
fi

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  DEFAULT_SIMULATOR_PATH="results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}/simulator.pt"
else
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_SIMULATOR_PATH="results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt"
fi

DATASET_PATH="${DATASET_PATH:-$FULL_DATASET_DEFAULT}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$FULL_CKPT_DEFAULT}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
SIMULATOR_PATH="${SIMULATOR_PATH:-$DEFAULT_SIMULATOR_PATH}"
GENERATED_SIMULATOR_PATH="${GENERATED_SIMULATOR_PATH:-results_l2/task660_cache/${JOB_ID}/generated_simulator.pt}"

CACHE_DIR="results_l2/task660_cache/${JOB_ID}"
OUTPUT_PATH="${OUTPUT_PATH:-${CACHE_DIR}/return_cache.pt}"
SUMMARY_JSON="${SUMMARY_JSON:-${CACHE_DIR}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${CACHE_DIR}/summary.md}"
SUMMARY_CSV="${SUMMARY_CSV:-${CACHE_DIR}/summary.csv}"
STATE_ROWS_CSV="${STATE_ROWS_CSV:-${CACHE_DIR}/state_rows.csv}"

if [[ ! -f "$SIMULATOR_PATH" ]]; then
  mkdir -p "$(dirname "$GENERATED_SIMULATOR_PATH")"
  "${PYTHON_BIN[@]}" task650_pipeline.py build \
    --teacher-task-id "$TEACHER_TASK_ID" \
    --dataset-path "$DATASET_PATH" \
    --base-checkpoint "$BASE_CHECKPOINT" \
    --subset-manifest "$SUBSET_MANIFEST" \
    --base-switch-cost "$SWITCH_COST" \
    --device "$DEVICE_ARG" \
    --output-path "$GENERATED_SIMULATOR_PATH" \
    --summary-json "${CACHE_DIR}/generated_simulator_summary.json" \
    --summary-md "${CACHE_DIR}/generated_simulator_summary.md"
  SIMULATOR_PATH="$GENERATED_SIMULATOR_PATH"
fi

"${PYTHON_BIN[@]}" task660_pipeline.py build-cache \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --simulator-path "$SIMULATOR_PATH" \
  --generated-simulator-path "$GENERATED_SIMULATOR_PATH" \
  --dataset-path "$DATASET_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --switch-cost "$SWITCH_COST" \
  --gamma "$GAMMA" \
  --horizons "$HORIZONS" \
  --device "$DEVICE_ARG" \
  --output-path "$OUTPUT_PATH" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --summary-csv "$SUMMARY_CSV" \
  --state-rows-csv "$STATE_ROWS_CSV"
