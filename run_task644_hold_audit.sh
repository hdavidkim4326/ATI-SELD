#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task644_${RUN_MODE}_t${TEACHER_TASK_ID}}"
AUDIT_SPLIT="${AUDIT_SPLIT:-val}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.001}"

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
else
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smoke.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
fi

BASE_CHECKPOINT="${BASE_CHECKPOINT:-$DEFAULT_BASE_CHECKPOINT}"
DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
OUTPUT_DIR="${OUTPUT_DIR:-results_l2/task644_hold_vs_base_audit/${JOB_ID}_${AUDIT_SPLIT}}"

conda run -n seld python task644_pipeline.py audit \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --dataset-path "$DATASET_PATH" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --audit-split "$AUDIT_SPLIT" \
  --output-dir "$OUTPUT_DIR" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --device "$DEVICE_ARG" \
  --switch-cost "$SWITCH_COST"
