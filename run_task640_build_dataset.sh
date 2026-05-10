#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
OUTPUT_TAG="${OUTPUT_TAG:-task640_${RUN_MODE}}"
if [[ -z "${OUTPUT_PATH:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    OUTPUT_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  else
    OUTPUT_PATH="/tmp/task640_smoke.pt"
  fi
fi
if [[ -z "${SUBSET_MANIFEST:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
  else
    SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  fi
fi
TASK640_ACTION_YAW_DEGS="${TASK640_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
TASK640_UTILITY_DEVICE_ARG="${TASK640_UTILITY_DEVICE_ARG:-auto}"
TASK640_EVALUATOR_JOB_ID="${TASK640_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
TASK640_PATCH_SEGMENTS="${TASK640_PATCH_SEGMENTS:-3}"
TASK640_HOLD_NEAR_BEST_MARGIN="${TASK640_HOLD_NEAR_BEST_MARGIN:-0.02}"
OVERWRITE="${OVERWRITE:-1}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task640_dataset_${RUN_MODE}_t${TEACHER_TASK_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task640 Dataset Build 시작 ==="
echo "RUN_MODE=${RUN_MODE} OUTPUT_PATH=${OUTPUT_PATH} SUBSET_MANIFEST=${SUBSET_MANIFEST}"

CMD=(
  conda run -n seld python build_task63_dataset.py
  --teacher-task-id "${TEACHER_TASK_ID}"
  --output-path "${OUTPUT_PATH}"
  --output-tag "${OUTPUT_TAG}"
  --subset-manifest "${SUBSET_MANIFEST}"
  --task640-all-prevyaw
  --task640-action-yaw-degs="${TASK640_ACTION_YAW_DEGS}"
  --task640-utility-device "${TASK640_UTILITY_DEVICE_ARG}"
  --task640-patch-segments "${TASK640_PATCH_SEGMENTS}"
  --task640-hold-near-best-margin "${TASK640_HOLD_NEAR_BEST_MARGIN}"
)
if [[ -n "${TASK640_EVALUATOR_JOB_ID}" ]]; then
  CMD+=(--task640-evaluator-job-id "${TASK640_EVALUATOR_JOB_ID}")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  CMD+=(--overwrite)
fi
"${CMD[@]}"

echo "DATASET_PATH=${OUTPUT_PATH}"
