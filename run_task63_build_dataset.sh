#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
OUTPUT_TAG="${OUTPUT_TAG:-}"
OUTPUT_PATH="${OUTPUT_PATH:-policy_datasets/task63_teacher${TEACHER_TASK_ID}_segments.pt}"
LIMIT_FILES="${LIMIT_FILES:-0}"
LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-}"
OVERWRITE="${OVERWRITE:-1}"
TASK635_RELABEL="${TASK635_RELABEL:-0}"
TASK635_TAU_GAIN="${TASK635_TAU_GAIN:-0.01}"
TASK635_MIN_GAIN="${TASK635_MIN_GAIN:-0.05}"
TASK635_MAX_GAIN="${TASK635_MAX_GAIN:-1.0}"
TASK635_RELABEL_DEVICE_ARG="${TASK635_RELABEL_DEVICE_ARG:-auto}"
TASK635_EVALUATOR_JOB_ID="${TASK635_EVALUATOR_JOB_ID:-}"
TASK636_UTILITY="${TASK636_UTILITY:-0}"
TASK636_ACTION_YAW_DEGS="${TASK636_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
TASK636_UTILITY_DEVICE_ARG="${TASK636_UTILITY_DEVICE_ARG:-auto}"
TASK636_EVALUATOR_JOB_ID="${TASK636_EVALUATOR_JOB_ID:-}"
TASK637_UTILITY="${TASK637_UTILITY:-0}"
TASK637_DELTA_VALUES="${TASK637_DELTA_VALUES:--2,-1,1,2}"
TASK637_UTILITY_DEVICE_ARG="${TASK637_UTILITY_DEVICE_ARG:-auto}"
TASK637_EVALUATOR_JOB_ID="${TASK637_EVALUATOR_JOB_ID:-}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task63_dataset_t${TEACHER_TASK_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task63 Dataset Build 시작 ==="
echo "TEACHER_TASK_ID=${TEACHER_TASK_ID}, OUTPUT_PATH=${OUTPUT_PATH}, LIMIT_FILES=${LIMIT_FILES}, LIMIT_PER_SPLIT=${LIMIT_PER_SPLIT}, SUBSET_MANIFEST=${SUBSET_MANIFEST:-none}, TASK635_RELABEL=${TASK635_RELABEL}, TASK636_UTILITY=${TASK636_UTILITY}, TASK637_UTILITY=${TASK637_UTILITY}"
echo "LOG_FILE=${LOG_FILE}"

CMD=(
    conda run -n seld python build_task63_dataset.py
    --teacher-task-id "${TEACHER_TASK_ID}"
    --output-path "${OUTPUT_PATH}"
)
if [[ -n "${OUTPUT_TAG}" ]]; then
    CMD+=(--output-tag "${OUTPUT_TAG}")
fi
if [[ "${LIMIT_FILES}" != "0" ]]; then
    CMD+=(--limit-files "${LIMIT_FILES}")
fi
if [[ "${LIMIT_PER_SPLIT}" != "0" ]]; then
    CMD+=(--limit-per-split "${LIMIT_PER_SPLIT}")
fi
if [[ -n "${SUBSET_MANIFEST}" ]]; then
    CMD+=(--subset-manifest "${SUBSET_MANIFEST}")
fi
if [[ "${TASK635_RELABEL}" == "1" ]]; then
    CMD+=(--task635-relabel)
    CMD+=(--task635-tau-gain "${TASK635_TAU_GAIN}")
    CMD+=(--task635-min-gain "${TASK635_MIN_GAIN}")
    CMD+=(--task635-max-gain "${TASK635_MAX_GAIN}")
    CMD+=(--task635-relabel-device "${TASK635_RELABEL_DEVICE_ARG}")
    if [[ -n "${TASK635_EVALUATOR_JOB_ID}" ]]; then
        CMD+=(--task635-evaluator-job-id "${TASK635_EVALUATOR_JOB_ID}")
    fi
fi
if [[ "${TASK636_UTILITY}" == "1" ]]; then
    CMD+=(--task636-utility)
    CMD+=("--task636-action-yaw-degs=${TASK636_ACTION_YAW_DEGS}")
    CMD+=(--task636-utility-device "${TASK636_UTILITY_DEVICE_ARG}")
    if [[ -n "${TASK636_EVALUATOR_JOB_ID}" ]]; then
        CMD+=(--task636-evaluator-job-id "${TASK636_EVALUATOR_JOB_ID}")
    fi
fi
if [[ "${TASK637_UTILITY}" == "1" ]]; then
    CMD+=(--task637-utility)
    CMD+=("--task637-delta-values=${TASK637_DELTA_VALUES}")
    CMD+=(--task637-utility-device "${TASK637_UTILITY_DEVICE_ARG}")
    if [[ -n "${TASK637_EVALUATOR_JOB_ID}" ]]; then
        CMD+=(--task637-evaluator-job-id "${TASK637_EVALUATOR_JOB_ID}")
    fi
fi
if [[ "${OVERWRITE}" == "1" ]]; then
    CMD+=(--overwrite)
fi
"${CMD[@]}"

echo "DATASET_PATH=${OUTPUT_PATH}"
