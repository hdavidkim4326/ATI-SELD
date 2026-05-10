#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task634_t${TEACHER_TASK_ID}}"
RUN_EXPORT="${RUN_EXPORT:-auto}"
RUN_DATASET="${RUN_DATASET:-auto}"
RUN_EVAL="${RUN_EVAL:-0}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task63_teacher${TEACHER_TASK_ID}_segments.pt}"
CHECKPOINT_DIR="policy_models/task634_${JOB_ID}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/best.pt"

MAX_EPOCHS="${MAX_EPOCHS:-80}"
PATIENCE="${PATIENCE:-15}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-320}"
LR="${LR:-0.0015}"
DROPOUT="${DROPOUT:-0.15}"
AUX_WEIGHT="${AUX_WEIGHT:-0.20}"
LAMBDA_YAW="${LAMBDA_YAW:-1.0}"
KEEP_THRESHOLD_EVAL="${KEEP_THRESHOLD_EVAL:-0.5}"
KEEP_THRESHOLDS="${KEEP_THRESHOLDS:-0.3,0.5,0.7}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task634_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task634 시작 ==="
echo "TEACHER_TASK_ID=${TEACHER_TASK_ID}, JOB_ID=${JOB_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "LOG_FILE=${LOG_FILE}"

DO_EXPORT=1
if [[ "${RUN_EXPORT}" == "0" ]]; then
    DO_EXPORT=0
elif [[ "${RUN_EXPORT}" == "auto" ]]; then
    TEACHER_DIR="teacher_actions/task${TEACHER_TASK_ID}_realistic_u10_s30"
    if [[ "${TEACHER_TASK_ID}" == "612" ]]; then
        TEACHER_DIR="teacher_actions/task612_realistic_u5_s30"
    elif [[ "${TEACHER_TASK_ID}" == "613" ]]; then
        TEACHER_DIR="teacher_actions/task613_realistic_u10_s60"
    fi
    if [[ -d "${TEACHER_DIR}" ]] && find "${TEACHER_DIR}" -name '*.csv' -print -quit | grep -q .; then
        DO_EXPORT=0
    fi
fi

if [[ "${DO_EXPORT}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" bash run_task63_export_teacher.sh
fi

DO_DATASET=1
if [[ "${RUN_DATASET}" == "0" ]]; then
    DO_DATASET=0
elif [[ "${RUN_DATASET}" == "auto" ]]; then
    if [[ -f "${DATASET_PATH}" ]]; then
        DO_DATASET=0
    fi
fi

if [[ "${DO_DATASET}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" OUTPUT_PATH="${DATASET_PATH}" OVERWRITE=1 bash run_task63_build_dataset.sh
fi

conda run -n seld python train_task63_policy.py \
    --variant task634 \
    --dataset-path "${DATASET_PATH}" \
    --job-id "${JOB_ID}" \
    --teacher-task-id "${TEACHER_TASK_ID}" \
    --device "${DEVICE_ARG}" \
    --max-epochs "${MAX_EPOCHS}" \
    --patience "${PATIENCE}" \
    --batch-size "${BATCH_SIZE}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --lr "${LR}" \
    --dropout "${DROPOUT}" \
    --aux-weight "${AUX_WEIGHT}" \
    --lambda-yaw "${LAMBDA_YAW}" \
    --keep-threshold-eval "${KEEP_THRESHOLD_EVAL}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
    DEVICE_ARG="${DEVICE_ARG}" \
    KEEP_THRESHOLDS="${KEEP_THRESHOLDS}" \
    bash run_task634_eval.sh
fi

echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
