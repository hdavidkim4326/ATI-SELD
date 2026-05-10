#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task632_t${TEACHER_TASK_ID}}"
RUN_EXPORT="${RUN_EXPORT:-auto}"
RUN_DATASET="${RUN_DATASET:-auto}"
RUN_EVAL="${RUN_EVAL:-0}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task63_teacher${TEACHER_TASK_ID}_segments.pt}"
CHECKPOINT_DIR="policy_models/task632_${JOB_ID}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/best.pt"

MAX_EPOCHS="${MAX_EPOCHS:-80}"
PATIENCE="${PATIENCE:-15}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-320}"
LR="${LR:-0.0015}"
DROPOUT="${DROPOUT:-0.15}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.05}"
NEIGHBOR_WEIGHT="${NEIGHBOR_WEIGHT:-0.20}"
AUX_WEIGHT="${AUX_WEIGHT:-0.20}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task632_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task632 시작 ==="
echo "TEACHER_TASK_ID=${TEACHER_TASK_ID}, JOB_ID=${JOB_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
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
    --variant task632 \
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
    --label-smoothing "${LABEL_SMOOTHING}" \
    --neighbor-weight "${NEIGHBOR_WEIGHT}" \
    --aux-weight "${AUX_WEIGHT}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
    DEVICE_ARG="${DEVICE_ARG}" \
    bash run_task632_eval.sh
fi

echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
