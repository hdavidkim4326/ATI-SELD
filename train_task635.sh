#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task635_t${TEACHER_TASK_ID}}"
RUN_EXPORT="${RUN_EXPORT:-auto}"
RUN_DATASET="${RUN_DATASET:-auto}"
RUN_EVAL="${RUN_EVAL:-0}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task635_teacher${TEACHER_TASK_ID}_segments.pt}"
CHECKPOINT_DIR="policy_models/task635_${JOB_ID}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/best.pt"

TASK635_TAU_GAIN="${TASK635_TAU_GAIN:-0.01}"
TASK635_MIN_GAIN="${TASK635_MIN_GAIN:-0.05}"
TASK635_MAX_GAIN="${TASK635_MAX_GAIN:-1.0}"
TASK635_RELABEL_DEVICE_ARG="${TASK635_RELABEL_DEVICE_ARG:-auto}"
TASK635_EVALUATOR_JOB_ID="${TASK635_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"

MAX_EPOCHS="${MAX_EPOCHS:-80}"
PATIENCE="${PATIENCE:-15}"
BATCH_SIZE="${BATCH_SIZE:-64}"
HIDDEN_DIM="${HIDDEN_DIM:-320}"
LR="${LR:-0.0015}"
DROPOUT="${DROPOUT:-0.15}"
AUX_WEIGHT="${AUX_WEIGHT:-0.20}"
LAMBDA_YAW="${LAMBDA_YAW:-1.0}"
YAW_SOFT_SIGMA_DEG="${YAW_SOFT_SIGMA_DEG:-12.0}"
KEEP_LOSS_SCALE="${KEEP_LOSS_SCALE:-1.0}"
KEEP_UTILITY_SCALE="${KEEP_UTILITY_SCALE:-0.5}"
KEEP_THRESHOLD_EVAL="${KEEP_THRESHOLD_EVAL:-0.3}"
KEEP_THRESHOLDS="${KEEP_THRESHOLDS:-0.1,0.2,0.3,0.4,0.5}"
DISABLE_KEEP_BIAS_INIT="${DISABLE_KEEP_BIAS_INIT:-0}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task635_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task635 시작 ==="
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
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    OUTPUT_PATH="${DATASET_PATH}" \
    OUTPUT_TAG="task635_teacher${TEACHER_TASK_ID}" \
    OVERWRITE=1 \
    TASK635_RELABEL=1 \
    TASK635_TAU_GAIN="${TASK635_TAU_GAIN}" \
    TASK635_MIN_GAIN="${TASK635_MIN_GAIN}" \
    TASK635_MAX_GAIN="${TASK635_MAX_GAIN}" \
    TASK635_RELABEL_DEVICE_ARG="${TASK635_RELABEL_DEVICE_ARG}" \
    TASK635_EVALUATOR_JOB_ID="${TASK635_EVALUATOR_JOB_ID}" \
    bash run_task63_build_dataset.sh
fi

CMD=(
    conda run -n seld python train_task63_policy.py
    --variant task635
    --dataset-path "${DATASET_PATH}"
    --job-id "${JOB_ID}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --device "${DEVICE_ARG}"
    --max-epochs "${MAX_EPOCHS}"
    --patience "${PATIENCE}"
    --batch-size "${BATCH_SIZE}"
    --hidden-dim "${HIDDEN_DIM}"
    --lr "${LR}"
    --dropout "${DROPOUT}"
    --aux-weight "${AUX_WEIGHT}"
    --lambda-yaw "${LAMBDA_YAW}"
    --yaw-soft-sigma-deg "${YAW_SOFT_SIGMA_DEG}"
    --keep-loss-scale "${KEEP_LOSS_SCALE}"
    --keep-utility-scale "${KEEP_UTILITY_SCALE}"
    --keep-threshold-eval "${KEEP_THRESHOLD_EVAL}"
)
if [[ "${DISABLE_KEEP_BIAS_INIT}" == "1" ]]; then
    CMD+=(--disable-keep-bias-init)
fi
"${CMD[@]}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
    DEVICE_ARG="${DEVICE_ARG}" \
    KEEP_THRESHOLDS="${KEEP_THRESHOLDS}" \
    bash run_task635_eval.sh
fi

echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
