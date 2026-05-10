#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task63b_t${TEACHER_TASK_ID}}"
RUN_EXPORT="${RUN_EXPORT:-auto}"   # auto | 1 | 0
RUN_DATASET="${RUN_DATASET:-auto}" # auto | 1 | 0
RUN_EVAL="${RUN_EVAL:-0}"          # 1이면 학습 후 평가도 수행
DEVICE_ARG="${DEVICE_ARG:-auto}"
DAGGER_ROUNDS="${DAGGER_ROUNDS:-3}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task63b_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

DATASET_PATH="policy_datasets/task63_teacher${TEACHER_TASK_ID}_segments.pt"
CHECKPOINT_DIR="policy_models/task63b_${JOB_ID}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/best.pt"

echo "=== $(date '+%F %T') Task63B 시작 ==="
echo "TEACHER_TASK_ID=${TEACHER_TASK_ID}, JOB_ID=${JOB_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, DAGGER_ROUNDS=${DAGGER_ROUNDS}"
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
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    LIMIT_FILES="${LIMIT_FILES:-0}" \
    bash run_task63_export_teacher.sh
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
    LIMIT_FILES="${DATASET_LIMIT_FILES:-0}" \
    LIMIT_PER_SPLIT="${DATASET_LIMIT_PER_SPLIT:-0}" \
    OVERWRITE=1 \
    bash run_task63_build_dataset.sh
fi

conda run -n seld python train_task63_policy.py \
    --variant task63b \
    --dataset-path "${DATASET_PATH}" \
    --job-id "${JOB_ID}" \
    --teacher-task-id "${TEACHER_TASK_ID}" \
    --dagger-rounds "${DAGGER_ROUNDS}" \
    --device "${DEVICE_ARG}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
    EVALUATOR_TASK_ID="${TEACHER_TASK_ID}" \
    EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID}" \
    DEVICE_ARG="${DEVICE_ARG}" \
    FORCE_REBUILD="${FORCE_REBUILD:-0}" \
    SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}" \
    bash run_task63b_eval.sh
fi

echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
