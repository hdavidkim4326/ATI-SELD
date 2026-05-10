#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task63b_t${TEACHER_TASK_ID}}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task63_teacher${TEACHER_TASK_ID}_segments.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task63b_${JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task63b_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task63B Eval 시작 ==="
echo "JOB_ID=${JOB_ID}, TEACHER_TASK_ID=${TEACHER_TASK_ID}, EVALUATOR_TASK_ID=${EVALUATOR_TASK_ID}, EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID}"
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "LOG_FILE=${LOG_FILE}"

CMD=(
    conda run -n seld python eval_task63_policy.py
    --checkpoint "${CHECKPOINT_PATH}"
    --dataset-path "${DATASET_PATH}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --evaluator-task-id "${EVALUATOR_TASK_ID}"
    --evaluator-job-id "${EVALUATOR_JOB_ID}"
    --device "${DEVICE_ARG}"
)
if [[ "${FORCE_REBUILD}" == "1" ]]; then
    CMD+=(--force-rebuild)
fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then
    CMD+=(--skip-induced-seld)
fi
"${CMD[@]}"
