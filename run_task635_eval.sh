#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task635_t${TEACHER_TASK_ID}}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task635_teacher${TEACHER_TASK_ID}_segments.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task635_${JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-}"
KEEP_THRESHOLD="${KEEP_THRESHOLD:-0.3}"
KEEP_THRESHOLDS="${KEEP_THRESHOLDS:-0.1,0.2,0.3,0.4,0.5}"
ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task635_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task635 Eval 시작 ==="
echo "JOB_ID=${JOB_ID}, TEACHER_TASK_ID=${TEACHER_TASK_ID}, EVALUATOR_TASK_ID=${EVALUATOR_TASK_ID}, EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID}"
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "KEEP_THRESHOLD=${KEEP_THRESHOLD}, KEEP_THRESHOLDS=${KEEP_THRESHOLDS}"
echo "SUBSET_MANIFEST=${SUBSET_MANIFEST:-none}"
echo "LOG_FILE=${LOG_FILE}"

CMD=(
    conda run -n seld python eval_task63_policy.py
    --checkpoint "${CHECKPOINT_PATH}"
    --dataset-path "${DATASET_PATH}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --evaluator-task-id "${EVALUATOR_TASK_ID}"
    --evaluator-job-id "${EVALUATOR_JOB_ID}"
    --device "${DEVICE_ARG}"
    --keep-threshold "${KEEP_THRESHOLD}"
    --keep-threshold-sweep "${KEEP_THRESHOLDS}"
)
if [[ -n "${SUBSET_MANIFEST}" ]]; then
    CMD+=(--subset-manifest "${SUBSET_MANIFEST}")
fi
if [[ -n "${ROLLOUT_DIR_OVERRIDE}" ]]; then
    CMD+=(--rollout-dir-override "${ROLLOUT_DIR_OVERRIDE}")
fi
if [[ -n "${EVAL_DIR_OVERRIDE}" ]]; then
    CMD+=(--eval-dir-override "${EVAL_DIR_OVERRIDE}")
fi
if [[ -n "${INDUCED_OUTPUT_DIR}" ]]; then
    CMD+=(--induced-output-dir "${INDUCED_OUTPUT_DIR}")
fi
if [[ -n "${TASK634_REF_SUMMARY}" ]]; then
    CMD+=(--task634-ref-summary "${TASK634_REF_SUMMARY}")
fi
if [[ "${FORCE_REBUILD}" == "1" ]]; then
    CMD+=(--force-rebuild)
fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then
    CMD+=(--skip-induced-seld)
fi
"${CMD[@]}"
