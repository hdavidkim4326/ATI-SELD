#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
LIMIT_FILES="${LIMIT_FILES:-0}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task63_export_t${TEACHER_TASK_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task63 Teacher Export 시작 ==="
echo "TEACHER_TASK_ID=${TEACHER_TASK_ID}, LIMIT_FILES=${LIMIT_FILES}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "LOG_FILE=${LOG_FILE}"

CMD=(conda run -n seld python export_teacher_actions.py --teacher-task-id "${TEACHER_TASK_ID}")
if [[ "${LIMIT_FILES}" != "0" ]]; then
    CMD+=(--limit-files "${LIMIT_FILES}")
fi
"${CMD[@]}"

case "${TEACHER_TASK_ID}" in
    611) TEACHER_DIR="teacher_actions/task611_realistic_u10_s30" ;;
    612) TEACHER_DIR="teacher_actions/task612_realistic_u5_s30" ;;
    613) TEACHER_DIR="teacher_actions/task613_realistic_u10_s60" ;;
    *)   TEACHER_DIR="teacher_actions/task${TEACHER_TASK_ID}" ;;
esac

echo "TEACHER_DIR=${TEACHER_DIR}"
