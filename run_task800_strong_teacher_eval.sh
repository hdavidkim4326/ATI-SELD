#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smallval}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
CHUNK_SEGMENTS="${CHUNK_SEGMENTS:-10}"

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8_strongabs_t${TEACHER_TASK_ID}.pt"
else
  DEFAULT_DATASET_PATH="/tmp/task640_smoke_strongabs_t${TEACHER_TASK_ID}.pt"
fi

DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
REF_DIR="${REF_DIR:-${SCRIPT_DIR}/teacher_actions/task${TEACHER_TASK_ID}_realistic_u5_s30}"
OUT_DIR="${OUT_DIR:-analysis_outputs/strong_teacher_eval/${RUN_MODE}_t${TEACHER_TASK_ID}}"

mkdir -p "$OUT_DIR"

conda run -n seld --no-capture-output python evaluate_task800_strong_teacher.py \
  --dataset-path "$DATASET_PATH" \
  --reference-teacher-dir "$REF_DIR" \
  --chunk-segments "$CHUNK_SEGMENTS" \
  --summary-json "${OUT_DIR}/summary.json" \
  --summary-md "${OUT_DIR}/summary.md" \
  --summary-csv "${OUT_DIR}/per_file.csv"
