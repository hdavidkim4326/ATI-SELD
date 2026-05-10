#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task643_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
RUN_EVAL="${RUN_EVAL:-1}"

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
  DEFAULT_EVAL_SUBSET="policy_datasets/subsets/task63_smallval8_subset.json"
else
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smoke.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_EVAL_SUBSET="policy_datasets/subsets/task63_smoke_subset.json"
fi

BASE_CHECKPOINT="${BASE_CHECKPOINT:-$DEFAULT_BASE_CHECKPOINT}"
DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
EVAL_SUBSET_MANIFEST="${EVAL_SUBSET_MANIFEST:-$DEFAULT_EVAL_SUBSET}"
OUTPUT_DIR="${OUTPUT_DIR:-policy_models}"
AUDIT_OUTPUT_DIR="${AUDIT_OUTPUT_DIR:-results_l2/task643_hold_audit/${JOB_ID}}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
DROPOUT="${DROPOUT:-0.1}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
SWITCH_COST="${SWITCH_COST:-0.001}"

TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
CORRECTION_SCALE_SWEEP="${CORRECTION_SCALE_SWEEP:-0.02,0.05,0.1,0.2}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task643_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') task643 train start ==="
echo "JOB_ID=$JOB_ID RUN_MODE=$RUN_MODE"
echo "BASE_CHECKPOINT=$BASE_CHECKPOINT"
echo "DATASET_PATH=$DATASET_PATH"

conda run -n seld python task643_pipeline.py train \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --dataset-path "$DATASET_PATH" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --job-id "$JOB_ID" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --output-dir "$OUTPUT_DIR" \
  --audit-output-dir "$AUDIT_OUTPUT_DIR" \
  --device "$DEVICE_ARG" \
  --hidden-dim "$HIDDEN_DIM" \
  --dropout "$DROPOUT" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --switch-cost "$SWITCH_COST"

if [[ "$RUN_EVAL" == "1" ]]; then
  RUN_MODE="$RUN_MODE" \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  JOB_ID="$JOB_ID" \
  BASE_CHECKPOINT="$BASE_CHECKPOINT" \
  DATASET_PATH="$DATASET_PATH" \
  SUBSET_MANIFEST="$EVAL_SUBSET_MANIFEST" \
  CORRECTION_CHECKPOINT="${OUTPUT_DIR}/task643_${JOB_ID}/best.pt" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COSTS="$SWITCH_COSTS" \
  CORRECTION_SCALE_SWEEP="$CORRECTION_SCALE_SWEEP" \
  TASK634_REF_SUMMARY="$TASK634_REF_SUMMARY" \
  TASK635_REF_SUMMARY="$TASK635_REF_SUMMARY" \
  TASK636_REF_SUMMARY="$TASK636_REF_SUMMARY" \
  TASK639V3_REF_SUMMARY="$TASK639V3_REF_SUMMARY" \
  TASK640V3_REF_SUMMARY="$TASK640V3_REF_SUMMARY" \
  TASK640V2_REF_SUMMARY="$TASK640V2_REF_SUMMARY" \
  ./run_task643_eval.sh
fi
