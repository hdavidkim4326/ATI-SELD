#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
ABLATION_TAG="${ABLATION_TAG:-base}"
VARIANT_TAG="task640v4_${ABLATION_TAG}"
if [[ -z "${JOB_ID:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    JOB_ID="${ABLATION_TAG}_smallval_t${TEACHER_TASK_ID}"
  else
    JOB_ID="${ABLATION_TAG}_smoke_t${TEACHER_TASK_ID}"
  fi
fi
RUN_DATASET="${RUN_DATASET:-0}"
RUN_EVAL="${RUN_EVAL:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-policy_models}"
if [[ -z "${DATASET_PATH:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  else
    DATASET_PATH="/tmp/task640_smoke.pt"
  fi
fi
if [[ -z "${DATASET_SUBSET_MANIFEST:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    DATASET_SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
  else
    DATASET_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  fi
fi
if [[ -z "${SELECTION_SUBSET_MANIFEST:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    SELECTION_SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  else
    SELECTION_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  fi
fi
DEVICE_ARG="${DEVICE_ARG:-auto}"
MAX_EPOCHS="${MAX_EPOCHS:-2}"
PATIENCE="${PATIENCE:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
DROPOUT="${DROPOUT:-0.1}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
SELECTION_METRIC="${SELECTION_METRIC:-induced_seld}"
SELECTION_EVALUATOR_TASK_ID="${SELECTION_EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
SELECTION_EVALUATOR_JOB_ID="${SELECTION_EVALUATOR_JOB_ID:-oracle${SELECTION_EVALUATOR_TASK_ID}}"
SWITCH_COST_EVAL="${SWITCH_COST_EVAL:-0.001}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
RANKING_WEIGHT="${RANKING_WEIGHT:-}"
RANKING_MARGIN="${RANKING_MARGIN:-}"
HOLD_BAD_GAP="${HOLD_BAD_GAP:-}"
BAD_GAP="${BAD_GAP:-}"
SUBSET_EXTRA_WEIGHT="${SUBSET_EXTRA_WEIGHT:-}"
SUBSET_GAP_WEIGHT="${SUBSET_GAP_WEIGHT:-}"
SUBSET_GAP_MARGIN="${SUBSET_GAP_MARGIN:-}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-}"

if [[ "$RUN_DATASET" == "1" ]]; then
  RUN_MODE="$RUN_MODE" \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  OUTPUT_PATH="$DATASET_PATH" \
  SUBSET_MANIFEST="$DATASET_SUBSET_MANIFEST" \
  OVERWRITE=1 \
  TASK640_UTILITY_DEVICE_ARG="$DEVICE_ARG" \
  TASK640_EVALUATOR_JOB_ID="$SELECTION_EVALUATOR_JOB_ID" \
  bash run_task640_build_dataset.sh
fi

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/${VARIANT_TAG}_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') ${VARIANT_TAG} Train 시작 ==="
echo "ABLATION_TAG=${ABLATION_TAG} JOB_ID=${JOB_ID} DATASET_PATH=${DATASET_PATH}"

CMD=(
  conda run -n seld python train_task640.py
  --dataset-path "$DATASET_PATH"
  --job-id "$JOB_ID"
  --variant-tag "$VARIANT_TAG"
  --objective "task640v4"
  --teacher-task-id "$TEACHER_TASK_ID"
  --output-dir "$OUTPUT_DIR"
  --device "$DEVICE_ARG"
  --batch-size "$BATCH_SIZE"
  --max-epochs "$MAX_EPOCHS"
  --patience "$PATIENCE"
  --lr "$LR"
  --weight-decay "$WEIGHT_DECAY"
  --dropout "$DROPOUT"
  --hidden-dim "$HIDDEN_DIM"
  --utility-temperature "$UTILITY_TEMPERATURE"
  --selection-metric "$SELECTION_METRIC"
  --selection-subset-manifest "$SELECTION_SUBSET_MANIFEST"
  --selection-evaluator-task-id "$SELECTION_EVALUATOR_TASK_ID"
  --selection-evaluator-job-id "$SELECTION_EVALUATOR_JOB_ID"
  --switch-cost-eval "$SWITCH_COST_EVAL"
  --switch-cost-sweep "$SWITCH_COSTS"
)
if [[ -n "$RANKING_WEIGHT" ]]; then CMD+=(--ranking-weight "$RANKING_WEIGHT"); fi
if [[ -n "$RANKING_MARGIN" ]]; then CMD+=(--ranking-margin "$RANKING_MARGIN"); fi
if [[ -n "$HOLD_BAD_GAP" ]]; then CMD+=(--hold-bad-gap "$HOLD_BAD_GAP"); fi
if [[ -n "$BAD_GAP" ]]; then CMD+=(--bad-gap "$BAD_GAP"); fi
if [[ -n "$SUBSET_EXTRA_WEIGHT" ]]; then CMD+=(--subset-extra-weight "$SUBSET_EXTRA_WEIGHT"); fi
if [[ -n "$SUBSET_GAP_WEIGHT" ]]; then CMD+=(--subset-gap-weight "$SUBSET_GAP_WEIGHT"); fi
if [[ -n "$SUBSET_GAP_MARGIN" ]]; then CMD+=(--subset-gap-margin "$SUBSET_GAP_MARGIN"); fi
"${CMD[@]}"

if [[ "$RUN_EVAL" == "1" ]]; then
  RUN_MODE="$RUN_MODE" \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  JOB_ID="$JOB_ID" \
  VARIANT_TAG="$VARIANT_TAG" \
  DATASET_PATH="$DATASET_PATH" \
  CHECKPOINT_PATH="$OUTPUT_DIR/${VARIANT_TAG}_${JOB_ID}/best.pt" \
  DEVICE_ARG="$DEVICE_ARG" \
  SUBSET_MANIFEST="$SELECTION_SUBSET_MANIFEST" \
  SWITCH_COST="$SWITCH_COST_EVAL" \
  SWITCH_COSTS="$SWITCH_COSTS" \
  FORCE_REBUILD=1 \
  TASK634_REF_SUMMARY="$TASK634_REF_SUMMARY" \
  TASK635_REF_SUMMARY="$TASK635_REF_SUMMARY" \
  TASK636_REF_SUMMARY="$TASK636_REF_SUMMARY" \
  TASK639V3_REF_SUMMARY="$TASK639V3_REF_SUMMARY" \
  TASK640V3_REF_SUMMARY="$TASK640V3_REF_SUMMARY" \
  TASK640V2_REF_SUMMARY="$TASK640V2_REF_SUMMARY" \
  bash run_task640v4_eval.sh
fi
