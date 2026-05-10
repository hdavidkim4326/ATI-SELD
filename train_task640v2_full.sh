#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-full_t${TEACHER_TASK_ID}_$(date '+%Y%m%d_%H%M%S')}"
OUTPUT_DIR="${OUTPUT_DIR:-policy_models}"
VARIANT_TAG="task640v2_both"
DEVICE_ARG="${DEVICE_ARG:-auto}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES-}}"

DATASET_PATH="${DATASET_PATH:-policy_datasets/task640_teacher${TEACHER_TASK_ID}_allprevyaw.pt}"
DATASET_TAG="${DATASET_TAG:-task640_teacher${TEACHER_TASK_ID}_allprevyaw}"
RUN_DATASET="${RUN_DATASET:-1}"
REBUILD_DATASET="${REBUILD_DATASET:-0}"
RUN_FINAL_SMALLVAL_EVAL="${RUN_FINAL_SMALLVAL_EVAL:-1}"

MAX_EPOCHS="${MAX_EPOCHS:-8}"
PATIENCE="${PATIENCE:-2}"
BATCH_SIZE="${BATCH_SIZE:-16}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
DROPOUT="${DROPOUT:-0.1}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
SWITCH_COST_EVAL="${SWITCH_COST_EVAL:-0.001}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
SELECTION_METRIC="${SELECTION_METRIC:-induced_seld}"
SELECTION_EVALUATOR_TASK_ID="${SELECTION_EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
SELECTION_EVALUATOR_JOB_ID="${SELECTION_EVALUATOR_JOB_ID:-oracle${SELECTION_EVALUATOR_TASK_ID}}"

TASK640_ACTION_YAW_DEGS="${TASK640_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
TASK640_PATCH_SEGMENTS="${TASK640_PATCH_SEGMENTS:-3}"
TASK640_HOLD_NEAR_BEST_MARGIN="${TASK640_HOLD_NEAR_BEST_MARGIN:-0.02}"

SMALLVAL_SUBSET_MANIFEST="${SMALLVAL_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smallval8_subset.json}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635_smallval8/summary_with_induced.json}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smallval636v2/summary.json}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-policy_eval/task639v3_task639v3_t612/summary.json}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-policy_eval/task640v3_task640v3_smallval_t612/summary.json}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-policy_eval/task640v2_both_both_smallval_t612_reval/summary.json}"

mkdir -p logs "$(dirname "$DATASET_PATH")"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/${VARIANT_TAG}_${JOB_ID}_full_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

echo "=== $(date '+%F %T') ${VARIANT_TAG} full run start ==="
echo "JOB_ID=$JOB_ID"
echo "DATASET_PATH=$DATASET_PATH"
echo "DEVICE_ARG=$DEVICE_ARG"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "PYTHON_BIN=${PYTHON_BIN[*]}"

if [[ "$RUN_DATASET" == "1" ]]; then
  if [[ "$REBUILD_DATASET" == "1" || ! -f "$DATASET_PATH" ]]; then
    echo "[full] building full task640 dataset"
    CMD=(
      "${PYTHON_BIN[@]}" build_task63_dataset.py
      --teacher-task-id "$TEACHER_TASK_ID"
      --output-path "$DATASET_PATH"
      --output-tag "$DATASET_TAG"
      --task640-all-prevyaw
      --task640-action-yaw-degs="$TASK640_ACTION_YAW_DEGS"
      --task640-utility-device "$DEVICE_ARG"
      --task640-patch-segments "$TASK640_PATCH_SEGMENTS"
      --task640-hold-near-best-margin "$TASK640_HOLD_NEAR_BEST_MARGIN"
    )
    if [[ "$REBUILD_DATASET" == "1" ]]; then
      CMD+=(--overwrite)
    fi
    "${CMD[@]}"
  else
    echo "[full] reusing existing dataset: $DATASET_PATH"
  fi
fi

echo "[full] training with full val selection"
"${PYTHON_BIN[@]}" train_task640.py \
  --dataset-path "$DATASET_PATH" \
  --job-id "$JOB_ID" \
  --variant-tag "$VARIANT_TAG" \
  --objective both \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE_ARG" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --patience "$PATIENCE" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --dropout "$DROPOUT" \
  --hidden-dim "$HIDDEN_DIM" \
  --utility-temperature "$UTILITY_TEMPERATURE" \
  --selection-metric "$SELECTION_METRIC" \
  --selection-evaluator-task-id "$SELECTION_EVALUATOR_TASK_ID" \
  --selection-evaluator-job-id "$SELECTION_EVALUATOR_JOB_ID" \
  --switch-cost-eval "$SWITCH_COST_EVAL" \
  --switch-cost-sweep "$SWITCH_COSTS"

if [[ "$RUN_FINAL_SMALLVAL_EVAL" == "1" ]]; then
  echo "[full] running comparable small-val eval on trained checkpoint"
  "${PYTHON_BIN[@]}" eval_task640.py \
    --checkpoint "$OUTPUT_DIR/${VARIANT_TAG}_${JOB_ID}/best.pt" \
    --dataset-path "$DATASET_PATH" \
    --teacher-task-id "$TEACHER_TASK_ID" \
    --evaluator-task-id "$SELECTION_EVALUATOR_TASK_ID" \
    --evaluator-job-id "$SELECTION_EVALUATOR_JOB_ID" \
    --device "$DEVICE_ARG" \
    --subset-manifest "$SMALLVAL_SUBSET_MANIFEST" \
    --switch-cost "$SWITCH_COST_EVAL" \
    --switch-cost-sweep "$SWITCH_COSTS" \
    --eval-dir-override "policy_eval/${VARIANT_TAG}_${JOB_ID}_smallval8" \
    --rollout-dir-override "teacher_actions/policy_rollouts/${VARIANT_TAG}_${JOB_ID}_smallval8" \
    --induced-output-dir "results_audio/${VARIANT_TAG}_${JOB_ID}_smallval8_induced" \
    --force-rebuild \
    --task634-ref-summary "$TASK634_REF_SUMMARY" \
    --task635-ref-summary "$TASK635_REF_SUMMARY" \
    --task636-ref-summary "$TASK636_REF_SUMMARY" \
    --task639v3-ref-summary "$TASK639V3_REF_SUMMARY" \
    --task640v3-ref-summary "$TASK640V3_REF_SUMMARY" \
    --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
fi

echo "=== $(date '+%F %T') ${VARIANT_TAG} full run done ==="
echo "log_file=$LOG_FILE"
echo "checkpoint_dir=$OUTPUT_DIR/${VARIANT_TAG}_${JOB_ID}"
echo "smallval_eval_dir=policy_eval/${VARIANT_TAG}_${JOB_ID}_smallval8"
