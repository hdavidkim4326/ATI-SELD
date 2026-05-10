#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task641_base_smoke_t${TEACHER_TASK_ID}}"
VARIANT_TAG="${VARIANT_TAG:-task641_base}"
if [[ -z "${DATASET_PATH:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  else
    DATASET_PATH="/tmp/task640_smoke.pt"
  fi
fi
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/${VARIANT_TAG}_${JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
if [[ -z "${SUBSET_MANIFEST:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  else
    SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  fi
fi
SWITCH_COST="${SWITCH_COST:-0.001}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-}"
ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-}"
if [[ -z "${INDUCED_OUTPUT_DIR:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    INDUCED_OUTPUT_DIR="results_audio/${VARIANT_TAG}_${JOB_ID}_${TEACHER_TASK_ID}_induced_smallval"
  else
    INDUCED_OUTPUT_DIR="results_audio/${VARIANT_TAG}_${JOB_ID}_${TEACHER_TASK_ID}_induced_smoke"
  fi
fi
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/${VARIANT_TAG}_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') ${VARIANT_TAG} Eval 시작 ==="

CMD=(
  conda run -n seld python eval_task640.py
  --checkpoint "$CHECKPOINT_PATH"
  --dataset-path "$DATASET_PATH"
  --teacher-task-id "$TEACHER_TASK_ID"
  --evaluator-task-id "$EVALUATOR_TASK_ID"
  --evaluator-job-id "$EVALUATOR_JOB_ID"
  --device "$DEVICE_ARG"
  --subset-manifest "$SUBSET_MANIFEST"
  --switch-cost "$SWITCH_COST"
  --switch-cost-sweep "$SWITCH_COSTS"
  --induced-output-dir "$INDUCED_OUTPUT_DIR"
)
if [[ -n "$ROLLOUT_DIR_OVERRIDE" ]]; then CMD+=(--rollout-dir-override "$ROLLOUT_DIR_OVERRIDE"); fi
if [[ -n "$EVAL_DIR_OVERRIDE" ]]; then CMD+=(--eval-dir-override "$EVAL_DIR_OVERRIDE"); fi
if [[ -n "$TASK634_REF_SUMMARY" ]]; then CMD+=(--task634-ref-summary "$TASK634_REF_SUMMARY"); fi
if [[ -n "$TASK635_REF_SUMMARY" ]]; then CMD+=(--task635-ref-summary "$TASK635_REF_SUMMARY"); fi
if [[ -n "$TASK636_REF_SUMMARY" ]]; then CMD+=(--task636-ref-summary "$TASK636_REF_SUMMARY"); fi
if [[ -n "$TASK639V3_REF_SUMMARY" ]]; then CMD+=(--task639v3-ref-summary "$TASK639V3_REF_SUMMARY"); fi
if [[ -n "$TASK640V3_REF_SUMMARY" ]]; then CMD+=(--task640v3-ref-summary "$TASK640V3_REF_SUMMARY"); fi
if [[ -n "$TASK640V2_REF_SUMMARY" ]]; then CMD+=(--task640v2-ref-summary "$TASK640V2_REF_SUMMARY"); fi
if [[ "$FORCE_REBUILD" == "1" ]]; then CMD+=(--force-rebuild); fi
"${CMD[@]}"
