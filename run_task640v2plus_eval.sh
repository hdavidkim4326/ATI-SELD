#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
ABLATION_TAG="${ABLATION_TAG:-weakrank_w0p5_g0p005}"
VARIANT_TAG="${VARIANT_TAG:-task640v2plus_${ABLATION_TAG}}"

if [[ -z "${JOB_ID:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    JOB_ID="${ABLATION_TAG}_smallval_t${TEACHER_TASK_ID}"
  else
    JOB_ID="${ABLATION_TAG}_smoke_t${TEACHER_TASK_ID}"
  fi
fi

if [[ -z "${DATASET_PATH:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  else
    DATASET_PATH="/tmp/task640_smoke.pt"
  fi
fi

if [[ -z "${SUBSET_MANIFEST:-}" ]]; then
  if [[ "$RUN_MODE" == "smallval" ]]; then
    SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  else
    SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  fi
fi

DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.001}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"

if [[ -z "${CHECKPOINT_PATH:-}" ]]; then
  CHECKPOINT_PATH="policy_models/${VARIANT_TAG}_${JOB_ID}/best.pt"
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
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"

CMD=(
  conda run -n seld python eval_task640.py
  --checkpoint "$CHECKPOINT_PATH"
  --dataset-path "$DATASET_PATH"
  --teacher-task-id "$TEACHER_TASK_ID"
  --evaluator-task-id "$TEACHER_TASK_ID"
  --evaluator-job-id "oracle${TEACHER_TASK_ID}"
  --device "$DEVICE_ARG"
  --subset-manifest "$SUBSET_MANIFEST"
  --switch-cost "$SWITCH_COST"
  --switch-cost-sweep "$SWITCH_COSTS"
  --task634-ref-summary "$TASK634_REF_SUMMARY"
  --task635-ref-summary "$TASK635_REF_SUMMARY"
  --task636-ref-summary "$TASK636_REF_SUMMARY"
  --task639v3-ref-summary "$TASK639V3_REF_SUMMARY"
  --task640v3-ref-summary "$TASK640V3_REF_SUMMARY"
  --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
)

if [[ "$FORCE_REBUILD" == "1" ]]; then
  CMD+=(--force-rebuild)
fi

"${CMD[@]}"
