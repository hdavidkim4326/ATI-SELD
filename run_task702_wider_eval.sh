#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SUBSET_SPLIT="${SUBSET_SPLIT:-val}"
SUBSET_TAG="${SUBSET_TAG:-val78}"
MAX_FILES="${MAX_FILES:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_${SUBSET_TAG}_subset.json}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task640_teacher${TEACHER_TASK_ID}_allprevyaw.pt}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_20260328_193846/best.pt}"
TASK700_JOB_ID="${TASK700_JOB_ID:-task700_${SUBSET_TAG}_t${TEACHER_TASK_ID}}"
TASK702_JOB_ID="${TASK702_JOB_ID:-task702_${SUBSET_TAG}_t${TEACHER_TASK_ID}}"
SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_${SUBSET_TAG}_t${TEACHER_TASK_ID}/simulator.pt}"
TASK700_FEATURE_PATH="${TASK700_FEATURE_PATH:-results_l2/task700_features/${TASK700_JOB_ID}/feature_bank.pt}"
TASK700_TARGET_PATH="${TASK700_TARGET_PATH:-results_l2/task700_targets/${TASK700_JOB_ID}/target_cache.pt}"
TASK702_TARGET_PATH="${TASK702_TARGET_PATH:-results_l2/task702_targets/${TASK702_JOB_ID}/target_payload.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task702_wider_eval/${SUBSET_TAG}}"
PLANNER_BEST_SELD="${PLANNER_BEST_SELD:-nan}"
H128_CHECKPOINT="${H128_CHECKPOINT:-results_l2/task702_classifier/cls_h1_h128_selectorA/best.pt}"
H256_CHECKPOINT="${H256_CHECKPOINT:-results_l2/task702_classifier/cls_h1_h256_selectorA/best.pt}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

"${PYTHON_BIN[@]}" make_task63_subset_manifest.py \
  --dataset-path "$DATASET_PATH" \
  --split "$SUBSET_SPLIT" \
  --tag "$SUBSET_TAG" \
  --max-files "$MAX_FILES" \
  --output-path "$SUBSET_MANIFEST"

RUN_MODE=smallval \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="$TASK700_JOB_ID" \
DEVICE_ARG="$DEVICE_ARG" \
DATASET_PATH="$DATASET_PATH" \
BASE_CHECKPOINT="$BASE_CHECKPOINT" \
SUBSET_MANIFEST="$SUBSET_MANIFEST" \
SIMULATOR_PATH="$SIMULATOR_PATH" \
OUTPUT_PATH="$TASK700_FEATURE_PATH" \
./build_task700_features.sh

RUN_MODE=smallval \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="$TASK700_JOB_ID" \
FEATURE_PATH="$TASK700_FEATURE_PATH" \
OUTPUT_PATH="$TASK700_TARGET_PATH" \
./build_task700_targets.sh

RUN_MODE=smallval \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="$TASK702_JOB_ID" \
TASK700_JOB_ID="$TASK700_JOB_ID" \
TASK700_TARGET_PATH="$TASK700_TARGET_PATH" \
OUTPUT_PATH="$TASK702_TARGET_PATH" \
./build_task702_targets.sh

"${PYTHON_BIN[@]}" task702_existing_eval.py \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --dataset-path "$DATASET_PATH" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --target-payload-path "$TASK702_TARGET_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --task640-switch-cost 0.005 \
  --planner-best-seld "$PLANNER_BEST_SELD" \
  --device "$DEVICE_ARG" \
  --output-root "$OUTPUT_ROOT" \
  --variant cls_h1_h128_selectorA "$H128_CHECKPOINT" \
  --variant cls_h1_h256_selectorA "$H256_CHECKPOINT"
