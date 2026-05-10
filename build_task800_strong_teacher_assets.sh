#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smallval}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
BASE_SWITCH_COST="${BASE_SWITCH_COST:-0.005}"
TASK640_ACTION_YAW_DEGS="${TASK640_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
STRONG_TEACHER_YAW_DEGS="${STRONG_TEACHER_YAW_DEGS:-${TASK640_ACTION_YAW_DEGS}}"
STRONG_TEACHER_DEVICE_ARG="${STRONG_TEACHER_DEVICE_ARG:-auto}"
STRONG_TEACHER_EVALUATOR_JOB_ID="${STRONG_TEACHER_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
TASK640_UTILITY_DEVICE_ARG="${TASK640_UTILITY_DEVICE_ARG:-auto}"
TASK640_EVALUATOR_JOB_ID="${TASK640_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
TASK640_PATCH_SEGMENTS="${TASK640_PATCH_SEGMENTS:-3}"
TASK640_HOLD_NEAR_BEST_MARGIN="${TASK640_HOLD_NEAR_BEST_MARGIN:-0.02}"
LIMIT_FILES="${LIMIT_FILES:-0}"
LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-0}"
OVERWRITE="${OVERWRITE:-1}"

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json"
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8_strongabs_t${TEACHER_TASK_ID}.pt"
  DEFAULT_JOB_ID="task650_smallval_t${TEACHER_TASK_ID}_strongabs"
  DEFAULT_BASE_CHECKPOINT="$(latest_match "policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt")"
  DEFAULT_BASE_CHECKPOINT="${DEFAULT_BASE_CHECKPOINT:-policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt}"
else
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_DATASET_PATH="/tmp/task640_smoke_strongabs_t${TEACHER_TASK_ID}.pt"
  DEFAULT_JOB_ID="task650_smoke_t${TEACHER_TASK_ID}_strongabs"
  DEFAULT_BASE_CHECKPOINT="$(latest_match "policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt")"
  DEFAULT_BASE_CHECKPOINT="${DEFAULT_BASE_CHECKPOINT:-policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt}"
fi

SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
JOB_ID="${JOB_ID:-$DEFAULT_JOB_ID}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$DEFAULT_BASE_CHECKPOINT}"
DATASET_TAG="${DATASET_TAG:-$(basename "${DATASET_PATH}" .pt)}"
TEACHER_ACTION_DIR_TAG="${TEACHER_ACTION_DIR_TAG:-task${TEACHER_TASK_ID}_strongabs_$(echo "${STRONG_TEACHER_YAW_DEGS}" | tr ',' '_' | tr '-' 'm' | tr '+' 'p' | tr -cd '[:alnum:]_')}"

SIM_DIR="results_l2/task650_simulator/${JOB_ID}"
SIM_PATH="${SIM_PATH:-${SIM_DIR}/simulator.pt}"
SIM_SUMMARY_JSON="${SIM_SUMMARY_JSON:-${SIM_DIR}/summary.json}"
SIM_SUMMARY_MD="${SIM_SUMMARY_MD:-${SIM_DIR}/summary.md}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task800_strong_teacher_assets_${RUN_MODE}_t${TEACHER_TASK_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Strong Teacher Asset Build 시작 ==="
echo "RUN_MODE=${RUN_MODE}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "SIM_PATH=${SIM_PATH}"
echo "SUBSET_MANIFEST=${SUBSET_MANIFEST}"
echo "BASE_CHECKPOINT=${BASE_CHECKPOINT}"
echo "STRONG_TEACHER_YAW_DEGS=${STRONG_TEACHER_YAW_DEGS}"
echo "LIMIT_FILES=${LIMIT_FILES} LIMIT_PER_SPLIT=${LIMIT_PER_SPLIT}"

BUILD_DATASET_CMD=(
  conda run -n seld python build_task63_dataset.py
  --teacher-task-id "${TEACHER_TASK_ID}"
  --output-path "${DATASET_PATH}"
  --output-tag "${DATASET_TAG}"
  --subset-manifest "${SUBSET_MANIFEST}"
  --teacher-source strong_abs_oracle
  --teacher-action-dir-tag "${TEACHER_ACTION_DIR_TAG}"
  --strong-teacher-yaw-degs="${STRONG_TEACHER_YAW_DEGS}"
  --strong-teacher-device "${STRONG_TEACHER_DEVICE_ARG}"
  --strong-teacher-evaluator-job-id "${STRONG_TEACHER_EVALUATOR_JOB_ID}"
  --task640-all-prevyaw
  --task640-action-yaw-degs="${TASK640_ACTION_YAW_DEGS}"
  --task640-utility-device "${TASK640_UTILITY_DEVICE_ARG}"
  --task640-evaluator-job-id "${TASK640_EVALUATOR_JOB_ID}"
  --task640-patch-segments "${TASK640_PATCH_SEGMENTS}"
  --task640-hold-near-best-margin "${TASK640_HOLD_NEAR_BEST_MARGIN}"
)
if [[ "${LIMIT_FILES}" != "0" ]]; then
  BUILD_DATASET_CMD+=(--limit-files "${LIMIT_FILES}")
fi
if [[ "${LIMIT_PER_SPLIT}" != "0" ]]; then
  BUILD_DATASET_CMD+=(--limit-per-split "${LIMIT_PER_SPLIT}")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  BUILD_DATASET_CMD+=(--overwrite)
fi
"${BUILD_DATASET_CMD[@]}"

SIM_SUBSET_MANIFEST="${SUBSET_MANIFEST}"
if [[ "${LIMIT_FILES}" != "0" || "${LIMIT_PER_SPLIT}" != "0" ]]; then
  SIM_SUBSET_MANIFEST="/tmp/$(basename "${DATASET_PATH}" .pt)_subset.json"
  conda run -n seld python -c "import json, torch; payload=torch.load('${DATASET_PATH}', map_location='cpu', weights_only=False); file_ids=sorted(payload['files'].keys()); json.dump({'file_ids': file_ids}, open('${SIM_SUBSET_MANIFEST}', 'w', encoding='utf-8')); print('${SIM_SUBSET_MANIFEST}')"
fi

conda run -n seld python task650_pipeline.py build \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --dataset-path "${DATASET_PATH}" \
  --base-checkpoint "${BASE_CHECKPOINT}" \
  --subset-manifest "${SIM_SUBSET_MANIFEST}" \
  --base-switch-cost "${BASE_SWITCH_COST}" \
  --device "${DEVICE_ARG}" \
  --output-path "${SIM_PATH}" \
  --summary-json "${SIM_SUMMARY_JSON}" \
  --summary-md "${SIM_SUMMARY_MD}"

echo "DATASET_PATH=${DATASET_PATH}"
echo "SIM_PATH=${SIM_PATH}"
