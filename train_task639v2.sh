#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task639v2_t${TEACHER_TASK_ID}}"
RUN_MODE="${RUN_MODE:-smoke}"
RUN_EXPORT="${RUN_EXPORT:-0}"
RUN_DATASET="${RUN_DATASET:-0}"
RUN_EVAL="${RUN_EVAL:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-policy_models}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task639v2_teacher${TEACHER_TASK_ID}_utility.pt}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
MAX_EPOCHS="${MAX_EPOCHS:-3}"
PATIENCE="${PATIENCE:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
HIDDEN_DIM="${HIDDEN_DIM:-96}"
LR="${LR:-0.0015}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
DROPOUT="${DROPOUT:-0.1}"
AUX_WEIGHT="${AUX_WEIGHT:-0.1}"
LAMBDA_ACTION_CE="${LAMBDA_ACTION_CE:-0.25}"
PARTIAL_ROLLOUT_MIX="${PARTIAL_ROLLOUT_MIX:-0.5}"
ROLLOUT_ROUNDS="${ROLLOUT_ROUNDS:-2}"
SELECTION_METRIC="${SELECTION_METRIC:-induced_seld}"
SELECTION_SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST:-}"
SELECTION_EVALUATOR_TASK_ID="${SELECTION_EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
SELECTION_EVALUATOR_JOB_ID="${SELECTION_EVALUATOR_JOB_ID:-oracle${SELECTION_EVALUATOR_TASK_ID}}"
UTILITY_TARGET_MODE="${UTILITY_TARGET_MODE:-temp_softmax}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
UTILITY_ZSCORE_CLIP="${UTILITY_ZSCORE_CLIP:-3.0}"
PREFERENCE_RANK_WEIGHT="${PREFERENCE_RANK_WEIGHT:-0.4}"
PREFERENCE_RANK_MARGIN="${PREFERENCE_RANK_MARGIN:-1.0}"
PREFERENCE_TOP1_WEIGHT="${PREFERENCE_TOP1_WEIGHT:-0.5}"
SWITCH_COST="${SWITCH_COST:-0.01}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.005,0.01,0.02}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"

if [[ "${RUN_MODE}" == "smoke" ]]; then
    DATASET_PATH="${DATASET_PATH:-/tmp/task639v2_smoke.pt}"
    SELECTION_SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
    TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smoke636/summary.json}"
    TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smoke/summary.json}"
    TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635/summary.json}"
fi

if [[ "${RUN_DATASET}" == "1" ]]; then
    OUT_TAG="task639v2_${RUN_MODE}"
    BUILD_DATASET_PATH="${DATASET_PATH}"
    if [[ "${RUN_MODE}" == "smoke" ]]; then
        BUILD_DATASET_PATH="${DATASET_PATH:-/tmp/task639v2_smoke.pt}"
    fi
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    OUTPUT_PATH="${BUILD_DATASET_PATH}" \
    OUTPUT_TAG="${OUT_TAG}" \
    TASK636_UTILITY=1 \
    TASK636_ACTION_YAW_DEGS='-90,-60,-30,0,30,60,90' \
    TASK636_UTILITY_DEVICE_ARG="${DEVICE_ARG}" \
    TASK636_EVALUATOR_JOB_ID="${SELECTION_EVALUATOR_JOB_ID}" \
    SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST}" \
    OVERWRITE=1 \
    bash run_task63_build_dataset.sh
fi

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task639v2_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task639v2 Train 시작 ==="
echo "JOB_ID=${JOB_ID}, TEACHER_TASK_ID=${TEACHER_TASK_ID}, DATASET_PATH=${DATASET_PATH}"

CMD=(
    conda run -n seld python train_task63_policy.py
    --variant task639v2
    --dataset-path "${DATASET_PATH}"
    --job-id "${JOB_ID}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --output-dir "${OUTPUT_DIR}"
    --device "${DEVICE_ARG}"
    --batch-size "${BATCH_SIZE}"
    --max-epochs "${MAX_EPOCHS}"
    --patience "${PATIENCE}"
    --lr "${LR}"
    --weight-decay "${WEIGHT_DECAY}"
    --dropout "${DROPOUT}"
    --hidden-dim "${HIDDEN_DIM}"
    --aux-weight "${AUX_WEIGHT}"
    --lambda-action-ce "${LAMBDA_ACTION_CE}"
    --partial-rollout-mix "${PARTIAL_ROLLOUT_MIX}"
    --rollout-rounds "${ROLLOUT_ROUNDS}"
    --selection-metric "${SELECTION_METRIC}"
    --selection-subset-manifest "${SELECTION_SUBSET_MANIFEST}"
    --selection-evaluator-task-id "${SELECTION_EVALUATOR_TASK_ID}"
    --selection-evaluator-job-id "${SELECTION_EVALUATOR_JOB_ID}"
    --utility-target-mode "${UTILITY_TARGET_MODE}"
    --utility-temperature "${UTILITY_TEMPERATURE}"
    --utility-zscore-clip "${UTILITY_ZSCORE_CLIP}"
    --preference-rank-weight "${PREFERENCE_RANK_WEIGHT}"
    --preference-rank-margin "${PREFERENCE_RANK_MARGIN}"
    --preference-top1-weight "${PREFERENCE_TOP1_WEIGHT}"
    --switch-cost-eval "${SWITCH_COST}"
)
"${CMD[@]}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    RUN_MODE="${RUN_MODE}" \
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="${OUTPUT_DIR}/task639v2_${JOB_ID}/best.pt" \
    DEVICE_ARG="${DEVICE_ARG}" \
    SWITCH_COST="${SWITCH_COST}" \
    SWITCH_COSTS="${SWITCH_COSTS}" \
    TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY}" \
    TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY}" \
    TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY}" \
    bash run_task639v2_eval.sh
fi
