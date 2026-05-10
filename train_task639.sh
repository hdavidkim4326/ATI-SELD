#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task639_t${TEACHER_TASK_ID}}"
RUN_MODE="${RUN_MODE:-smoke}"
RUN_EXPORT="${RUN_EXPORT:-auto}"
RUN_DATASET="${RUN_DATASET:-auto}"
RUN_EVAL="${RUN_EVAL:-1}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.01}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.005,0.01,0.02}"
PARTIAL_ROLLOUT_MIX="${PARTIAL_ROLLOUT_MIX:-0.5}"
ROLLOUT_ROUNDS="${ROLLOUT_ROUNDS:-2}"
UTILITY_TARGET_MODE="${UTILITY_TARGET_MODE:-temp_softmax}"
UTILITY_ZSCORE_CLIP="${UTILITY_ZSCORE_CLIP:-3.0}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
PREFERENCE_RANK_WEIGHT="${PREFERENCE_RANK_WEIGHT:-0.25}"
PREFERENCE_RANK_MARGIN="${PREFERENCE_RANK_MARGIN:-1.0}"

FULL_DATASET_PATH="policy_datasets/task639_teacher${TEACHER_TASK_ID}_utility.pt"
SMOKE_DATASET_PATH="/tmp/task639_smoke.pt"
SMALLVAL_DATASET_PATH="/tmp/task639_smalltrain2_smallval8.pt"

if [[ "${RUN_MODE}" == "smoke" ]]; then
    DATASET_PATH="${DATASET_PATH:-${SMOKE_DATASET_PATH}}"
    DATASET_SUBSET_MANIFEST="${DATASET_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
    SELECTION_SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
    MAX_EPOCHS="${MAX_EPOCHS:-2}"
    PATIENCE="${PATIENCE:-0}"
    BATCH_SIZE="${BATCH_SIZE:-8}"
    HIDDEN_DIM="${HIDDEN_DIM:-96}"
elif [[ "${RUN_MODE}" == "smallval" ]]; then
    DATASET_PATH="${DATASET_PATH:-${SMALLVAL_DATASET_PATH}}"
    DATASET_SUBSET_MANIFEST="${DATASET_SUBSET_MANIFEST:-policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json}"
    SELECTION_SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smallval8_subset.json}"
    LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-0}"
    MAX_EPOCHS="${MAX_EPOCHS:-6}"
    PATIENCE="${PATIENCE:-2}"
    BATCH_SIZE="${BATCH_SIZE:-24}"
    HIDDEN_DIM="${HIDDEN_DIM:-160}"
else
    DATASET_PATH="${DATASET_PATH:-${FULL_DATASET_PATH}}"
    DATASET_SUBSET_MANIFEST="${DATASET_SUBSET_MANIFEST:-}"
    SELECTION_SUBSET_MANIFEST="${SELECTION_SUBSET_MANIFEST:-policy_datasets/subsets/task63_smallval8_subset.json}"
    LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-0}"
    MAX_EPOCHS="${MAX_EPOCHS:-30}"
    PATIENCE="${PATIENCE:-6}"
    BATCH_SIZE="${BATCH_SIZE:-64}"
    HIDDEN_DIM="${HIDDEN_DIM:-256}"
fi
LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT:-0}"

TASK636_ACTION_YAW_DEGS="${TASK636_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
TASK636_UTILITY_DEVICE_ARG="${TASK636_UTILITY_DEVICE_ARG:-auto}"
TASK636_EVALUATOR_JOB_ID="${TASK636_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
SELECTION_METRIC="${SELECTION_METRIC:-induced_seld}"
SELECTION_EVALUATOR_TASK_ID="${SELECTION_EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
SELECTION_EVALUATOR_JOB_ID="${SELECTION_EVALUATOR_JOB_ID:-oracle${SELECTION_EVALUATOR_TASK_ID}}"
LR="${LR:-0.0015}"
DROPOUT="${DROPOUT:-0.15}"
AUX_WEIGHT="${AUX_WEIGHT:-0.2}"
LAMBDA_ACTION_CE="${LAMBDA_ACTION_CE:-0.5}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task639_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task639 시작 ==="
echo "RUN_MODE=${RUN_MODE}, TEACHER_TASK_ID=${TEACHER_TASK_ID}, JOB_ID=${JOB_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "UTILITY_TARGET_MODE=${UTILITY_TARGET_MODE}, PARTIAL_ROLLOUT_MIX=${PARTIAL_ROLLOUT_MIX}, SWITCH_COSTS=${SWITCH_COSTS}"
echo "PREFERENCE_RANK_WEIGHT=${PREFERENCE_RANK_WEIGHT}, PREFERENCE_RANK_MARGIN=${PREFERENCE_RANK_MARGIN}"
echo "DATASET_SUBSET_MANIFEST=${DATASET_SUBSET_MANIFEST:-none}"
echo "SELECTION_SUBSET_MANIFEST=${SELECTION_SUBSET_MANIFEST:-none}"
echo "LOG_FILE=${LOG_FILE}"

DO_EXPORT=1
if [[ "${RUN_EXPORT}" == "0" ]]; then
    DO_EXPORT=0
elif [[ "${RUN_EXPORT}" == "auto" ]]; then
    TEACHER_DIR="teacher_actions/task${TEACHER_TASK_ID}_realistic_u10_s30"
    if [[ "${TEACHER_TASK_ID}" == "612" ]]; then
        TEACHER_DIR="teacher_actions/task612_realistic_u5_s30"
    elif [[ "${TEACHER_TASK_ID}" == "613" ]]; then
        TEACHER_DIR="teacher_actions/task613_realistic_u10_s60"
    fi
    if [[ -d "${TEACHER_DIR}" ]] && find "${TEACHER_DIR}" -name '*.csv' -print -quit | grep -q .; then
        DO_EXPORT=0
    fi
fi
if [[ "${DO_EXPORT}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" bash run_task63_export_teacher.sh
fi

DO_DATASET=1
if [[ "${RUN_DATASET}" == "0" ]]; then
    DO_DATASET=0
elif [[ "${RUN_DATASET}" == "auto" ]]; then
    if [[ -f "${DATASET_PATH}" ]]; then
        DO_DATASET=0
    fi
fi
if [[ "${DO_DATASET}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    OUTPUT_PATH="${DATASET_PATH}" \
    OUTPUT_TAG="task639_teacher${TEACHER_TASK_ID}_${RUN_MODE}" \
    OVERWRITE=1 \
    TASK636_UTILITY=1 \
    TASK636_ACTION_YAW_DEGS="${TASK636_ACTION_YAW_DEGS}" \
    TASK636_UTILITY_DEVICE_ARG="${TASK636_UTILITY_DEVICE_ARG}" \
    TASK636_EVALUATOR_JOB_ID="${TASK636_EVALUATOR_JOB_ID}" \
    SUBSET_MANIFEST="${DATASET_SUBSET_MANIFEST}" \
    LIMIT_PER_SPLIT="${LIMIT_PER_SPLIT}" \
    bash run_task63_build_dataset.sh
fi

conda run -n seld python train_task63_policy.py \
    --variant task639 \
    --dataset-path "${DATASET_PATH}" \
    --job-id "${JOB_ID}" \
    --teacher-task-id "${TEACHER_TASK_ID}" \
    --device "${DEVICE_ARG}" \
    --max-epochs "${MAX_EPOCHS}" \
    --patience "${PATIENCE}" \
    --batch-size "${BATCH_SIZE}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --lr "${LR}" \
    --dropout "${DROPOUT}" \
    --aux-weight "${AUX_WEIGHT}" \
    --lambda-action-ce "${LAMBDA_ACTION_CE}" \
    --switch-cost-eval "${SWITCH_COST}" \
    --partial-rollout-mix "${PARTIAL_ROLLOUT_MIX}" \
    --rollout-rounds "${ROLLOUT_ROUNDS}" \
    --selection-metric "${SELECTION_METRIC}" \
    --selection-subset-manifest "${SELECTION_SUBSET_MANIFEST}" \
    --selection-evaluator-task-id "${SELECTION_EVALUATOR_TASK_ID}" \
    --selection-evaluator-job-id "${SELECTION_EVALUATOR_JOB_ID}" \
    --utility-target-mode "${UTILITY_TARGET_MODE}" \
    --utility-zscore-clip "${UTILITY_ZSCORE_CLIP}" \
    --utility-temperature "${UTILITY_TEMPERATURE}" \
    --preference-rank-weight "${PREFERENCE_RANK_WEIGHT}" \
    --preference-rank-margin "${PREFERENCE_RANK_MARGIN}"

if [[ "${RUN_EVAL}" == "1" ]]; then
    TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
    JOB_ID="${JOB_ID}" \
    RUN_MODE="${RUN_MODE}" \
    DATASET_PATH="${DATASET_PATH}" \
    CHECKPOINT_PATH="policy_models/task639_${JOB_ID}/best.pt" \
    DEVICE_ARG="${DEVICE_ARG}" \
    SWITCH_COST="${SWITCH_COST}" \
    SWITCH_COSTS="${SWITCH_COSTS}" \
    bash run_task639_eval.sh
fi

echo "CHECKPOINT_PATH=policy_models/task639_${JOB_ID}/best.pt"
