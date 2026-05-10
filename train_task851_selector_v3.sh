#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smallval}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task851_selector_${RUN_MODE}_dualv1distill_v3_t${TEACHER_TASK_ID}}
CONDA_ENV=${CONDA_ENV:-seld}
DEVICE_ARG=${DEVICE_ARG:-auto}
LIVE_OUTPUT=${LIVE_OUTPUT:-1}
BUILD_DATASET=${BUILD_DATASET:-1}

SIMULATOR_PATH=${SIMULATOR_PATH:-results_l2/task650_simulator/task650_${RUN_MODE}_t${TEACHER_TASK_ID}_strongabs/simulator.pt}
DUAL_TEACHER_PATH=${DUAL_TEACHER_PATH:-results_l2/task850_dual_teacher/task850_${RUN_MODE}_dual_oracle_t${TEACHER_TASK_ID}/teacher.pt}

DATASET_PATH=${DATASET_PATH:-results_l2/task851_selector_datasets/${JOB_ID}/dataset.pt}
DATASET_SUMMARY_JSON=${DATASET_SUMMARY_JSON:-results_l2/task851_selector_datasets/${JOB_ID}/summary.json}
OUT_ROOT=${OUT_ROOT:-results_l2/task851_selector_models/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}

SELECTOR_GATE_POSITIVE_WEIGHT=${SELECTOR_GATE_POSITIVE_WEIGHT:-2.5}
SELECTOR_NON_GATE_WEIGHT=${SELECTOR_NON_GATE_WEIGHT:-0.05}
SELECTOR_MIN_GAIN=${SELECTOR_MIN_GAIN:-0.003}
SELECTOR_MIN_MARGIN=${SELECTOR_MIN_MARGIN:-0.004}
SELECTOR_MIN_TOP1_PROB=${SELECTOR_MIN_TOP1_PROB:-0.40}
SELECTOR_MAX_ENTROPY=${SELECTOR_MAX_ENTROPY:-0.75}
SELECTOR_DROP_NON_GATE=${SELECTOR_DROP_NON_GATE:-0}
GAIN_SCALE=${GAIN_SCALE:-30.0}
MARGIN_SCALE=${MARGIN_SCALE:-30.0}
TOP1_PROB_SCALE=${TOP1_PROB_SCALE:-10.0}

BATCH_SIZE=${BATCH_SIZE:-128}
HIDDEN_DIM=${HIDDEN_DIM:-256}
DROPOUT=${DROPOUT:-0.1}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
MAX_EPOCHS=${MAX_EPOCHS:-20}
GRAD_CLIP=${GRAD_CLIP:-1.0}
SELECTOR_HARD_LOSS_WEIGHT=${SELECTOR_HARD_LOSS_WEIGHT:-0.35}
SELECTOR_SOFT_LOSS_WEIGHT=${SELECTOR_SOFT_LOSS_WEIGHT:-1.0}
SELECTOR_ANGLE_LOSS_WEIGHT=${SELECTOR_ANGLE_LOSS_WEIGHT:-0.5}
SELECTOR_SOFT_TEMPERATURE=${SELECTOR_SOFT_TEMPERATURE:-1.0}
CLASS_BALANCE_GAMMA=${CLASS_BALANCE_GAMMA:-1.0}
INITIAL_YAW_MODE=${INITIAL_YAW_MODE:-random}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--90,0,90}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
SEED=${SEED:-7}

CONDA_RUN_ARGS=(-n "${CONDA_ENV}")
if [[ "${LIVE_OUTPUT}" == "1" ]]; then
  CONDA_RUN_ARGS+=(--no-capture-output)
fi

mkdir -p "$(dirname "${DATASET_PATH}")" "${OUT_ROOT}"

if [[ "${BUILD_DATASET}" == "1" ]]; then
  conda run "${CONDA_RUN_ARGS[@]}" python task851_selector_pipeline.py build-dataset \
    --simulator-path "${SIMULATOR_PATH}" \
    --dual-teacher-path "${DUAL_TEACHER_PATH}" \
    --output-path "${DATASET_PATH}" \
    --summary-json "${DATASET_SUMMARY_JSON}" \
    --selector-gate-positive-weight "${SELECTOR_GATE_POSITIVE_WEIGHT}" \
    --selector-non-gate-weight "${SELECTOR_NON_GATE_WEIGHT}" \
    --selector-min-gain "${SELECTOR_MIN_GAIN}" \
    --selector-min-margin "${SELECTOR_MIN_MARGIN}" \
    --selector-min-top1-prob "${SELECTOR_MIN_TOP1_PROB}" \
    --selector-max-entropy "${SELECTOR_MAX_ENTROPY}" \
    --selector-drop-non-gate "${SELECTOR_DROP_NON_GATE}" \
    --gain-scale "${GAIN_SCALE}" \
    --margin-scale "${MARGIN_SCALE}" \
    --top1-prob-scale "${TOP1_PROB_SCALE}"
fi

conda run "${CONDA_RUN_ARGS[@]}" python task851_selector_pipeline.py train \
  --dataset-path "${DATASET_PATH}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --dual-teacher-path "${DUAL_TEACHER_PATH}" \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --batch-size "${BATCH_SIZE}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --dropout "${DROPOUT}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-epochs "${MAX_EPOCHS}" \
  --grad-clip "${GRAD_CLIP}" \
  --selector-hard-loss-weight "${SELECTOR_HARD_LOSS_WEIGHT}" \
  --selector-soft-loss-weight "${SELECTOR_SOFT_LOSS_WEIGHT}" \
  --selector-angle-loss-weight "${SELECTOR_ANGLE_LOSS_WEIGHT}" \
  --selector-soft-temperature "${SELECTOR_SOFT_TEMPERATURE}" \
  --class-balance-gamma "${CLASS_BALANCE_GAMMA}" \
  --initial-yaw-mode "${INITIAL_YAW_MODE}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
