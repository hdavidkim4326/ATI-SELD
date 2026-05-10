#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smallval}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task850_${RUN_MODE}_strongabs_t${TEACHER_TASK_ID}}
CONDA_ENV=${CONDA_ENV:-seld}
DEVICE_ARG=${DEVICE_ARG:-auto}
LIVE_OUTPUT=${LIVE_OUTPUT:-1}
BUILD_DATASET=${BUILD_DATASET:-1}
SIMULATOR_PATH=${SIMULATOR_PATH:-results_l2/task650_simulator/task650_${RUN_MODE}_t${TEACHER_TASK_ID}_strongabs/simulator.pt}
DUAL_TEACHER_PATH=${DUAL_TEACHER_PATH:-}
DATASET_PATH=${DATASET_PATH:-results_l2/task850_datasets/${JOB_ID}/dataset.pt}
DATASET_SUMMARY_JSON=${DATASET_SUMMARY_JSON:-results_l2/task850_datasets/${JOB_ID}/summary.json}
OUT_ROOT=${OUT_ROOT:-results_l2/task850_models/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}

SEQ_LEN=${SEQ_LEN:-32}
STRIDE=${STRIDE:-8}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--90,0,90}
TARGET_HORIZON_STEPS=${TARGET_HORIZON_STEPS:-3}
TARGET_HORIZON_DECAY=${TARGET_HORIZON_DECAY:-0.7}
GATE_ADV_MIN=${GATE_ADV_MIN:-0.08}
GATE_PROPOSAL_GAP_MIN_DEG=${GATE_PROPOSAL_GAP_MIN_DEG:-20.0}
SELECTOR_NON_SILENCE_WEIGHT=${SELECTOR_NON_SILENCE_WEIGHT:-1.0}
SELECTOR_GATE_POSITIVE_WEIGHT=${SELECTOR_GATE_POSITIVE_WEIGHT:-1.0}
SELECTOR_NON_GATE_WEIGHT=${SELECTOR_NON_GATE_WEIGHT:-0.25}

BATCH_SIZE=${BATCH_SIZE:-16}
HIDDEN_DIM=${HIDDEN_DIM:-128}
NUM_LAYERS=${NUM_LAYERS:-1}
DROPOUT=${DROPOUT:-0.1}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
MAX_EPOCHS=${MAX_EPOCHS:-20}
GRAD_CLIP=${GRAD_CLIP:-1.0}
GATE_LOSS_WEIGHT=${GATE_LOSS_WEIGHT:-2.0}
SELECTOR_LOSS_WEIGHT=${SELECTOR_LOSS_WEIGHT:-2.0}
SELECTOR_HARD_LOSS_WEIGHT=${SELECTOR_HARD_LOSS_WEIGHT:-1.0}
SELECTOR_SOFT_LOSS_WEIGHT=${SELECTOR_SOFT_LOSS_WEIGHT:-1.0}
SELECTOR_SOFT_TEMPERATURE=${SELECTOR_SOFT_TEMPERATURE:-1.0}
GATE_FOCAL_GAMMA=${GATE_FOCAL_GAMMA:-2.0}
GATE_THRESHOLD=${GATE_THRESHOLD:-0.5}
GATE_THRESHOLD_VALUES=${GATE_THRESHOLD_VALUES:-0.05,0.1,0.15,0.2,0.3,0.4,0.5}
COOLDOWN_STEPS=${COOLDOWN_STEPS:-1}
SELECTOR_PRETRAIN_EPOCHS=${SELECTOR_PRETRAIN_EPOCHS:-3}
INITIAL_YAW_MODE=${INITIAL_YAW_MODE:-random}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
SEED=${SEED:-7}

CONDA_RUN_ARGS=(-n "${CONDA_ENV}")
if [[ "${LIVE_OUTPUT}" == "1" ]]; then
  CONDA_RUN_ARGS+=(--no-capture-output)
fi

mkdir -p "$(dirname "${DATASET_PATH}")" "${OUT_ROOT}"

if [[ "${BUILD_DATASET}" == "1" ]]; then
  conda run "${CONDA_RUN_ARGS[@]}" python task850_pipeline.py build-dataset \
    --simulator-path "${SIMULATOR_PATH}" \
    --output-path "${DATASET_PATH}" \
    --summary-json "${DATASET_SUMMARY_JSON}" \
    --dual-teacher-path "${DUAL_TEACHER_PATH}" \
    --seq-len "${SEQ_LEN}" \
    --stride "${STRIDE}" \
    --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
    --target-horizon-steps "${TARGET_HORIZON_STEPS}" \
    --target-horizon-decay "${TARGET_HORIZON_DECAY}" \
    --gate-adv-min "${GATE_ADV_MIN}" \
    --gate-proposal-gap-min-deg "${GATE_PROPOSAL_GAP_MIN_DEG}" \
    --selector-non-silence-weight "${SELECTOR_NON_SILENCE_WEIGHT}" \
    --selector-gate-positive-weight "${SELECTOR_GATE_POSITIVE_WEIGHT}" \
    --selector-non-gate-weight "${SELECTOR_NON_GATE_WEIGHT}"
fi

conda run "${CONDA_RUN_ARGS[@]}" python task850_pipeline.py train \
  --dataset-path "${DATASET_PATH}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --batch-size "${BATCH_SIZE}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --num-layers "${NUM_LAYERS}" \
  --dropout "${DROPOUT}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-epochs "${MAX_EPOCHS}" \
  --grad-clip "${GRAD_CLIP}" \
  --gate-loss-weight "${GATE_LOSS_WEIGHT}" \
  --selector-loss-weight "${SELECTOR_LOSS_WEIGHT}" \
  --selector-hard-loss-weight "${SELECTOR_HARD_LOSS_WEIGHT}" \
  --selector-soft-loss-weight "${SELECTOR_SOFT_LOSS_WEIGHT}" \
  --selector-soft-temperature "${SELECTOR_SOFT_TEMPERATURE}" \
  --gate-focal-gamma "${GATE_FOCAL_GAMMA}" \
  --gate-threshold "${GATE_THRESHOLD}" \
  --gate-threshold-values "${GATE_THRESHOLD_VALUES}" \
  --cooldown-steps "${COOLDOWN_STEPS}" \
  --gate-proposal-gap-min-deg "${GATE_PROPOSAL_GAP_MIN_DEG}" \
  --selector-pretrain-epochs "${SELECTOR_PRETRAIN_EPOCHS}" \
  --initial-yaw-mode "${INITIAL_YAW_MODE}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
