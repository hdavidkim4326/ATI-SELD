#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
STATE_VARIANT=${STATE_VARIANT:-state_a}
OBJECTIVE=${OBJECTIVE:-soft}
JOB_ID=${JOB_ID:-task830_${OBJECTIVE}_${STATE_VARIANT}_smoke_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
DATASET_ROOT=${DATASET_ROOT:-results_l2/task830_bandit/dataset_smoke_t${TEACHER_TASK_ID}}
DATASET_NPZ=${DATASET_NPZ:-${DATASET_ROOT}/dataset.npz}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task830_bandit/${JOB_ID}}
HIDDEN_DIM=${HIDDEN_DIM:-128}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-256}
MAX_EPOCHS=${MAX_EPOCHS:-30}
REWARD_TAU=${REWARD_TAU:-0.01}
MARGIN_SCALE=${MARGIN_SCALE:-0.01}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

mkdir -p "${OUTPUT_ROOT}"

conda run -n "${CONDA_ENV}" python task830_pipeline.py train \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --dataset-npz "${DATASET_NPZ}" \
  --state-variant "${STATE_VARIANT}" \
  --objective "${OBJECTIVE}" \
  --device "${DEVICE_ARG}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --batch-size "${BATCH_SIZE}" \
  --max-epochs "${MAX_EPOCHS}" \
  --reward-tau "${REWARD_TAU}" \
  --margin-scale "${MARGIN_SCALE}" \
  --checkpoint-path "${OUTPUT_ROOT}/best.pt" \
  --summary-json "${OUTPUT_ROOT}/summary.json" \
  --train-csv "${OUTPUT_ROOT}/train_log.csv" \
  --seed "${SEED}"
