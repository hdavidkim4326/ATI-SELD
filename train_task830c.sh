#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
STATE_VARIANT=${STATE_VARIANT:-state_a}
OBJECTIVE=${OBJECTIVE:-abstain_hard}
JOB_ID=${JOB_ID:-task830c_${OBJECTIVE}_${STATE_VARIANT}_smoke_t${TEACHER_TASK_ID}}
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
ABSTAIN_GAIN_THRESHOLD=${ABSTAIN_GAIN_THRESHOLD:-0.01}
ABSTAIN_MARGIN_THRESHOLD=${ABSTAIN_MARGIN_THRESHOLD:-0.003}
GATE_LOSS_WEIGHT=${GATE_LOSS_WEIGHT:-1.0}
ACTION_LOSS_WEIGHT=${ACTION_LOSS_WEIGHT:-1.0}
GATE_THRESHOLD_CANDIDATES=${GATE_THRESHOLD_CANDIDATES:-0.5,0.6,0.7,0.8,0.9,0.95}
GATE_POS_WEIGHT_MAX=${GATE_POS_WEIGHT_MAX:-8.0}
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
  --abstain-gain-threshold "${ABSTAIN_GAIN_THRESHOLD}" \
  --abstain-margin-threshold "${ABSTAIN_MARGIN_THRESHOLD}" \
  --gate-loss-weight "${GATE_LOSS_WEIGHT}" \
  --action-loss-weight "${ACTION_LOSS_WEIGHT}" \
  --gate-threshold-candidates "${GATE_THRESHOLD_CANDIDATES}" \
  --gate-pos-weight-max "${GATE_POS_WEIGHT_MAX}" \
  --checkpoint-path "${OUTPUT_ROOT}/best.pt" \
  --summary-json "${OUTPUT_ROOT}/summary.json" \
  --train-csv "${OUTPUT_ROOT}/train_log.csv" \
  --seed "${SEED}"
