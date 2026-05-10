#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
STATE_VARIANT=${STATE_VARIANT:-state_a}
VARIANT=${VARIANT:-strict_gate}
DEVICE_ARG=${DEVICE_ARG:-cpu}
DATASET_ROOT=${DATASET_ROOT:-results_l2/task830_bandit/dataset_smoke_t${TEACHER_TASK_ID}}
DATASET_NPZ=${DATASET_NPZ:-${DATASET_ROOT}/dataset.npz}
JOB_ID=${JOB_ID:-task830d_${VARIANT}_${STATE_VARIANT}_smoke_t${TEACHER_TASK_ID}}
OUTPUT_ROOT=${OUTPUT_ROOT:-results_l2/task830_bandit/${JOB_ID}}
OBJECTIVE=${OBJECTIVE:-abstain_soft}
HIDDEN_DIM=${HIDDEN_DIM:-128}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
BATCH_SIZE=${BATCH_SIZE:-256}
MAX_EPOCHS=${MAX_EPOCHS:-30}
REWARD_TAU=${REWARD_TAU:-0.01}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

ABSTAIN_GAIN_THRESHOLD=${ABSTAIN_GAIN_THRESHOLD:-0.012}
ABSTAIN_MARGIN_THRESHOLD=${ABSTAIN_MARGIN_THRESHOLD:-0.01}
GATE_LOSS_WEIGHT=${GATE_LOSS_WEIGHT:-1.0}
ACTION_LOSS_WEIGHT=${ACTION_LOSS_WEIGHT:-1.0}
GATE_THRESHOLD_CANDIDATES=${GATE_THRESHOLD_CANDIDATES:-0.5,0.6,0.7,0.8,0.9,0.95,0.975,0.99}
GATE_POS_WEIGHT_MAX=${GATE_POS_WEIGHT_MAX:-8.0}
GATE_WEIGHT_MODE=${GATE_WEIGHT_MODE:-none}
GATE_MARGIN_SCALE=${GATE_MARGIN_SCALE:-0.01}
GATE_POSITIVE_BOOST=${GATE_POSITIVE_BOOST:-1.0}
GATE_NEAR_TIE_BAND=${GATE_NEAR_TIE_BAND:-0.004}
GATE_NEAR_TIE_WEIGHT=${GATE_NEAR_TIE_WEIGHT:-0.5}
GATE_WEIGHT_CLIP_MIN=${GATE_WEIGHT_CLIP_MIN:-0.25}
GATE_WEIGHT_CLIP_MAX=${GATE_WEIGHT_CLIP_MAX:-4.0}
GATE_CALIBRATION_MODE=${GATE_CALIBRATION_MODE:-reward}
GATE_CALIBRATION_REWARD_WEIGHT=${GATE_CALIBRATION_REWARD_WEIGHT:-1.0}
GATE_CALIBRATION_GAIN_WEIGHT=${GATE_CALIBRATION_GAIN_WEIGHT:-0.0}
GATE_CALIBRATION_PRECISION_WEIGHT=${GATE_CALIBRATION_PRECISION_WEIGHT:-0.0}
GATE_CALIBRATION_FALSE_WEIGHT=${GATE_CALIBRATION_FALSE_WEIGHT:-0.0}
GATE_CALIBRATION_RATE_WEIGHT=${GATE_CALIBRATION_RATE_WEIGHT:-0.0}

if [[ "${VARIANT}" == "calibrated_margin_gate" ]]; then
  GATE_WEIGHT_MODE=margin
  GATE_POSITIVE_BOOST=1.5
  GATE_NEAR_TIE_BAND=0.006
  GATE_NEAR_TIE_WEIGHT=0.35
  GATE_CALIBRATION_MODE=precision_gain
  GATE_CALIBRATION_REWARD_WEIGHT=1.0
  GATE_CALIBRATION_GAIN_WEIGHT=0.5
  GATE_CALIBRATION_PRECISION_WEIGHT=0.015
  GATE_CALIBRATION_FALSE_WEIGHT=0.02
  GATE_CALIBRATION_RATE_WEIGHT=0.002
fi

mkdir -p "${OUTPUT_ROOT}"

source /home/hdavidkim/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"
python task830_pipeline.py train \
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
  --gate-weight-mode "${GATE_WEIGHT_MODE}" \
  --gate-margin-scale "${GATE_MARGIN_SCALE}" \
  --gate-positive-boost "${GATE_POSITIVE_BOOST}" \
  --gate-near-tie-band "${GATE_NEAR_TIE_BAND}" \
  --gate-near-tie-weight "${GATE_NEAR_TIE_WEIGHT}" \
  --gate-weight-clip-min "${GATE_WEIGHT_CLIP_MIN}" \
  --gate-weight-clip-max "${GATE_WEIGHT_CLIP_MAX}" \
  --gate-calibration-mode "${GATE_CALIBRATION_MODE}" \
  --gate-calibration-reward-weight "${GATE_CALIBRATION_REWARD_WEIGHT}" \
  --gate-calibration-gain-weight "${GATE_CALIBRATION_GAIN_WEIGHT}" \
  --gate-calibration-precision-weight "${GATE_CALIBRATION_PRECISION_WEIGHT}" \
  --gate-calibration-false-weight "${GATE_CALIBRATION_FALSE_WEIGHT}" \
  --gate-calibration-rate-weight "${GATE_CALIBRATION_RATE_WEIGHT}" \
  --checkpoint-path "${OUTPUT_ROOT}/best.pt" \
  --summary-json "${OUTPUT_ROOT}/summary.json" \
  --train-csv "${OUTPUT_ROOT}/train_log.csv" \
  --task-tag task830d \
  --seed "${SEED}"
