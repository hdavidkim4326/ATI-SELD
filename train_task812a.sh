#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smoke}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task812a_${RUN_MODE}_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
CHUNK_SEGMENTS=${CHUNK_SEGMENTS:-2}
DELTA_ACTIONS_DEG=${DELTA_ACTIONS_DEG:--15,0,15}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--30,0,30}
HIDDEN_DIM=${HIDDEN_DIM:-128}
EPISODES_PER_EPOCH=${EPISODES_PER_EPOCH:-128}
VAL_EPISODES=${VAL_EPISODES:-64}
MAX_EPOCHS=${MAX_EPOCHS:-4}
LR=${LR:-2.5e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
GAMMA=${GAMMA:-0.99}
GAE_LAMBDA=${GAE_LAMBDA:-0.95}
CLIP_COEF=${CLIP_COEF:-0.2}
VALUE_COEF=${VALUE_COEF:-0.5}
ENTROPY_COEF=${ENTROPY_COEF:-0.005}
PPO_EPOCHS=${PPO_EPOCHS:-4}
MINIBATCH_SIZE=${MINIBATCH_SIZE:-64}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-1.25}
SHAPING_COEF=${SHAPING_COEF:-0.1}
SHAPING_CLIP=${SHAPING_CLIP:-0.05}
TERMINAL_COEF=${TERMINAL_COEF:-1.5}
GRAD_CLIP=${GRAD_CLIP:-1.0}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

if [[ "${RUN_MODE}" == "smallval" ]]; then
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}/simulator.pt"
else
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt"
fi
SIMULATOR_PATH=${SIMULATOR_PATH:-${SIMULATOR_PATH_DEFAULT}}

OUT_ROOT=${OUT_ROOT:-results_l2/task812a_rl/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}

mkdir -p "${OUT_ROOT}"

conda run -n "${CONDA_ENV}" python task812a_pipeline.py train \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --chunk-segments "${CHUNK_SEGMENTS}" \
  --delta-actions-deg="${DELTA_ACTIONS_DEG}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --episodes-per-epoch "${EPISODES_PER_EPOCH}" \
  --val-episodes "${VAL_EPISODES}" \
  --max-epochs "${MAX_EPOCHS}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --gamma "${GAMMA}" \
  --gae-lambda "${GAE_LAMBDA}" \
  --clip-coef "${CLIP_COEF}" \
  --value-coef "${VALUE_COEF}" \
  --entropy-coef "${ENTROPY_COEF}" \
  --ppo-epochs "${PPO_EPOCHS}" \
  --minibatch-size "${MINIBATCH_SIZE}" \
  --sample-temperature "${SAMPLE_TEMPERATURE}" \
  --shaping-coef "${SHAPING_COEF}" \
  --shaping-clip "${SHAPING_CLIP}" \
  --terminal-coef "${TERMINAL_COEF}" \
  --grad-clip "${GRAD_CLIP}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
