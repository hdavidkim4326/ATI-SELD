#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smoke}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task802_${RUN_MODE}_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
CHUNK_SEGMENTS=${CHUNK_SEGMENTS:-2}
CHUNK_STRIDE=${CHUNK_STRIDE:-2}
DELTA_ACTIONS_DEG=${DELTA_ACTIONS_DEG:--15,0,15}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:--30,0,30}
HIDDEN_DIM=${HIDDEN_DIM:-128}
MAX_EPOCHS=${MAX_EPOCHS:-4}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
ENTROPY_COEF=${ENTROPY_COEF:-0.02}
SAMPLE_TEMPERATURE=${SAMPLE_TEMPERATURE:-1.5}
GRAD_CLIP=${GRAD_CLIP:-1.0}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}

if [[ "${RUN_MODE}" == "smallval" ]]; then
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}/simulator.pt"
else
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt"
fi
SIMULATOR_PATH=${SIMULATOR_PATH:-${SIMULATOR_PATH_DEFAULT}}

OUT_ROOT=${OUT_ROOT:-results_l2/task802_rl/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}

mkdir -p "${OUT_ROOT}"

conda run -n "${CONDA_ENV}" python task802_pipeline.py train \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --chunk-segments "${CHUNK_SEGMENTS}" \
  --chunk-stride "${CHUNK_STRIDE}" \
  --delta-actions-deg="${DELTA_ACTIONS_DEG}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --max-epochs "${MAX_EPOCHS}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --entropy-coef "${ENTROPY_COEF}" \
  --sample-temperature "${SAMPLE_TEMPERATURE}" \
  --grad-clip "${GRAD_CLIP}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
