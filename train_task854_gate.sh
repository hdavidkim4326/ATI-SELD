#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smallval}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task854_gate_${RUN_MODE}_hardprune_t${TEACHER_TASK_ID}}
CONDA_ENV=${CONDA_ENV:-seld}
DEVICE_ARG=${DEVICE_ARG:-auto}
LIVE_OUTPUT=${LIVE_OUTPUT:-1}
BUILD_DATASET=${BUILD_DATASET:-1}

SIMULATOR_PATH=${SIMULATOR_PATH:-results_l2/task650_simulator/task650_${RUN_MODE}_t${TEACHER_TASK_ID}_strongabs/simulator.pt}
DUAL_TEACHER_PATH=${DUAL_TEACHER_PATH:-results_l2/task850_dual_teacher/task850_${RUN_MODE}_dual_oracle_t${TEACHER_TASK_ID}/teacher.pt}
SELECTOR_CHECKPOINT_PATH=${SELECTOR_CHECKPOINT_PATH:-results_l2/task851_selector_models/task851_selector_${RUN_MODE}_dualv1distill_v3_t${TEACHER_TASK_ID}/best.pt}

DATASET_PATH=${DATASET_PATH:-results_l2/task854_gate_datasets/${JOB_ID}/dataset.pt}
DATASET_SUMMARY_JSON=${DATASET_SUMMARY_JSON:-results_l2/task854_gate_datasets/${JOB_ID}/summary.json}
OUT_ROOT=${OUT_ROOT:-results_l2/task854_gate_models/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}

POS_SAMPLE_WEIGHT=${POS_SAMPLE_WEIGHT:-4.0}
NEG_SAMPLE_WEIGHT=${NEG_SAMPLE_WEIGHT:-1.0}
GAIN_SCALE=${GAIN_SCALE:-40.0}
MARGIN_SCALE=${MARGIN_SCALE:-20.0}
TOP1_PROB_SCALE=${TOP1_PROB_SCALE:-15.0}
POS_ADV_MIN=${POS_ADV_MIN:-0.01}
POS_PROB_MIN=${POS_PROB_MIN:-0.55}
POS_MARGIN_MIN=${POS_MARGIN_MIN:-0.01}
POS_ENTROPY_MAX=${POS_ENTROPY_MAX:-0.75}
NEG_ADV_MAX=${NEG_ADV_MAX:-0.0}

BATCH_SIZE=${BATCH_SIZE:-256}
HIDDEN_DIM=${HIDDEN_DIM:-128}
DROPOUT=${DROPOUT:-0.1}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
MAX_EPOCHS=${MAX_EPOCHS:-20}
GRAD_CLIP=${GRAD_CLIP:-1.0}
GATE_LOSS_WEIGHT=${GATE_LOSS_WEIGHT:-1.0}
GAIN_LOSS_WEIGHT=${GAIN_LOSS_WEIGHT:-0.5}
GATE_FOCAL_GAMMA=${GATE_FOCAL_GAMMA:-2.0}
GATE_THRESHOLD=${GATE_THRESHOLD:-0.5}
GATE_THRESHOLD_VALUES=${GATE_THRESHOLD_VALUES:-0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6}
COOLDOWN_STEPS=${COOLDOWN_STEPS:-1}
GATE_PROPOSAL_GAP_MIN_DEG=${GATE_PROPOSAL_GAP_MIN_DEG:-20.0}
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
  conda run "${CONDA_RUN_ARGS[@]}" python task854_gate_build_dataset.py \
    --simulator-path "${SIMULATOR_PATH}" \
    --dual-teacher-path "${DUAL_TEACHER_PATH}" \
    --selector-checkpoint-path "${SELECTOR_CHECKPOINT_PATH}" \
    --output-path "${DATASET_PATH}" \
    --summary-json "${DATASET_SUMMARY_JSON}" \
    --device "${DEVICE_ARG}" \
    --pos-sample-weight "${POS_SAMPLE_WEIGHT}" \
    --neg-sample-weight "${NEG_SAMPLE_WEIGHT}" \
    --gain-scale "${GAIN_SCALE}" \
    --margin-scale "${MARGIN_SCALE}" \
    --top1-prob-scale "${TOP1_PROB_SCALE}" \
    --pos-adv-min "${POS_ADV_MIN}" \
    --pos-prob-min "${POS_PROB_MIN}" \
    --pos-margin-min "${POS_MARGIN_MIN}" \
    --pos-entropy-max "${POS_ENTROPY_MAX}" \
    --neg-adv-max "${NEG_ADV_MAX}"
fi

conda run "${CONDA_RUN_ARGS[@]}" python task852_gate_pipeline.py train \
  --dataset-path "${DATASET_PATH}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --dual-teacher-path "${DUAL_TEACHER_PATH}" \
  --selector-checkpoint-path "${SELECTOR_CHECKPOINT_PATH}" \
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
  --gate-loss-weight "${GATE_LOSS_WEIGHT}" \
  --gain-loss-weight "${GAIN_LOSS_WEIGHT}" \
  --gate-focal-gamma "${GATE_FOCAL_GAMMA}" \
  --gate-threshold "${GATE_THRESHOLD}" \
  --gate-threshold-values "${GATE_THRESHOLD_VALUES}" \
  --cooldown-steps "${COOLDOWN_STEPS}" \
  --gate-proposal-gap-min-deg "${GATE_PROPOSAL_GAP_MIN_DEG}" \
  --initial-yaw-mode "${INITIAL_YAW_MODE}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
