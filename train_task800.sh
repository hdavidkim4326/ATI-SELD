#!/usr/bin/env bash
set -euo pipefail

cd /home/hdavidkim/Audio/ATI_Audio_Prior

RUN_MODE=${RUN_MODE:-smoke}
TEACHER_TASK_ID=${TEACHER_TASK_ID:-612}
JOB_ID=${JOB_ID:-task800_${RUN_MODE}_t${TEACHER_TASK_ID}}
DEVICE_ARG=${DEVICE_ARG:-auto}
EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID:-oracle612}
CHUNK_SEGMENTS=${CHUNK_SEGMENTS:-10}
ACTION_MODE=${ACTION_MODE:-delta}
DELTA_ACTIONS_DEG=${DELTA_ACTIONS_DEG:--30,-15,0,15,30}
ABSOLUTE_ACTIONS_DEG=${ABSOLUTE_ACTIONS_DEG:--90,0,90}
INITIAL_YAW_MODE=${INITIAL_YAW_MODE:-fixed}
INITIAL_YAW_CHOICES_DEG=${INITIAL_YAW_CHOICES_DEG:-0}
REWARD_MODE=${REWARD_MODE:-chunk_seld}
ORACLE_REWARD_WEIGHT=${ORACLE_REWARD_WEIGHT:-1.0}
CHUNK_REWARD_WEIGHT=${CHUNK_REWARD_WEIGHT:-1.0}
STATIC_ADV_WEIGHT=${STATIC_ADV_WEIGHT:-1.0}
TRACKING_REWARD_WEIGHT=${TRACKING_REWARD_WEIGHT:-1.0}
HIDDEN_DIM=${HIDDEN_DIM:-128}
MAX_EPOCHS=${MAX_EPOCHS:-3}
LR=${LR:-1e-3}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
ENTROPY_COEF=${ENTROPY_COEF:-1e-3}
SWITCH_PENALTY=${SWITCH_PENALTY:-0.001}
YAW_PENALTY=${YAW_PENALTY:-0.001}
GRAD_CLIP=${GRAD_CLIP:-1.0}
CURRICULUM_MANIFEST=${CURRICULUM_MANIFEST:-}
CURRICULUM_STAGES=${CURRICULUM_STAGES:-0.3,0.6,1.0}
STAGE_EPOCHS=${STAGE_EPOCHS:-}
BUILD_CURRICULUM=${BUILD_CURRICULUM:-0}
CURRICULUM_DIFFICULTY_MODE=${CURRICULUM_DIFFICULTY_MODE:-teacher_guided}
SEED=${SEED:-7}
CONDA_ENV=${CONDA_ENV:-seld}
LIVE_OUTPUT=${LIVE_OUTPUT:-1}
DCASE_DATASET_DIR=${DCASE_DATASET_DIR:-/home/datasets/DCASE2024_SELD_dataset}
DCASE_FEAT_LABEL_DIR=${DCASE_FEAT_LABEL_DIR:-${HOME}/Audio/DCASE2024_SELD_cache/seld_feat_label}
SHARED_FEAT_LABEL_DIR=${SHARED_FEAT_LABEL_DIR:-${DCASE_DATASET_DIR}/seld_feat_label}

CONDA_RUN_ARGS=(-n "${CONDA_ENV}")
if [[ "${LIVE_OUTPUT}" == "1" ]]; then
  CONDA_RUN_ARGS+=(--no-capture-output)
fi

if [[ "${RUN_MODE}" == "smallval" ]]; then
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}/simulator.pt"
else
  SIMULATOR_PATH_DEFAULT="results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt"
fi
SIMULATOR_PATH=${SIMULATOR_PATH:-${SIMULATOR_PATH_DEFAULT}}

OUT_ROOT=${OUT_ROOT:-results_l2/task800_rl/${JOB_ID}}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-${OUT_ROOT}/best.pt}
SUMMARY_JSON=${SUMMARY_JSON:-${OUT_ROOT}/summary.json}
SUMMARY_MD=${SUMMARY_MD:-${OUT_ROOT}/summary.md}
TRAIN_CSV=${TRAIN_CSV:-${OUT_ROOT}/train_log.csv}
CURRICULUM_JSON_DEFAULT=${OUT_ROOT}/curriculum_manifest.json
CURRICULUM_MD_DEFAULT=${OUT_ROOT}/curriculum_manifest.md
CURRICULUM_CSV_DEFAULT=${OUT_ROOT}/curriculum_manifest.csv

mkdir -p "${OUT_ROOT}"

sync_teacher_oracle_cache_if_needed() {
  local teacher_suffix feature_variant dest_root src_root
  teacher_suffix="oracleyaw${TEACHER_TASK_ID}"
  feature_variant="l2foa_${teacher_suffix}"
  dest_root="${DCASE_FEAT_LABEL_DIR}"
  src_root="${SHARED_FEAT_LABEL_DIR}"

  mkdir -p "${dest_root}"

  local -a required_paths=(
    "foa_dev_${feature_variant}"
    "foa_dev_${feature_variant}_norm"
    "foa_dev_adpit_label_${teacher_suffix}"
    "foa_${feature_variant}_wts"
  )

  local missing=0
  local path=""
  for path in "${required_paths[@]}"; do
    if [[ ! -e "${dest_root}/${path}" ]]; then
      missing=1
      break
    fi
  done

  if [[ "${missing}" == "0" ]]; then
    return 0
  fi

  echo "[task800] missing teacher oracle cache under ${dest_root}; attempting shared-cache sync from ${src_root}"
  for path in "${required_paths[@]}"; do
    if [[ -e "${src_root}/${path}" ]]; then
      rsync -a --ignore-existing "${src_root}/${path}" "${dest_root}/"
    else
      echo "[task800] missing shared teacher cache artifact: ${src_root}/${path}" >&2
      return 1
    fi
  done
}

sync_teacher_oracle_cache_if_needed

if [[ "${BUILD_CURRICULUM}" == "1" ]]; then
  if [[ -z "${CURRICULUM_MANIFEST}" ]]; then
    CURRICULUM_MANIFEST="${CURRICULUM_JSON_DEFAULT}"
  fi
  conda run "${CONDA_RUN_ARGS[@]}" python task800_pipeline.py build-curriculum \
    --teacher-task-id "${TEACHER_TASK_ID}" \
    --simulator-path "${SIMULATOR_PATH}" \
    --chunk-segments "${CHUNK_SEGMENTS}" \
    --difficulty-mode "${CURRICULUM_DIFFICULTY_MODE}" \
    --curriculum-stages "${CURRICULUM_STAGES}" \
    --output-json "${CURRICULUM_MANIFEST}" \
    --output-md "${CURRICULUM_MD_DEFAULT}" \
    --output-csv "${CURRICULUM_CSV_DEFAULT}"
fi

EXTRA_ARGS=()
if [[ -n "${CURRICULUM_MANIFEST}" ]]; then
  EXTRA_ARGS+=(--curriculum-manifest "${CURRICULUM_MANIFEST}")
  EXTRA_ARGS+=(--curriculum-stages "${CURRICULUM_STAGES}")
fi
if [[ -n "${STAGE_EPOCHS}" ]]; then
  EXTRA_ARGS+=(--stage-epochs "${STAGE_EPOCHS}")
fi

conda run "${CONDA_RUN_ARGS[@]}" python task800_pipeline.py train \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --evaluator-job-id "${EVALUATOR_JOB_ID}" \
  --device "${DEVICE_ARG}" \
  --chunk-segments "${CHUNK_SEGMENTS}" \
  --action-mode "${ACTION_MODE}" \
  --delta-actions-deg="${DELTA_ACTIONS_DEG}" \
  --absolute-actions-deg="${ABSOLUTE_ACTIONS_DEG}" \
  --initial-yaw-mode "${INITIAL_YAW_MODE}" \
  --initial-yaw-choices-deg="${INITIAL_YAW_CHOICES_DEG}" \
  --reward-mode "${REWARD_MODE}" \
  --oracle-reward-weight "${ORACLE_REWARD_WEIGHT}" \
  --chunk-reward-weight "${CHUNK_REWARD_WEIGHT}" \
  --static-adv-weight "${STATIC_ADV_WEIGHT}" \
  --tracking-reward-weight "${TRACKING_REWARD_WEIGHT}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --max-epochs "${MAX_EPOCHS}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --entropy-coef "${ENTROPY_COEF}" \
  --switch-penalty "${SWITCH_PENALTY}" \
  --yaw-penalty "${YAW_PENALTY}" \
  --grad-clip "${GRAD_CLIP}" \
  "${EXTRA_ARGS[@]}" \
  --checkpoint-path "${CHECKPOINT_PATH}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --train-csv "${TRAIN_CSV}" \
  --seed "${SEED}"
