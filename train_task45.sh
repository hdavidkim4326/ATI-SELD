#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONDA_ENV="${CONDA_ENV:-seld}"
TASK_ID=45
RUN_MODE="${RUN_MODE:-smallval}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-largev2_45_${RUN_MODE}}"
BUILD_PRIOR="${BUILD_PRIOR:-1}"
BUILD_FEATURES="${BUILD_FEATURES:-1}"
TRAIN_MODEL="${TRAIN_MODEL:-1}"
LIVE_OUTPUT="${LIVE_OUTPUT:-1}"

SELECTOR_L2_TAG="${SELECTOR_L2_TAG:-task45_${RUN_MODE}_selectorv2}"
SELECTOR_L2_TOPK="${SELECTOR_L2_TOPK:-2}"
SELECTOR_L2_BLEND_ALPHA="${SELECTOR_L2_BLEND_ALPHA:-0.5}"
SELECTOR_L2_WEIGHT_POWER="${SELECTOR_L2_WEIGHT_POWER:-1.0}"
SELECTOR_L2_CONFIDENCE_FLOOR="${SELECTOR_L2_CONFIDENCE_FLOOR:-0.25}"

if [[ "${RUN_MODE}" == "fulldev" ]]; then
  PRIOR_ROOT="${PRIOR_ROOT:-results_l2/task45_selector_l2/task45_fulldev_t${TEACHER_TASK_ID}}"
  FEAT_LABEL_DIR_OVERRIDE="${FEAT_LABEL_DIR_OVERRIDE:-}"
  ALLOWED_FILE_IDS=""
  TASK45_BATCH_SIZE="${TASK45_BATCH_SIZE:-128}"
else
  PRIOR_ROOT="${PRIOR_ROOT:-results_l2/task45_selector_l2/task45_${RUN_MODE}_t${TEACHER_TASK_ID}}"
  FEAT_LABEL_DIR_OVERRIDE="${FEAT_LABEL_DIR_OVERRIDE:-/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task45_cache/${RUN_MODE}}"
  ALLOWED_FILE_IDS="$(
    if [[ -f "${PRIOR_ROOT}/allowed_file_ids.txt" ]]; then
      paste -sd, "${PRIOR_ROOT}/allowed_file_ids.txt"
    fi
  )"
  TASK45_BATCH_SIZE="${TASK45_BATCH_SIZE:-8}"
fi

if [[ "${BUILD_PRIOR}" == "1" ]]; then
  RUN_MODE="${RUN_MODE}" \
  TEACHER_TASK_ID="${TEACHER_TASK_ID}" \
  OUTPUT_ROOT="${PRIOR_ROOT}" \
  TOPK="${SELECTOR_L2_TOPK}" \
  "${SCRIPT_DIR}/build_task45_selector_l2.sh"
fi

if [[ "${RUN_MODE}" != "fulldev" && -f "${PRIOR_ROOT}/allowed_file_ids.txt" ]]; then
  ALLOWED_FILE_IDS="$(paste -sd, "${PRIOR_ROOT}/allowed_file_ids.txt")"
fi

SELECTOR_L2_YAW_ACTION_DIR="${SELECTOR_L2_YAW_ACTION_DIR:-${PRIOR_ROOT}/yaw_actions}"
if [[ ! -d "${SELECTOR_L2_YAW_ACTION_DIR}" ]]; then
  echo "[task45] ERROR: yaw action dir not found: ${SELECTOR_L2_YAW_ACTION_DIR}" >&2
  exit 1
fi

CONDA_RUN_ARGS=(-n "${CONDA_ENV}")
if [[ "${LIVE_OUTPUT}" == "1" ]]; then
  CONDA_RUN_ARGS+=(--no-capture-output)
fi

export SELECTOR_L2_YAW_ACTION_DIR
export SELECTOR_L2_TAG
export SELECTOR_L2_TOPK
export SELECTOR_L2_BLEND_ALPHA
export SELECTOR_L2_WEIGHT_POWER
export SELECTOR_L2_CONFIDENCE_FLOOR
export TASK45_BATCH_SIZE

if [[ -n "${FEAT_LABEL_DIR_OVERRIDE}" ]]; then
  export DCASE_FEAT_LABEL_DIR="${FEAT_LABEL_DIR_OVERRIDE}"
  mkdir -p "${DCASE_FEAT_LABEL_DIR}"
fi

if [[ -n "${ALLOWED_FILE_IDS}" ]]; then
  export ALLOWED_FILE_IDS
fi

if [[ "${BUILD_FEATURES}" == "1" ]]; then
  conda run "${CONDA_RUN_ARGS[@]}" python batch_feature_extraction.py "${TASK_ID}"
fi

if [[ "${TRAIN_MODEL}" == "1" ]]; then
  conda run "${CONDA_RUN_ARGS[@]}" python train_seldnet.py "${TASK_ID}" "${JOB_ID}"
fi
