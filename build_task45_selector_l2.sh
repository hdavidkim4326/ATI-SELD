#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONDA_ENV="${CONDA_ENV:-seld}"
RUN_MODE="${RUN_MODE:-smallval}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
SELECTOR_CHECKPOINT_PATH="${SELECTOR_CHECKPOINT_PATH:-results_l2/task851_selector_models/task851_selector_smallval_dualv1distill_t612/best.pt}"
TOPK="${TOPK:-2}"
POSTERIOR_TEMPERATURE="${POSTERIOR_TEMPERATURE:-1.0}"
CURRENT_YAW_UPDATE_MODE="${CURRENT_YAW_UPDATE_MODE:-expected}"
INITIAL_YAW_MODE="${INITIAL_YAW_MODE:-fixed}"
INITIAL_YAW_CHOICES_DEG="${INITIAL_YAW_CHOICES_DEG:-0}"
BUILD_DATASET="${BUILD_DATASET:-0}"
BUILD_SIMULATOR="${BUILD_SIMULATOR:-0}"
OVERWRITE="${OVERWRITE:-0}"
TASK640_ACTION_YAW_DEGS="${TASK640_ACTION_YAW_DEGS:--90,-60,-30,0,30,60,90}"
TASK640_UTILITY_DEVICE_ARG="${TASK640_UTILITY_DEVICE_ARG:-auto}"
TASK640_EVALUATOR_JOB_ID="${TASK640_EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
TASK640_PATCH_SEGMENTS="${TASK640_PATCH_SEGMENTS:-3}"
TASK640_HOLD_NEAR_BEST_MARGIN="${TASK640_HOLD_NEAR_BEST_MARGIN:-0.02}"

if [[ "${RUN_MODE}" == "fulldev" ]]; then
  DATASET_PATH="${DATASET_PATH:-/tmp/task640_fulldev_t${TEACHER_TASK_ID}_strongabs.pt}"
  SUBSET_MANIFEST="${SUBSET_MANIFEST:-}"
  SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_fulldev_t${TEACHER_TASK_ID}_strongabs/simulator.pt}"
  OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task45_selector_l2/task45_fulldev_t${TEACHER_TASK_ID}}"
else
  DATASET_PATH="${DATASET_PATH:-}"
  if [[ "${RUN_MODE}" == "smallval" ]]; then
    SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task636_smalltrain2_smallval8_subset.json}"
    SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}_strongabs/simulator.pt}"
  else
    SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
    SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}_strongabs/simulator.pt}"
  fi
  OUTPUT_ROOT="${OUTPUT_ROOT:-results_l2/task45_selector_l2/task45_${RUN_MODE}_t${TEACHER_TASK_ID}}"
fi

YAW_ACTION_DIR="${YAW_ACTION_DIR:-${OUTPUT_ROOT}/yaw_actions}"
SUMMARY_JSON="${SUMMARY_JSON:-${OUTPUT_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${OUTPUT_ROOT}/summary.md}"
ALLOWED_FILE_IDS_TXT="${ALLOWED_FILE_IDS_TXT:-${OUTPUT_ROOT}/allowed_file_ids.txt}"

mkdir -p "${OUTPUT_ROOT}"

if [[ "${BUILD_DATASET}" == "1" ]]; then
  echo "[task45] building task640 dataset -> ${DATASET_PATH}"
  CMD=(
    conda run -n "${CONDA_ENV}" --no-capture-output
    python build_task63_dataset.py
    --teacher-task-id "${TEACHER_TASK_ID}"
    --teacher-source strong_abs_oracle
    --output-path "${DATASET_PATH}"
    --output-tag "task640_${RUN_MODE}_strongabs"
    --subset-manifest "${SUBSET_MANIFEST}"
    --task640-all-prevyaw
    --task640-action-yaw-degs="${TASK640_ACTION_YAW_DEGS}"
    --task640-utility-device "${TASK640_UTILITY_DEVICE_ARG}"
    --task640-patch-segments "${TASK640_PATCH_SEGMENTS}"
    --task640-hold-near-best-margin "${TASK640_HOLD_NEAR_BEST_MARGIN}"
    --task640-evaluator-job-id "${TASK640_EVALUATOR_JOB_ID}"
  )
  if [[ "${OVERWRITE}" == "1" ]]; then
    CMD+=(--overwrite)
  fi
  "${CMD[@]}"
fi

if [[ "${BUILD_SIMULATOR}" == "1" ]]; then
  BASE_CHECKPOINT="${TASK640_BASE_CHECKPOINT:-}"
  if [[ -z "${BASE_CHECKPOINT}" ]]; then
    BASE_CHECKPOINT="$(ls -1dt policy_models/task640v2_both_full_t${TEACHER_TASK_ID}_*/best.pt 2>/dev/null | head -n1 || true)"
  fi
  if [[ -z "${BASE_CHECKPOINT}" ]]; then
    echo "[task45] ERROR: TASK640_BASE_CHECKPOINT is required for simulator build" >&2
    exit 1
  fi
  echo "[task45] building task650 simulator -> ${SIMULATOR_PATH}"
  mkdir -p "$(dirname "${SIMULATOR_PATH}")"
  conda run -n "${CONDA_ENV}" --no-capture-output \
    python task650_pipeline.py build \
    --teacher-task-id "${TEACHER_TASK_ID}" \
    --dataset-path "${DATASET_PATH}" \
    --base-checkpoint "${BASE_CHECKPOINT}" \
    --subset-manifest "${SUBSET_MANIFEST}" \
    --base-switch-cost 0.005 \
    --device auto \
    --output-path "${SIMULATOR_PATH}" \
    --summary-json "${OUTPUT_ROOT}/task650_build_summary.json" \
    --summary-md "${OUTPUT_ROOT}/task650_build_summary.md"
fi

if [[ ! -f "${SELECTOR_CHECKPOINT_PATH}" ]]; then
  echo "[task45] ERROR: selector checkpoint not found: ${SELECTOR_CHECKPOINT_PATH}" >&2
  exit 1
fi
if [[ ! -f "${SIMULATOR_PATH}" ]]; then
  echo "[task45] ERROR: simulator not found: ${SIMULATOR_PATH}" >&2
  exit 1
fi

echo "[task45] exporting selector posterior priors -> ${YAW_ACTION_DIR}"
conda run -n "${CONDA_ENV}" --no-capture-output \
  python task860_selector_l2_pipeline.py export \
  --selector-checkpoint-path "${SELECTOR_CHECKPOINT_PATH}" \
  --simulator-path "${SIMULATOR_PATH}" \
  --run-mode "${RUN_MODE}" \
  --teacher-task-id "${TEACHER_TASK_ID}" \
  --output-dir "${YAW_ACTION_DIR}" \
  --summary-json "${SUMMARY_JSON}" \
  --summary-md "${SUMMARY_MD}" \
  --topk "${TOPK}" \
  --posterior-temperature "${POSTERIOR_TEMPERATURE}" \
  --current-yaw-update-mode "${CURRENT_YAW_UPDATE_MODE}" \
  --initial-yaw-mode "${INITIAL_YAW_MODE}" \
  --initial-yaw-choices-deg "${INITIAL_YAW_CHOICES_DEG}" \
  --splits train,val \
  --device auto \
  --seed 7

conda run -n "${CONDA_ENV}" --no-capture-output python - <<PY
import torch
sim = torch.load("${SIMULATOR_PATH}", map_location="cpu", weights_only=False)
file_ids = sorted(set(sim.get("train_file_ids", []) + sim.get("val_file_ids", [])))
with open("${ALLOWED_FILE_IDS_TXT}", "w", encoding="utf-8") as fid:
    for file_id in file_ids:
        fid.write(f"{file_id}\n")
print({"allowed_file_ids_txt": "${ALLOWED_FILE_IDS_TXT}", "count": len(file_ids)})
PY

echo "[task45] done"
echo "YAW_ACTION_DIR=${YAW_ACTION_DIR}"
echo "SIMULATOR_PATH=${SIMULATOR_PATH}"
echo "ALLOWED_FILE_IDS_TXT=${ALLOWED_FILE_IDS_TXT}"
