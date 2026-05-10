#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
VARIANT="${VARIANT:?VARIANT is required}"
JOB_ID="${JOB_ID:-${VARIANT}_${RUN_MODE}_t${TEACHER_TASK_ID}}"
TARGET_JOB_ID="${TARGET_JOB_ID:-${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_EPOCHS="${MAX_EPOCHS:-2}"
LR="${LR:-5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

DEFAULTS_JSON="$("${PYTHON_BIN[@]}" -c "import json; from task655_pipeline import default_paths; print(json.dumps(default_paths('${RUN_MODE}', '${TEACHER_TASK_ID}')))" )"

default_json_value() {
  local key="$1"
  "${PYTHON_BIN[@]}" -c "import json; import sys; data=json.loads(sys.argv[1]); print(data[sys.argv[2]])" "$DEFAULTS_JSON" "$key"
}

DATASET_PATH="${DATASET_PATH:-$(default_json_value dataset_path)}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-$(default_json_value base_checkpoint)}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-$(default_json_value task634_ref)}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-$(default_json_value task635_ref)}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-$(default_json_value task636_ref)}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-$(default_json_value task639v3_ref)}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-$(default_json_value task640v3_ref)}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-$(default_json_value task640v2_ref)}"

TARGET_PAYLOAD_PATH="${TARGET_PAYLOAD_PATH:-results_l2/task655_subset_targets/${TARGET_JOB_ID}/targets.pt}"
MODEL_DIR="policy_models/task655_${VARIANT}_${JOB_ID}"
EVAL_DIR="policy_eval/task655_${VARIANT}_${JOB_ID}"
mkdir -p "$MODEL_DIR" "$EVAL_DIR"

"${PYTHON_BIN[@]}" task655_pipeline.py train \
  --run-mode "$RUN_MODE" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variant "$VARIANT" \
  --dataset-path "$DATASET_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --target-payload-path "$TARGET_PAYLOAD_PATH" \
  --device "$DEVICE_ARG" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --weight-decay "$WEIGHT_DECAY" \
  --utility-temperature "$UTILITY_TEMPERATURE" \
  --switch-cost-sweep "$SWITCH_COSTS" \
  --job-id "$JOB_ID" \
  --model-dir "$MODEL_DIR" \
  --eval-dir "$EVAL_DIR" \
  --summary-json "${EVAL_DIR}/summary.json" \
  --summary-md "${EVAL_DIR}/summary.md" \
  --task634-ref-summary "$TASK634_REF_SUMMARY" \
  --task635-ref-summary "$TASK635_REF_SUMMARY" \
  --task636-ref-summary "$TASK636_REF_SUMMARY" \
  --task639v3-ref-summary "$TASK639V3_REF_SUMMARY" \
  --task640v3-ref-summary "$TASK640V3_REF_SUMMARY" \
  --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
