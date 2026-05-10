#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
VARIANT="${VARIANT:-soft_action_refined_m90_split}"
TARGET_JOB_ID="${TARGET_JOB_ID:-smoke_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_EPOCHS="${MAX_EPOCHS:-1}"
LR="${LR:-1e-3}"
THRESHOLD="${THRESHOLD:-0.2}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

DEFAULTS_JSON="$(${PYTHON_BIN[@]} -c "import json; from task655_pipeline import default_paths; print(json.dumps(default_paths('smoke', '${TEACHER_TASK_ID}')))" )"

default_json_value() {
  local key="$1"
  "${PYTHON_BIN[@]}" -c "import json; import sys; data=json.loads(sys.argv[1]); print(data[sys.argv[2]])" "$DEFAULTS_JSON" "$key"
}

BASE_CHECKPOINT="${BASE_CHECKPOINT:-$(default_json_value base_checkpoint)}"
TARGET_PAYLOAD_PATH="${TARGET_PAYLOAD_PATH:-results_l2/task658_targets/${TARGET_JOB_ID}/targets.pt}"
OUT_DIR="policy_eval/task658_${VARIANT}"
mkdir -p "$OUT_DIR"

"${PYTHON_BIN[@]}" task658_pipeline.py sanity_train \
  --variant "$VARIANT" \
  --target-payload-path "$TARGET_PAYLOAD_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --device "$DEVICE_ARG" \
  --batch-size "$BATCH_SIZE" \
  --max-epochs "$MAX_EPOCHS" \
  --lr "$LR" \
  --threshold "$THRESHOLD" \
  --summary-json "${OUT_DIR}/summary.json" \
  --summary-md "${OUT_DIR}/summary.md"
