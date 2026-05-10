#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
SWITCH_COST="${SWITCH_COST:-0.005}"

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
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$(default_json_value subset_manifest)}"

OUT_DIR="results_l2/task655_subset_targets/${JOB_ID}"
mkdir -p "$OUT_DIR"

"${PYTHON_BIN[@]}" task655_pipeline.py build_targets \
  --run-mode "$RUN_MODE" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --dataset-path "$DATASET_PATH" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --switch-cost "$SWITCH_COST" \
  --device "$DEVICE_ARG" \
  --output-path "${OUT_DIR}/targets.pt" \
  --summary-json "${OUT_DIR}/summary.json" \
  --summary-md "${OUT_DIR}/summary.md" \
  --target-rows-csv "${OUT_DIR}/target_rows.csv" \
  --success-stats-csv "${OUT_DIR}/success_subset_stats.csv" \
  --failure-stats-csv "${OUT_DIR}/failure_subset_stats.csv"
