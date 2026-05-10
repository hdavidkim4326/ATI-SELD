#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
SWITCH_COST="${SWITCH_COST:-0.005}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_EPOCHS="${MAX_EPOCHS:-2}"
LR="${LR:-5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
UTILITY_TEMPERATURE="${UTILITY_TEMPERATURE:-0.25}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
VARIANTS="${VARIANTS:-base_reference success_subset_ranking_w0p25 success_subset_ranking_w0p5 success_subset_aux}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

run_python_stdin() {
  local tmp_py
  tmp_py="$(mktemp)"
  cat > "$tmp_py"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
    python "$tmp_py"
  else
    conda run -n seld python "$tmp_py"
  fi
  local rc=$?
  rm -f "$tmp_py"
  return $rc
}

SMOKE_TARGET_JOB="smoke_t${TEACHER_TASK_ID}"
RUN_MODE=smoke \
TEACHER_TASK_ID="$TEACHER_TASK_ID" \
JOB_ID="$SMOKE_TARGET_JOB" \
DEVICE_ARG="$DEVICE_ARG" \
SWITCH_COST="$SWITCH_COST" \
./build_task655_targets.sh

mkdir -p policy_eval/task655_sweep

for VARIANT in $VARIANTS; do
  SMOKE_JOB_ID="${VARIANT}_smoke_t${TEACHER_TASK_ID}"
  RUN_MODE=smoke \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$VARIANT" \
  JOB_ID="$SMOKE_JOB_ID" \
  TARGET_JOB_ID="$SMOKE_TARGET_JOB" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  UTILITY_TEMPERATURE="$UTILITY_TEMPERATURE" \
  SWITCH_COSTS="$SWITCH_COSTS" \
  ./train_task655.sh
done

"${PYTHON_BIN[@]}" task655_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variants "$VARIANTS"

PROMOTED_VARIANT="$(run_python_stdin <<'PY'
import json
from pathlib import Path
p = Path("/home/hdavidkim/Audio/ATI_Audio_Prior/policy_eval/task655_sweep/promotion_decision.json")
payload = json.loads(p.read_text())
print(payload["promoted_variant"] or "")
PY
)"

if [[ -n "$PROMOTED_VARIANT" ]]; then
  SMALLVAL_TARGET_JOB="smallval_t${TEACHER_TASK_ID}"
  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  JOB_ID="$SMALLVAL_TARGET_JOB" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COST="$SWITCH_COST" \
  ./build_task655_targets.sh

  SMALLVAL_JOB_ID="${PROMOTED_VARIANT}_smallval_t${TEACHER_TASK_ID}"
  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$PROMOTED_VARIANT" \
  JOB_ID="$SMALLVAL_JOB_ID" \
  TARGET_JOB_ID="$SMALLVAL_TARGET_JOB" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  UTILITY_TEMPERATURE="$UTILITY_TEMPERATURE" \
  SWITCH_COSTS="$SWITCH_COSTS" \
  ./train_task655.sh
else
  cat > policy_eval/task655_sweep/smallval_results.csv <<'EOF'
variant,status,reason
<none>,skipped,no candidate satisfied smoke promotion rule
EOF
fi

"${PYTHON_BIN[@]}" task655_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variants "$VARIANTS"
