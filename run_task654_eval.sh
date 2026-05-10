#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
SWITCH_COST="${SWITCH_COST:-0.005}"
HORIZON="${HORIZON:-3}"
GAMMA="${GAMMA:-0.9}"
VARIANTS="${VARIANTS:-short_horizon_base action_conditional action_plus_confidence success_aware_full}"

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

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

SMOKE_SWEEP_DIR="policy_eval/task654_sweep"
mkdir -p "$SMOKE_SWEEP_DIR"

for VARIANT in $VARIANTS; do
  SMOKE_JOB_ID="${VARIANT}_smoke_t${TEACHER_TASK_ID}"
  RUN_MODE=smoke \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$VARIANT" \
  JOB_ID="$SMOKE_JOB_ID" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COST="$SWITCH_COST" \
  HORIZON="$HORIZON" \
  GAMMA="$GAMMA" \
  ./run_task654_build_reward_cache.sh

  RUN_MODE=smoke \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$VARIANT" \
  JOB_ID="$SMOKE_JOB_ID" \
  ./run_task654_plan.sh

  POLICY_DIR="policy_eval/task654_${VARIANT}_${SMOKE_JOB_ID}"
  mkdir -p "$POLICY_DIR"
  cp "results_l2/task654_planner/${SMOKE_JOB_ID}/summary.json" "$POLICY_DIR/summary.json"
  cp "results_l2/task654_planner/${SMOKE_JOB_ID}/summary.md" "$POLICY_DIR/summary.md"
done

"${PYTHON_BIN[@]}" task654_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variants "$VARIANTS"

PROMOTED_VARIANT="$(run_python_stdin <<'PY'
import json
from pathlib import Path
p = Path("/home/hdavidkim/Audio/ATI_Audio_Prior/policy_eval/task654_sweep/promotion_decision.json")
payload = json.loads(p.read_text())
print(payload["promoted_variant"] or "")
PY
)"

if [[ -n "$PROMOTED_VARIANT" ]]; then
  SMALLVAL_JOB_ID="${PROMOTED_VARIANT}_smallval_t${TEACHER_TASK_ID}"
  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$PROMOTED_VARIANT" \
  JOB_ID="$SMALLVAL_JOB_ID" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COST="$SWITCH_COST" \
  HORIZON="$HORIZON" \
  GAMMA="$GAMMA" \
  ./run_task654_build_reward_cache.sh

  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$PROMOTED_VARIANT" \
  JOB_ID="$SMALLVAL_JOB_ID" \
  ./run_task654_plan.sh

  POLICY_DIR="policy_eval/task654_${PROMOTED_VARIANT}_${SMALLVAL_JOB_ID}"
  mkdir -p "$POLICY_DIR"
  cp "results_l2/task654_planner/${SMALLVAL_JOB_ID}/summary.json" "$POLICY_DIR/summary.json"
  cp "results_l2/task654_planner/${SMALLVAL_JOB_ID}/summary.md" "$POLICY_DIR/summary.md"

else
  cat > "${SMOKE_SWEEP_DIR}/smallval_results.csv" <<'EOF'
variant,status,reason
<none>,skipped,no candidate satisfied smoke promotion rule
EOF
fi

"${PYTHON_BIN[@]}" task654_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --variants "$VARIANTS"
