#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.005}"
GAMMA="${GAMMA:-0.9}"
HORIZONS="${HORIZONS:-1,3,5}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
RANK_WEIGHT="${RANK_WEIGHT:-0.25}"
PAIR_MARGIN="${PAIR_MARGIN:-0.01}"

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

SMOKE_JOB_ID="task700_smoke_t${TEACHER_TASK_ID}"
SMOKE_PLANNER_ROOT="results_l2/task700_planner/${SMOKE_JOB_ID}"
SMOKE_SUMMARY_JSON="${SMOKE_PLANNER_ROOT}/summary.json"
mkdir -p policy_eval/task700_sweep results_l2/task700_package

RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" ./build_task700_features.sh
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" GAMMA="$GAMMA" HORIZONS="$HORIZONS" ./build_task700_targets.sh
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" HIDDEN_DIM="$HIDDEN_DIM" BATCH_SIZE="$BATCH_SIZE" MAX_EPOCHS="$MAX_EPOCHS" LR="$LR" WEIGHT_DECAY="$WEIGHT_DECAY" RANK_WEIGHT="$RANK_WEIGHT" PAIR_MARGIN="$PAIR_MARGIN" ./train_task700_critic.sh
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" ./run_task700_plan.sh
cp "${SMOKE_PLANNER_ROOT}/summary.csv" policy_eval/task700_sweep/smoke_results.csv

SMOKE_HEADROOM="$(run_python_stdin <<'PY'
import json
with open('/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task700_planner/task700_smoke_t612/summary.json') as f:
    d=json.load(f)
print('1' if d.get('headroom_exists') else '0')
PY
)"

if [[ "$SMOKE_HEADROOM" == "1" ]]; then
  SMALLVAL_JOB_ID="task700_smallval_t${TEACHER_TASK_ID}"
  SMALLVAL_PLANNER_ROOT="results_l2/task700_planner/${SMALLVAL_JOB_ID}"
  SMALLVAL_SUMMARY_JSON="${SMALLVAL_PLANNER_ROOT}/summary.json"
  RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" ./build_task700_features.sh
  RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" GAMMA="$GAMMA" HORIZONS="$HORIZONS" ./build_task700_targets.sh
  RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_JOB_ID" DEVICE_ARG="$DEVICE_ARG" CRITIC_CHECKPOINT="results_l2/task700_critic/${SMOKE_JOB_ID}/best.pt" ./run_task700_plan.sh
  cp "${SMALLVAL_PLANNER_ROOT}/summary.csv" policy_eval/task700_sweep/smallval_results.csv

  SMALLVAL_HEADROOM="$(run_python_stdin <<'PY'
import json
with open('/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task700_planner/task700_smallval_t612/summary.json') as f:
    d=json.load(f)
print('1' if d.get('headroom_exists') else '0')
PY
)"

if [[ "$SMALLVAL_HEADROOM" == "1" ]]; then
    TEACHER_TASK_ID="$TEACHER_TASK_ID" DEVICE_ARG="$DEVICE_ARG" MAX_EPOCHS="$MAX_EPOCHS" BATCH_SIZE="$BATCH_SIZE" HIDDEN_DIM="$HIDDEN_DIM" LR="$LR" WEIGHT_DECAY="$WEIGHT_DECAY" ./train_task700_policy.sh
  fi
else
  cat > policy_eval/task700_sweep/smallval_results.csv <<'EOF'
variant,status,reason
<none>,skipped,smoke planner gate failed
EOF
fi

"${PYTHON_BIN[@]}" task700_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --output-root results_l2/task700_package \
  --smoke-summary-json "$SMOKE_SUMMARY_JSON" \
  --smallval-summary-json "${SMALLVAL_SUMMARY_JSON:-}" \
  --policy-summary-json "results_l2/task700_critic/${SMOKE_JOB_ID}/policy_improvement_summary.json"

run_python_stdin <<'PY'
from pathlib import Path
import csv
base = Path('/home/hdavidkim/Audio/ATI_Audio_Prior')
package = base / 'results_l2' / 'task700_package'
planner_dirs = [base / 'results_l2' / 'task700_planner' / 'task700_smoke_t612', base / 'results_l2' / 'task700_planner' / 'task700_smallval_t612']
critic_dirs = [base / 'results_l2' / 'task700_critic' / 'task700_smoke_t612']
copy_map = {
    'per_action_advantage_stats.csv': planner_dirs,
    'per_action_rank_corr.csv': planner_dirs,
    'critic_calibration.csv': planner_dirs,
    'file_level_leaderboard.csv': planner_dirs,
    'planner_vs_base_confusion.csv': planner_dirs,
}
package.mkdir(parents=True, exist_ok=True)
for out_name, roots in copy_map.items():
    rows = []
    fieldnames = None
    for root in roots:
        path = root / out_name
        if not path.is_file():
            continue
        subset = 'smallval' if 'smallval' in root.name else 'smoke'
        with path.open() as f:
            reader = csv.DictReader(f)
            current_fields = list(reader.fieldnames or [])
            if fieldnames is None:
                fieldnames = ['subset'] + current_fields
            for row in reader:
                rows.append({'subset': subset, **row})
    out_path = package / out_name
    if fieldnames is None:
        with out_path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['subset'])
    else:
        with out_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
PY
