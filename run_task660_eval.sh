#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
SWITCH_COST="${SWITCH_COST:-0.005}"
GAMMA="${GAMMA:-0.9}"
HORIZONS="${HORIZONS:-1,3,5}"
MAX_EPOCHS="${MAX_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"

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

SMOKE_JOB_ID="task660_smoke_t${TEACHER_TASK_ID}"
SMOKE_PLANNER_ROOT="results_l2/task660_planner/${SMOKE_JOB_ID}"
SMOKE_SUMMARY_JSON="${SMOKE_PLANNER_ROOT}/summary.json"
mkdir -p policy_eval/task660_sweep results_l2/task660_package

RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" GAMMA="$GAMMA" HORIZONS="$HORIZONS" ./run_task660_build_return_cache.sh
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" ./run_task660_plan.sh
cp "${SMOKE_PLANNER_ROOT}/summary.csv" policy_eval/task660_sweep/smoke_results.csv

SMOKE_HEADROOM="$(run_python_stdin <<'PY'
import json
with open('/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task660_planner/task660_smoke_t612/summary.json') as f:
    d=json.load(f)
print('1' if d.get('headroom_exists') else '0')
PY
)"

BEST_HORIZON="$(run_python_stdin <<'PY'
import json,re
with open('/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task660_planner/task660_smoke_t612/summary.json') as f:
    d=json.load(f)
b=d.get('best_planner') or {}
name=b.get('variant','')
m=re.search(r'h(\d+)', name)
print(m.group(1) if m else '3')
PY
)"

if [[ "$SMOKE_HEADROOM" == "1" ]]; then
  SMALLVAL_JOB_ID="task660_smallval_t${TEACHER_TASK_ID}"
  SMALLVAL_PLANNER_ROOT="results_l2/task660_planner/${SMALLVAL_JOB_ID}"
  SMALLVAL_SUMMARY_JSON="${SMALLVAL_PLANNER_ROOT}/summary.json"
  RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_JOB_ID" DEVICE_ARG="$DEVICE_ARG" SWITCH_COST="$SWITCH_COST" GAMMA="$GAMMA" HORIZONS="$HORIZONS" ./run_task660_build_return_cache.sh
  RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_JOB_ID" DEVICE_ARG="$DEVICE_ARG" ./run_task660_plan.sh
  cp "${SMALLVAL_PLANNER_ROOT}/summary.csv" policy_eval/task660_sweep/smallval_results.csv

  SMALLVAL_HEADROOM="$(run_python_stdin <<'PY'
import json
with open('/home/hdavidkim/Audio/ATI_Audio_Prior/results_l2/task660_planner/task660_smallval_t612/summary.json') as f:
    d=json.load(f)
print('1' if d.get('headroom_exists') else '0')
PY
)"

  if [[ "$SMALLVAL_HEADROOM" == "1" ]]; then
    RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_JOB_ID" DEVICE_ARG="$DEVICE_ARG" HIDDEN_DIM="$HIDDEN_DIM" BATCH_SIZE="$BATCH_SIZE" MAX_EPOCHS="$MAX_EPOCHS" LR="$LR" WEIGHT_DECAY="$WEIGHT_DECAY" HORIZON="$BEST_HORIZON" ./train_task660.sh
  fi
else
  cat > policy_eval/task660_sweep/smallval_results.csv <<'EOF'
variant,status,reason
<none>,skipped,smoke planner gate failed
EOF
fi

"${PYTHON_BIN[@]}" task660_pipeline.py package \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --output-root results_l2/task660_package \
  --smoke-summary-json "$SMOKE_SUMMARY_JSON" \
  --smallval-summary-json "${SMALLVAL_SUMMARY_JSON:-}"

run_python_stdin <<'PY'
from pathlib import Path
import csv
base = Path('/home/hdavidkim/Audio/ATI_Audio_Prior')
package = base / 'results_l2' / 'task660_package'
planner_dirs = [base / 'results_l2' / 'task660_planner' / 'task660_smoke_t612', base / 'results_l2' / 'task660_planner' / 'task660_smallval_t612']
files = {
    'per_action_advantage_stats.csv': 'per_action_advantage_stats.csv',
    'per_action_best_over_base.csv': 'per_action_best_over_base.csv',
    'file_level_leaderboard.csv': 'file_level_leaderboard.csv',
    'planner_vs_base_confusion.csv': 'planner_vs_base_confusion.csv',
}
package.mkdir(parents=True, exist_ok=True)
for out_name, in_name in files.items():
    rows = []
    fieldnames = None
    for planner_dir in planner_dirs:
        path = planner_dir / in_name
        if not path.is_file():
            continue
        subset = 'smallval' if 'smallval' in planner_dir.name else 'smoke'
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
