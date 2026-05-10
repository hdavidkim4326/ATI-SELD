#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
VARIANTS="${VARIANTS:-delta_soft_small,delta_adv_small,delta_adv_medium}"
SMOKE_JOB_ID="${SMOKE_JOB_ID:-task700_smoke_t${TEACHER_TASK_ID}}"
SMALLVAL_JOB_ID="${SMALLVAL_JOB_ID:-task700_smallval_t${TEACHER_TASK_ID}}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

mkdir -p policy_eval/task701_sweep results_l2/task701_package results_l2/task701_distill

for variant in ${VARIANTS//,/ }; do
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$variant" \
  DEVICE_ARG="$DEVICE_ARG" \
  HIDDEN_DIM="$HIDDEN_DIM" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=0 \
  SMOKE_JOB_ID="$SMOKE_JOB_ID" \
  SMALLVAL_JOB_ID="$SMALLVAL_JOB_ID" \
  DISTILL_ROOT="results_l2/task701_distill/${variant}" \
  CHECKPOINT_PATH="results_l2/task701_distill/${variant}/best.pt" \
  SUMMARY_JSON="results_l2/task701_distill/${variant}/summary.json" \
  SUMMARY_MD="results_l2/task701_distill/${variant}/summary.md" \
  EVAL_ROOT="policy_eval/task701_${variant}" \
  ./train_task701.sh
 done

"${PYTHON_BIN[@]}" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['delta_soft_small', 'delta_adv_small', 'delta_adv_medium']
out_path = os.path.join(base, 'policy_eval', 'task701_sweep', 'smoke_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task701_distill', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    smoke = data['smoke_summary']
    rows.append({
        'variant': variant,
        'induced_seld': smoke['induced_seld']['SELD'],
        'hold_ratio': smoke['imitation_metrics']['hold_ratio'],
        'switch_rate': smoke['imitation_metrics']['switch_rate'],
        'final_absolute_yaw_mae': smoke['imitation_metrics']['final_absolute_yaw_sequence_mae'],
        'override_rate': smoke['override_rate'],
        'gap_to_task640v2': smoke['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': smoke['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        'gap_to_task700_best_planner': smoke['gap_to_task700_best_planner'],
        'planner_recovery_ratio': smoke['planner_recovery_ratio'],
        'delta_norm_mean': smoke['delta_norm_stats']['mean'],
        'kl_mean': smoke['kl_stats']['mean'],
        'planner_agreement_rate': smoke['planner_agreement_rate'],
        'critic_high_adv_hit_rate': smoke['critic_high_adv_hit_rate'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader()
    writer.writerows(rows)
PY

BEST_SMOKE_VARIANT="$(${PYTHON_BIN[@]} - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['delta_soft_small', 'delta_adv_small', 'delta_adv_medium']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task701_distill', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    seld = float(data['smoke_summary']['induced_seld']['SELD'])
    if best is None or seld < best[1]:
        best = (variant, seld)
print(best[0] if best else '')
PY
)"

SMOKE_BETTER_THAN_BASE="$(${PYTHON_BIN[@]} - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['delta_soft_small', 'delta_adv_small', 'delta_adv_medium']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task701_distill', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    smoke = data['smoke_summary']
    seld = float(smoke['induced_seld']['SELD'])
    if best is None or seld < best[1]:
        best = (variant, seld, float(smoke['comparison_gaps'].get('gap_to_task640v2_SELD')))
print('1' if best and best[2] < 0.0 else '0')
PY
)"

if [[ -n "$BEST_SMOKE_VARIANT" && "$SMOKE_BETTER_THAN_BASE" == "1" ]]; then
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$BEST_SMOKE_VARIANT" \
  DEVICE_ARG="$DEVICE_ARG" \
  HIDDEN_DIM="$HIDDEN_DIM" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=1 \
  SMOKE_JOB_ID="$SMOKE_JOB_ID" \
  SMALLVAL_JOB_ID="$SMALLVAL_JOB_ID" \
  DISTILL_ROOT="results_l2/task701_distill/${BEST_SMOKE_VARIANT}" \
  CHECKPOINT_PATH="results_l2/task701_distill/${BEST_SMOKE_VARIANT}/best.pt" \
  SUMMARY_JSON="results_l2/task701_distill/${BEST_SMOKE_VARIANT}/summary.json" \
  SUMMARY_MD="results_l2/task701_distill/${BEST_SMOKE_VARIANT}/summary.md" \
  EVAL_ROOT="policy_eval/task701_${BEST_SMOKE_VARIANT}" \
  ./train_task701.sh

  "${PYTHON_BIN[@]}" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['delta_soft_small', 'delta_adv_small', 'delta_adv_medium']
out_path = os.path.join(base, 'policy_eval', 'task701_sweep', 'smallval_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task701_distill', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    if 'smallval_summary' not in data:
        continue
    sv = data['smallval_summary']
    rows.append({
        'variant': variant,
        'induced_seld': sv['induced_seld']['SELD'],
        'hold_ratio': sv['imitation_metrics']['hold_ratio'],
        'switch_rate': sv['imitation_metrics']['switch_rate'],
        'final_absolute_yaw_mae': sv['imitation_metrics']['final_absolute_yaw_sequence_mae'],
        'override_rate': sv['override_rate'],
        'gap_to_task640v2': sv['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': sv['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        'gap_to_task700_best_planner': sv['gap_to_task700_best_planner'],
        'planner_recovery_ratio': sv['planner_recovery_ratio'],
        'delta_norm_mean': sv['delta_norm_stats']['mean'],
        'kl_mean': sv['kl_stats']['mean'],
        'planner_agreement_rate': sv['planner_agreement_rate'],
        'critic_high_adv_hit_rate': sv['critic_high_adv_hit_rate'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader()
    writer.writerows(rows)
PY
else
  cat > policy_eval/task701_sweep/smallval_results.csv <<'CSV'
variant,status,reason
<none>,skipped,smoke distillation gate failed
CSV
fi

"${PYTHON_BIN[@]}" task701_pipeline.py package \
  --output-root results_l2/task701_package \
  --distill-root results_l2/task701_distill \
  --variants "$VARIANTS"
