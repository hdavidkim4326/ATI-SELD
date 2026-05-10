#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
TAU_POS="${TAU_POS:-0.01}"
TAU_NEG="${TAU_NEG:-0.01}"
HORIZONS="${HORIZONS:-1,3}"
BATCH_SIZE="${BATCH_SIZE:-512}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
VARIANTS="${VARIANTS:-cls_h1_h128_selectorA,cls_h1_h256_selectorA,cls_h1_h128_selectorB,cls_h3_h128_selectorA}"
SMOKE_TARGET_JOB_ID="task702_smoke_t${TEACHER_TASK_ID}"
SMALLVAL_TARGET_JOB_ID="task702_smallval_t${TEACHER_TASK_ID}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi
HOST_PYTHON="${HOST_PYTHON:-python}"

mkdir -p policy_eval/task702_sweep results_l2/task702_package results_l2/task702_classifier

RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMOKE_TARGET_JOB_ID" TAU_POS="$TAU_POS" TAU_NEG="$TAU_NEG" HORIZONS="$HORIZONS" ./build_task702_targets.sh
RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$SMALLVAL_TARGET_JOB_ID" TAU_POS="$TAU_POS" TAU_NEG="$TAU_NEG" HORIZONS="$HORIZONS" ./build_task702_targets.sh

for variant in ${VARIANTS//,/ }; do
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$variant" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=0 \
  SMOKE_TARGET_JOB_ID="$SMOKE_TARGET_JOB_ID" \
  SMALLVAL_TARGET_JOB_ID="$SMALLVAL_TARGET_JOB_ID" \
  CLASSIFIER_ROOT="results_l2/task702_classifier/${variant}" \
  CHECKPOINT_PATH="results_l2/task702_classifier/${variant}/best.pt" \
  SUMMARY_JSON="results_l2/task702_classifier/${variant}/summary.json" \
  SUMMARY_MD="results_l2/task702_classifier/${variant}/summary.md" \
  EVAL_ROOT="policy_eval/task702_${variant}" \
  ./train_task702_classifier.sh
 done

"$HOST_PYTHON" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['cls_h1_h128_selectorA','cls_h1_h256_selectorA','cls_h1_h128_selectorB','cls_h3_h128_selectorA']
out_path = os.path.join(base, 'policy_eval', 'task702_sweep', 'smoke_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task702_classifier', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    smoke = data['smoke_summary']
    rows.append({
        'variant': variant,
        'selector': data['selector'],
        'horizon': data['horizon'],
        'hidden_dim': data['hidden_dim'],
        'induced_seld': smoke['induced_seld']['SELD'],
        'hold_ratio': smoke['imitation_metrics']['hold_ratio'],
        'switch_rate': smoke['imitation_metrics']['switch_rate'],
        'final_absolute_yaw_mae': smoke['imitation_metrics']['final_absolute_yaw_sequence_mae'],
        'override_rate': smoke['override_rate'],
        'gap_to_task640v2': smoke['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': smoke['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        'gap_to_task700_best_planner': smoke['gap_to_task700_best_planner'],
        'planner_recovery_ratio': smoke['planner_recovery_ratio'],
        'planner_good_coverage': smoke['planner_good_coverage'],
        'selector_false_override_rate': smoke['selector_false_override_rate'],
        'good_precision': smoke['classifier_eval']['good_precision'],
        'good_recall': smoke['classifier_eval']['good_recall'],
        'planner_best_in_good_set_rate': smoke['classifier_eval']['planner_best_in_good_set_rate'],
        'top_good_hit_rate': smoke['classifier_eval']['top_good_hit_rate'],
        'mean_good_actions_per_state': smoke['classifier_eval']['mean_good_actions_per_state'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader()
    writer.writerows(rows)
PY

BEST_SMOKE_VARIANT="$(${PYTHON_BIN[@]} - <<'PY'
BEST_SMOKE_VARIANT="$($HOST_PYTHON - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['cls_h1_h128_selectorA','cls_h1_h256_selectorA','cls_h1_h128_selectorB','cls_h3_h128_selectorA']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task702_classifier', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    seld = float(data['smoke_summary']['induced_seld']['SELD'])
    if best is None or seld < best[1]:
        best = (variant, seld, float(data['smoke_summary']['comparison_gaps'].get('gap_to_task640v2_SELD')))
print(best[0] if best else '')
PY
)"

SMOKE_PASS="$($HOST_PYTHON - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['cls_h1_h128_selectorA','cls_h1_h256_selectorA','cls_h1_h128_selectorB','cls_h3_h128_selectorA']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task702_classifier', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    smoke = data['smoke_summary']
    seld = float(smoke['induced_seld']['SELD'])
    gap = float(smoke['comparison_gaps'].get('gap_to_task640v2_SELD'))
    if best is None or seld < best[1]:
        best = (variant, seld, gap)
print('1' if best and best[2] < 0.0 else '0')
PY
)"

if [[ -n "$BEST_SMOKE_VARIANT" && "$SMOKE_PASS" == "1" ]]; then
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$BEST_SMOKE_VARIANT" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=1 \
  SMOKE_TARGET_JOB_ID="$SMOKE_TARGET_JOB_ID" \
  SMALLVAL_TARGET_JOB_ID="$SMALLVAL_TARGET_JOB_ID" \
  CLASSIFIER_ROOT="results_l2/task702_classifier/${BEST_SMOKE_VARIANT}" \
  CHECKPOINT_PATH="results_l2/task702_classifier/${BEST_SMOKE_VARIANT}/best.pt" \
  SUMMARY_JSON="results_l2/task702_classifier/${BEST_SMOKE_VARIANT}/summary.json" \
  SUMMARY_MD="results_l2/task702_classifier/${BEST_SMOKE_VARIANT}/summary.md" \
  EVAL_ROOT="policy_eval/task702_${BEST_SMOKE_VARIANT}" \
  ./train_task702_classifier.sh

  "$HOST_PYTHON" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['cls_h1_h128_selectorA','cls_h1_h256_selectorA','cls_h1_h128_selectorB','cls_h3_h128_selectorA']
out_path = os.path.join(base, 'policy_eval', 'task702_sweep', 'smallval_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task702_classifier', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    with open(path) as f:
        data = json.load(f)
    if 'smallval_summary' not in data:
        continue
    sv = data['smallval_summary']
    rows.append({
        'variant': variant,
        'selector': data['selector'],
        'horizon': data['horizon'],
        'hidden_dim': data['hidden_dim'],
        'induced_seld': sv['induced_seld']['SELD'],
        'hold_ratio': sv['imitation_metrics']['hold_ratio'],
        'switch_rate': sv['imitation_metrics']['switch_rate'],
        'final_absolute_yaw_mae': sv['imitation_metrics']['final_absolute_yaw_sequence_mae'],
        'override_rate': sv['override_rate'],
        'gap_to_task640v2': sv['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_lag_prev_teacher': sv['comparison_gaps'].get('gap_to_lag_prev_teacher_SELD'),
        'gap_to_task700_best_planner': sv['gap_to_task700_best_planner'],
        'planner_recovery_ratio': sv['planner_recovery_ratio'],
        'planner_good_coverage': sv['planner_good_coverage'],
        'selector_false_override_rate': sv['selector_false_override_rate'],
        'good_precision': sv['classifier_eval']['good_precision'],
        'good_recall': sv['classifier_eval']['good_recall'],
        'planner_best_in_good_set_rate': sv['classifier_eval']['planner_best_in_good_set_rate'],
        'top_good_hit_rate': sv['classifier_eval']['top_good_hit_rate'],
        'mean_good_actions_per_state': sv['classifier_eval']['mean_good_actions_per_state'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader()
    writer.writerows(rows)
PY
else
  cat > policy_eval/task702_sweep/smallval_results.csv <<'CSV'
variant,status,reason
<none>,skipped,smoke classification gate failed
CSV
fi

"${PYTHON_BIN[@]}" task702_pipeline.py package \
  --output-root results_l2/task702_package \
  --classifier-root results_l2/task702_classifier \
  --variants "$VARIANTS" \
  --smoke-target-summary-json results_l2/task702_targets/${SMOKE_TARGET_JOB_ID}/summary.json \
  --smallval-target-summary-json results_l2/task702_targets/${SMALLVAL_TARGET_JOB_ID}/summary.json
