#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
BATCH_SIZE="${BATCH_SIZE:-512}"
MAX_EPOCHS="${MAX_EPOCHS:-6}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
VARIANTS="${VARIANTS:-task703B_h1_h128_gm0p02_cm0p01,task703B_h1_h256_gm0p02_cm0p01,task703B_h1_h128_gm0p03_cm0p02}"
HOST_PYTHON="${HOST_PYTHON:-python}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

mkdir -p policy_eval/task703_sweep results_l2/task703_package results_l2/task703_models results_l2/task703_targets

# Shared target payloads for the two threshold regimes.
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="task703_smoke_default_t${TEACHER_TASK_ID}" GATE_POS_MARGIN=0.02 KEEP_MARGIN=0.005 CHOOSER_MARGIN=0.01 HORIZONS=1 ./build_task703_targets.sh
RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="task703_smallval_default_t${TEACHER_TASK_ID}" GATE_POS_MARGIN=0.02 KEEP_MARGIN=0.005 CHOOSER_MARGIN=0.01 HORIZONS=1 ./build_task703_targets.sh
RUN_MODE=smoke TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="task703_smoke_strict_t${TEACHER_TASK_ID}" GATE_POS_MARGIN=0.03 KEEP_MARGIN=0.005 CHOOSER_MARGIN=0.02 HORIZONS=1 ./build_task703_targets.sh
RUN_MODE=smallval TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="task703_smallval_strict_t${TEACHER_TASK_ID}" GATE_POS_MARGIN=0.03 KEEP_MARGIN=0.005 CHOOSER_MARGIN=0.02 HORIZONS=1 ./build_task703_targets.sh

for variant in ${VARIANTS//,/ }; do
  smoke_target="results_l2/task703_targets/task703_smoke_default_t${TEACHER_TASK_ID}/target_payload.pt"
  smallval_target="results_l2/task703_targets/task703_smallval_default_t${TEACHER_TASK_ID}/target_payload.pt"
  if [[ "$variant" == *gm0p03_cm0p02 ]]; then
    smoke_target="results_l2/task703_targets/task703_smoke_strict_t${TEACHER_TASK_ID}/target_payload.pt"
    smallval_target="results_l2/task703_targets/task703_smallval_strict_t${TEACHER_TASK_ID}/target_payload.pt"
  fi
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$variant" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=0 \
  SMOKE_TARGET_PATH="$smoke_target" \
  SMALLVAL_TARGET_PATH="$smallval_target" \
  MODEL_ROOT="results_l2/task703_models/${variant}" \
  CHECKPOINT_PATH="results_l2/task703_models/${variant}/best.pt" \
  SUMMARY_JSON="results_l2/task703_models/${variant}/summary.json" \
  SUMMARY_MD="results_l2/task703_models/${variant}/summary.md" \
  EVAL_ROOT="policy_eval/task703_${variant}" \
  ./train_task703.sh
done

"$HOST_PYTHON" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['task703B_h1_h128_gm0p02_cm0p01','task703B_h1_h256_gm0p02_cm0p01','task703B_h1_h128_gm0p03_cm0p02']
out_path = os.path.join(base, 'policy_eval', 'task703_sweep', 'smoke_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task703_models', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    data = json.load(open(path))
    sm = data['smoke_summary']
    rows.append({
        'variant': variant,
        'induced_seld': sm['induced_seld']['SELD'],
        'hold_ratio': sm['imitation_metrics']['hold_ratio'],
        'override_rate': sm['override_rate'],
        'switch_rate': sm['imitation_metrics']['switch_rate'],
        'gap_to_task640v2': sm['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_task702_best': sm['gap_to_task702_best'],
        'gap_to_task700_best_planner': sm['gap_to_task700_best_planner'],
        'gate_precision': sm['gate_precision'],
        'gate_recall': sm['gate_recall'],
        'chooser_accuracy_on_override_subset': sm['chooser_accuracy_on_override_subset'],
        'override_improvement_rate': sm['override_improvement_rate'],
        'selector_false_override_rate': sm['selector_false_override_rate'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader(); writer.writerows(rows)
PY

BEST_SMOKE_VARIANT="$($HOST_PYTHON - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['task703B_h1_h128_gm0p02_cm0p01','task703B_h1_h256_gm0p02_cm0p01','task703B_h1_h128_gm0p03_cm0p02']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task703_models', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    data = json.load(open(path))
    sm = data['smoke_summary']
    cur = (variant, float(sm['induced_seld']['SELD']), float(sm['comparison_gaps'].get('gap_to_task640v2_SELD')))
    if best is None or cur[1] < best[1]:
        best = cur
print(best[0] if best else '')
PY
)"

SMOKE_PASS="$($HOST_PYTHON - <<'PY'
import json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['task703B_h1_h128_gm0p02_cm0p01','task703B_h1_h256_gm0p02_cm0p01','task703B_h1_h128_gm0p03_cm0p02']
best = None
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task703_models', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    data = json.load(open(path))
    sm = data['smoke_summary']
    cur = (variant, float(sm['induced_seld']['SELD']), float(sm['comparison_gaps'].get('gap_to_task640v2_SELD')))
    if best is None or cur[1] < best[1]:
        best = cur
print('1' if best and best[2] < 0.0 else '0')
PY
)"

if [[ -n "$BEST_SMOKE_VARIANT" && "$SMOKE_PASS" == "1" ]]; then
  smoke_target="results_l2/task703_targets/task703_smoke_default_t${TEACHER_TASK_ID}/target_payload.pt"
  smallval_target="results_l2/task703_targets/task703_smallval_default_t${TEACHER_TASK_ID}/target_payload.pt"
  if [[ "$BEST_SMOKE_VARIANT" == *gm0p03_cm0p02 ]]; then
    smoke_target="results_l2/task703_targets/task703_smoke_strict_t${TEACHER_TASK_ID}/target_payload.pt"
    smallval_target="results_l2/task703_targets/task703_smallval_strict_t${TEACHER_TASK_ID}/target_payload.pt"
  fi
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$BEST_SMOKE_VARIANT" \
  DEVICE_ARG="$DEVICE_ARG" \
  BATCH_SIZE="$BATCH_SIZE" \
  MAX_EPOCHS="$MAX_EPOCHS" \
  LR="$LR" \
  WEIGHT_DECAY="$WEIGHT_DECAY" \
  RUN_SMALLVAL=1 \
  SMOKE_TARGET_PATH="$smoke_target" \
  SMALLVAL_TARGET_PATH="$smallval_target" \
  MODEL_ROOT="results_l2/task703_models/${BEST_SMOKE_VARIANT}" \
  CHECKPOINT_PATH="results_l2/task703_models/${BEST_SMOKE_VARIANT}/best.pt" \
  SUMMARY_JSON="results_l2/task703_models/${BEST_SMOKE_VARIANT}/summary.json" \
  SUMMARY_MD="results_l2/task703_models/${BEST_SMOKE_VARIANT}/summary.md" \
  EVAL_ROOT="policy_eval/task703_${BEST_SMOKE_VARIANT}" \
  ./train_task703.sh

  "$HOST_PYTHON" - <<'PY'
import csv, json, os
base = '/home/hdavidkim/Audio/ATI_Audio_Prior'
variants = ['task703B_h1_h128_gm0p02_cm0p01','task703B_h1_h256_gm0p02_cm0p01','task703B_h1_h128_gm0p03_cm0p02']
out_path = os.path.join(base, 'policy_eval', 'task703_sweep', 'smallval_results.csv')
rows = []
for variant in variants:
    path = os.path.join(base, 'results_l2', 'task703_models', variant, 'summary.json')
    if not os.path.isfile(path):
        continue
    data = json.load(open(path))
    if 'smallval_summary' not in data:
        continue
    sm = data['smallval_summary']
    rows.append({
        'variant': variant,
        'induced_seld': sm['induced_seld']['SELD'],
        'hold_ratio': sm['imitation_metrics']['hold_ratio'],
        'override_rate': sm['override_rate'],
        'switch_rate': sm['imitation_metrics']['switch_rate'],
        'gap_to_task640v2': sm['comparison_gaps'].get('gap_to_task640v2_SELD'),
        'gap_to_task702_best': sm['gap_to_task702_best'],
        'gap_to_task700_best_planner': sm['gap_to_task700_best_planner'],
        'gate_precision': sm['gate_precision'],
        'gate_recall': sm['gate_recall'],
        'chooser_accuracy_on_override_subset': sm['chooser_accuracy_on_override_subset'],
        'override_improvement_rate': sm['override_improvement_rate'],
        'selector_false_override_rate': sm['selector_false_override_rate'],
    })
rows.sort(key=lambda r: r['induced_seld'])
with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['variant'])
    writer.writeheader(); writer.writerows(rows)
PY
else
  cat > policy_eval/task703_sweep/smallval_results.csv <<'CSV'
variant,status,reason
<none>,skipped,smoke gate+chooser branch failed to beat task640v2_both
CSV
fi

"${PYTHON_BIN[@]}" task703_pipeline.py package \
  --output-root results_l2/task703_package \
  --model-root results_l2/task703_models \
  --variants "$VARIANTS" \
  --smoke-target-summary-json results_l2/task703_targets/task703_smoke_default_t${TEACHER_TASK_ID}/summary.json \
  --smallval-target-summary-json results_l2/task703_targets/task703_smallval_default_t${TEACHER_TASK_ID}/summary.json
