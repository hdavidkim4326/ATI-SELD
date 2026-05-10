#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

YAW_AUG_CANDIDATES="${YAW_AUG_CANDIDATES:--90,-60,-30,0,30,60,90}"
CONTROL_YAW_CANDIDATES="${CONTROL_YAW_CANDIDATES:--90,-60,-30,0,30,60,90}"
HOLDOUT_TAKES="${HOLDOUT_TAKES:-1 2 3}"
DEVICE_ARG="${DEVICE_ARG:-cuda}"
ROTATION_SIGN="${ROTATION_SIGN:-1.0}"

METADATA_ROOT="${METADATA_ROOT:-today_offline_20260429/metadata/430_yaw_augmented_static_single}"
WORK_ROOT="${WORK_ROOT:-today_offline_20260429/work/430_yaw_augmented_static_single}"
SED_ROOT="${SED_ROOT:-physical_seld_results_runs_909/430_yaw_augmented_sed_gate}"
DOA_ROOT="${DOA_ROOT:-physical_seld_results_runs_909/430_yaw_augmented_doa}"
CONTROL_OUTPUT_ROOT="${CONTROL_OUTPUT_ROOT:-physical_seld_results_runs_909/430_yaw_augmented_control_eval}"
CONTROL_WORK_ROOT="${CONTROL_WORK_ROOT:-today_offline_20260429/work/430_yaw_augmented_control_eval}"

SED_EPOCHS="${SED_EPOCHS:-100}"
SED_PATIENCE="${SED_PATIENCE:-18}"
DOA_EPOCHS="${DOA_EPOCHS:-180}"
DOA_PATIENCE="${DOA_PATIENCE:-25}"
HIDDEN_DIM="${HIDDEN_DIM:-192}"
DROPOUT="${DROPOUT:-0.10}"
BATCH_SIZE="${BATCH_SIZE:-256}"

echo "[1/5] Prepare yaw-augmented static-single dataset and features"
python prepare_430_yaw_augmented_dataset.py \
  --metadata-root="${METADATA_ROOT}" \
  --work-root="${WORK_ROOT}" \
  --yaw-candidates="${YAW_AUG_CANDIDATES}" \
  --rotation-sign="${ROTATION_SIGN}" \
  --clean \
  --extract-features

FEAT_DIR="$(python - <<PY
import json
from pathlib import Path
p = Path("${METADATA_ROOT}") / "dataset_report.json"
d = json.load(p.open(encoding="utf-8"))
print(d["feature_dir_norm"])
PY
)"
MANIFEST="${METADATA_ROOT}/yaw_augmented_static_single_manifest.csv"
echo "  manifest: ${MANIFEST}"
echo "  feat_dir: ${FEAT_DIR}"

takes="$(python - <<PY
import csv
from pathlib import Path
p = Path("${MANIFEST}")
rows = list(csv.DictReader(p.open(newline='', encoding='utf-8')))
print(" ".join(str(x) for x in sorted({int(float(r["take"])) for r in rows})))
PY
)"
echo "  available takes: ${takes}"

echo "[2/5] Train yaw-augmented task909 SED gates"
for holdout in ${HOLDOUT_TAKES}; do
  if ! [[ " ${takes} " == *" ${holdout} "* ]]; then
    echo "  - skip holdout take ${holdout}; not present"
    continue
  fi
  train_takes="$(python - <<PY
holdout = int("${holdout}")
takes = [int(x) for x in "${takes}".split()]
print(",".join(str(x) for x in takes if x != holdout))
PY
)"
  echo "  - SED holdout take ${holdout}; train takes ${train_takes}"
  python train_task907_430_sed_gate.py \
    --manifest "${MANIFEST}" \
    --feat-dir "${FEAT_DIR}" \
    --output-root "${SED_ROOT}" \
    --job-id "task907_430_sed_holdout_take${holdout}" \
    --train-takes "${train_takes}" \
    --val-takes "${holdout}" \
    --epochs "${SED_EPOCHS}" \
    --patience "${SED_PATIENCE}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --dropout "${DROPOUT}" \
    --batch-size "${BATCH_SIZE}" \
    --device "${DEVICE_ARG}"
done

echo "[3/5] Train yaw-augmented task909 DOA heads"
for holdout in ${HOLDOUT_TAKES}; do
  if ! [[ " ${takes} " == *" ${holdout} "* ]]; then
    continue
  fi
  train_takes="$(python - <<PY
holdout = int("${holdout}")
takes = [int(x) for x in "${takes}".split()]
print(",".join(str(x) for x in takes if x != holdout))
PY
)"
  sed_gate="${SED_ROOT}/task907_430_sed_holdout_take${holdout}/model.pt"
  echo "  - DOA holdout take ${holdout}; train takes ${train_takes}"
  python train_task906_430_physical_doa_calibrated.py \
    --manifest "${MANIFEST}" \
    --feat-dir "${FEAT_DIR}" \
    --sed-gate-path "${sed_gate}" \
    --output-root "${DOA_ROOT}" \
    --job-id "task906_430_with_task907sed_holdout_take${holdout}" \
    --train-takes "${train_takes}" \
    --val-takes "${holdout}" \
    --epochs "${DOA_EPOCHS}" \
    --patience "${DOA_PATIENCE}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --dropout "${DROPOUT}" \
    --batch-size "${BATCH_SIZE}" \
    --device "${DEVICE_ARG}"
done

echo "[4/5] Summarize task909 evaluator"
python summarize_task907_430_sed_gate.py \
  --task907-root "${SED_ROOT}" \
  --output-root "${SED_ROOT}/reports"

python summarize_430_physical_experiment.py \
  --task906-root "${DOA_ROOT}" \
  --dataset-report "${METADATA_ROOT}/dataset_report.json" \
  --baseline-summary "today_offline_20260429/outputs/430_static_single_task903_eval/run_summary.json" \
  --output-root "${DOA_ROOT}/reports" \
  --pattern "task906_430_with_task907sed_holdout_take*"

echo "[5/5] Re-run yaw control eval with yaw-augmented evaluator"
python run_430_yaw_control_eval.py \
  --sed-root="${SED_ROOT}" \
  --doa-root="${DOA_ROOT}" \
  --output-root="${CONTROL_OUTPUT_ROOT}" \
  --work-root="${CONTROL_WORK_ROOT}" \
  --scenario-filter="static_single" \
  --yaw-candidates="${CONTROL_YAW_CANDIDATES}" \
  --eval-takes="1,2,3" \
  --device="${DEVICE_ARG}" \
  --rotation-sign="${ROTATION_SIGN}" \
  --clean

echo "Done."
echo "SED summary:     ${SED_ROOT}/reports/task907_430_sed_gate_summary.json"
echo "DOA summary:     ${DOA_ROOT}/reports/task906_430_leave_one_take_out_summary.json"
echo "Control summary: ${CONTROL_OUTPUT_ROOT}/yaw_control_summary.json"
