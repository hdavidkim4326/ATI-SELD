#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

RUN_MODE="${RUN_MODE:-smallval}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
TEACHER_VERSION="${TEACHER_VERSION:-v3}"
SELECTOR_TEMPERATURE="${SELECTOR_TEMPERATURE:-0.35}"
GATE_ADV_THRESHOLD="${GATE_ADV_THRESHOLD:-0.002}"
GATE_MARGIN_THRESHOLD="${GATE_MARGIN_THRESHOLD:-0.0}"
DISCOUNT="${DISCOUNT:-0.85}"
SWITCH_COST="${SWITCH_COST:-0.0}"
YAW_CHANGE_PENALTY="${YAW_CHANGE_PENALTY:-0.0}"
PERSISTENCE_HORIZON="${PERSISTENCE_HORIZON:-3}"
PERSISTENCE_DISCOUNT="${PERSISTENCE_DISCOUNT:-0.7}"
INITIAL_YAW_MODE="${INITIAL_YAW_MODE:-fixed}"
INITIAL_YAW_CHOICES_DEG="${INITIAL_YAW_CHOICES_DEG:-0}"
GATE_ADV_THRESHOLDS="${GATE_ADV_THRESHOLDS:-0.0,0.0005,0.001,0.002,0.005,0.01}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"

if [[ "$RUN_MODE" == "smoke" ]]; then
  SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}_strongabs/simulator.pt}"
  TAG="task850_smoke_dual_oracle_${TEACHER_VERSION}_t${TEACHER_TASK_ID}"
else
  SIMULATOR_PATH="${SIMULATOR_PATH:-results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}_strongabs/simulator.pt}"
  TAG="task850_smallval_dual_oracle_${TEACHER_VERSION}_t${TEACHER_TASK_ID}"
fi

OUT_ROOT="${OUT_ROOT:-results_l2/task850_dual_teacher/${TAG}}"
TEACHER_PT="${OUT_ROOT}/teacher.pt"
BUILD_SUMMARY_JSON="${OUT_ROOT}/teacher_summary.json"
BUILD_SUMMARY_MD="${OUT_ROOT}/teacher_summary.md"
EVAL_ROOT="${OUT_ROOT}/eval"
EVAL_SUMMARY_JSON="${EVAL_ROOT}/summary.json"
EVAL_SUMMARY_MD="${EVAL_ROOT}/summary.md"

mkdir -p "$OUT_ROOT" "$EVAL_ROOT"

conda run -n seld --no-capture-output python task850_dual_oracle_teacher.py build \
  --simulator-path "$SIMULATOR_PATH" \
  --output-path "$TEACHER_PT" \
  --summary-json "$BUILD_SUMMARY_JSON" \
  --summary-md "$BUILD_SUMMARY_MD" \
  --selector-temperature "$SELECTOR_TEMPERATURE" \
  --gate-adv-threshold "$GATE_ADV_THRESHOLD" \
  --gate-margin-threshold "$GATE_MARGIN_THRESHOLD" \
  --teacher-version "$TEACHER_VERSION" \
  --discount "$DISCOUNT" \
  --switch-cost "$SWITCH_COST" \
  --yaw-change-penalty "$YAW_CHANGE_PENALTY" \
  --persistence-horizon "$PERSISTENCE_HORIZON" \
  --persistence-discount "$PERSISTENCE_DISCOUNT"

conda run -n seld --no-capture-output python task850_dual_oracle_teacher.py eval \
  --simulator-path "$SIMULATOR_PATH" \
  --teacher-path "$TEACHER_PT" \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --evaluator-job-id "$EVALUATOR_JOB_ID" \
  --device "$DEVICE_ARG" \
  --eval-root "$EVAL_ROOT" \
  --summary-json "$EVAL_SUMMARY_JSON" \
  --summary-md "$EVAL_SUMMARY_MD" \
  --initial-yaw-mode "$INITIAL_YAW_MODE" \
  --initial-yaw-choices-deg "$INITIAL_YAW_CHOICES_DEG" \
  --gate-adv-thresholds "$GATE_ADV_THRESHOLDS"
