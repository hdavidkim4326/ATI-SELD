#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task644_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smallval_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smalltrain2_smallval8.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635_smallval8/summary_with_induced.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smallval636v2/summary.json"
  DEFAULT_TASK639V3_REF=""
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smallval_t612/summary.json"
  DEFAULT_TASK640V2_REF="policy_eval/task640v2_both_both_smallval_t612_reval/summary.json"
else
  DEFAULT_BASE_CHECKPOINT="policy_models/task640v2_both_both_smoke_t${TEACHER_TASK_ID}/best.pt"
  DEFAULT_DATASET_PATH="/tmp/task640_smoke.pt"
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smoke/summary.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635/summary.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smoke636/summary.json"
  DEFAULT_TASK639V3_REF="policy_eval/task639v3_task639v3_t612/summary.json"
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smoke_t612/summary.json"
  DEFAULT_TASK640V2_REF="policy_eval/task640v2_both_both_smoke_t612_reval/summary.json"
fi

BASE_CHECKPOINT="${BASE_CHECKPOINT:-$DEFAULT_BASE_CHECKPOINT}"
PAIR_CHECKPOINT="${PAIR_CHECKPOINT:-policy_models/task644_${JOB_ID}/best.pt}"
DATASET_PATH="${DATASET_PATH:-$DEFAULT_DATASET_PATH}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
EVAL_DIR="${EVAL_DIR:-policy_eval/task644_${JOB_ID}}"
ROLLOUT_DIR="${ROLLOUT_DIR:-teacher_actions/policy_rollouts/task644_${JOB_ID}}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task644_${JOB_ID}_induced}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
ALPHA_SWEEP="${ALPHA_SWEEP:-0.02,0.05,0.1}"
OVERRIDE_THRESHOLD_SWEEP="${OVERRIDE_THRESHOLD_SWEEP:-0.55,0.6,0.7}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"

TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-$DEFAULT_TASK634_REF}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-$DEFAULT_TASK635_REF}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-$DEFAULT_TASK636_REF}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-$DEFAULT_TASK639V3_REF}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-$DEFAULT_TASK640V3_REF}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-$DEFAULT_TASK640V2_REF}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task644_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') task644 eval start ==="
echo "BASE_CHECKPOINT=$BASE_CHECKPOINT"
echo "PAIR_CHECKPOINT=$PAIR_CHECKPOINT"

CMD=(
  conda run -n seld python task644_pipeline.py eval
  --base-checkpoint "$BASE_CHECKPOINT"
  --pair-checkpoint "$PAIR_CHECKPOINT"
  --dataset-path "$DATASET_PATH"
  --subset-manifest "$SUBSET_MANIFEST"
  --eval-dir "$EVAL_DIR"
  --rollout-dir "$ROLLOUT_DIR"
  --induced-output-dir "$INDUCED_OUTPUT_DIR"
  --teacher-task-id "$TEACHER_TASK_ID"
  --evaluator-task-id "$TEACHER_TASK_ID"
  --evaluator-job-id "oracle${TEACHER_TASK_ID}"
  --device "$DEVICE_ARG"
  --switch-cost-sweep "$SWITCH_COSTS"
  --alpha-sweep "$ALPHA_SWEEP"
  --override-threshold-sweep "$OVERRIDE_THRESHOLD_SWEEP"
  --task634-ref-summary "$TASK634_REF_SUMMARY"
  --task635-ref-summary "$TASK635_REF_SUMMARY"
  --task636-ref-summary "$TASK636_REF_SUMMARY"
  --task639v3-ref-summary "$TASK639V3_REF_SUMMARY"
  --task640v3-ref-summary "$TASK640V3_REF_SUMMARY"
  --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
)

if [[ "$FORCE_REBUILD" == "1" ]]; then
  CMD+=(--force-rebuild)
fi

"${CMD[@]}"
