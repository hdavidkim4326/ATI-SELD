#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task651_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
RUN_REWARD_CACHE="${RUN_REWARD_CACHE:-1}"
RUN_PLAN="${RUN_PLAN:-1}"
RUN_IMITATION="${RUN_IMITATION:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-256}"
HIDDEN_DIM="${HIDDEN_DIM:-64}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
SWITCH_COST="${SWITCH_COST:-0.005}"
HORIZON="${HORIZON:-3}"
GAMMA="${GAMMA:-0.9}"
THRESHOLD="${THRESHOLD:-0.5}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635_smallval8/summary_with_induced.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smallval636v2/summary.json"
  DEFAULT_TASK639V3_REF="policy_eval/task639v3_task639v3_t612/summary.json"
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smallval_t612/summary.json"
  DEFAULT_TASK640V2_REF="$(latest_match "policy_eval/task640v2_both_full_t${TEACHER_TASK_ID}_*_smallval8/summary.json")"
  DEFAULT_TASK640V2_REF="${DEFAULT_TASK640V2_REF:-policy_eval/task640v2_both_both_smallval_t${TEACHER_TASK_ID}_reval/summary.json}"
else
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smoke/summary.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635/summary.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smoke636/summary.json"
  DEFAULT_TASK639V3_REF="policy_eval/task639v3_task639v3_t612/summary.json"
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smoke_t612/summary.json"
  DEFAULT_TASK640V2_REF="policy_eval/task640v2_both_both_smoke_t${TEACHER_TASK_ID}_reval/summary.json"
fi

TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-$DEFAULT_TASK634_REF}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-$DEFAULT_TASK635_REF}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-$DEFAULT_TASK636_REF}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-$DEFAULT_TASK639V3_REF}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-$DEFAULT_TASK640V3_REF}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-$DEFAULT_TASK640V2_REF}"

if [[ "$RUN_REWARD_CACHE" == "1" ]]; then
  RUN_MODE="$RUN_MODE" TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$JOB_ID" DEVICE_ARG="$DEVICE_ARG" \
    SWITCH_COST="$SWITCH_COST" HORIZON="$HORIZON" GAMMA="$GAMMA" \
    ./run_task651_build_reward_cache.sh
fi

if [[ "$RUN_PLAN" == "1" ]]; then
  RUN_MODE="$RUN_MODE" TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$JOB_ID" \
    TASK634_REF_SUMMARY="$TASK634_REF_SUMMARY" TASK635_REF_SUMMARY="$TASK635_REF_SUMMARY" TASK636_REF_SUMMARY="$TASK636_REF_SUMMARY" \
    TASK639V3_REF_SUMMARY="$TASK639V3_REF_SUMMARY" TASK640V3_REF_SUMMARY="$TASK640V3_REF_SUMMARY" TASK640V2_REF_SUMMARY="$TASK640V2_REF_SUMMARY" \
    ./run_task651_plan.sh
fi

PLAN_PAYLOAD_PATH="${PLAN_PAYLOAD_PATH:-results_l2/task651_planner/${JOB_ID}/plan_payload.pt}"
MODEL_DIR="policy_models/task651_${JOB_ID}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${MODEL_DIR}/best.pt}"
TRAIN_SUMMARY_JSON="${TRAIN_SUMMARY_JSON:-${MODEL_DIR}/train_summary.json}"
TRAIN_SUMMARY_MD="${TRAIN_SUMMARY_MD:-${MODEL_DIR}/train_summary.md}"

if [[ "$RUN_IMITATION" == "1" ]]; then
  "${PYTHON_BIN[@]}" task651_pipeline.py train \
    --plan-payload-path "$PLAN_PAYLOAD_PATH" \
    --device "$DEVICE_ARG" \
    --hidden-dim "$HIDDEN_DIM" \
    --batch-size "$BATCH_SIZE" \
    --max-epochs "$MAX_EPOCHS" \
    --lr "$LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --checkpoint-path "$CHECKPOINT_PATH" \
    --summary-json "$TRAIN_SUMMARY_JSON" \
    --summary-md "$TRAIN_SUMMARY_MD"
fi

if [[ "$RUN_EVAL" == "1" ]]; then
  RUN_MODE="$RUN_MODE" TEACHER_TASK_ID="$TEACHER_TASK_ID" JOB_ID="$JOB_ID" DEVICE_ARG="$DEVICE_ARG" \
    CHECKPOINT_PATH="$CHECKPOINT_PATH" PLAN_PAYLOAD_PATH="$PLAN_PAYLOAD_PATH" THRESHOLD="$THRESHOLD" SWITCH_COST="$SWITCH_COST" \
    TASK634_REF_SUMMARY="$TASK634_REF_SUMMARY" TASK635_REF_SUMMARY="$TASK635_REF_SUMMARY" TASK636_REF_SUMMARY="$TASK636_REF_SUMMARY" \
    TASK639V3_REF_SUMMARY="$TASK639V3_REF_SUMMARY" TASK640V3_REF_SUMMARY="$TASK640V3_REF_SUMMARY" TASK640V2_REF_SUMMARY="$TASK640V2_REF_SUMMARY" \
    ./run_task651_eval.sh
fi
