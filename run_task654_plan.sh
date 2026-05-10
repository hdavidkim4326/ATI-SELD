#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
VARIANT="${VARIANT:-short_horizon_base}"
JOB_ID="${JOB_ID:-${VARIANT}_${RUN_MODE}_t${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${TEACHER_TASK_ID}}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

REWARD_CACHE_DIR="results_l2/task654_reward_cache/${JOB_ID}"
REWARD_CACHE_PATH="${REWARD_CACHE_PATH:-${REWARD_CACHE_DIR}/reward_cache.pt}"
PLAN_DIR="results_l2/task654_planner/${JOB_ID}"
SUMMARY_JSON="${SUMMARY_JSON:-${PLAN_DIR}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${PLAN_DIR}/summary.md}"
SUMMARY_CSV="${SUMMARY_CSV:-${PLAN_DIR}/summary.csv}"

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

"${PYTHON_BIN[@]}" task654_pipeline.py plan \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --evaluator-job-id "$EVALUATOR_JOB_ID" \
  --reward-cache-path "$REWARD_CACHE_PATH" \
  --output-root "$PLAN_DIR" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --summary-csv "$SUMMARY_CSV" \
  --task634-ref-summary "$TASK634_REF_SUMMARY" \
  --task635-ref-summary "$TASK635_REF_SUMMARY" \
  --task636-ref-summary "$TASK636_REF_SUMMARY" \
  --task639v3-ref-summary "$TASK639V3_REF_SUMMARY" \
  --task640v3-ref-summary "$TASK640V3_REF_SUMMARY" \
  --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
