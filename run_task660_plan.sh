#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task660_${RUN_MODE}_t${TEACHER_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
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

if [[ "$RUN_MODE" == "smallval" ]]; then
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
  DEFAULT_SIMULATOR_PATH="results_l2/task650_simulator/task650_smallval_t${TEACHER_TASK_ID}/simulator.pt"
  DEFAULT_TASK640V2_REF="$(latest_match "policy_eval/task640v2_both_full_t${TEACHER_TASK_ID}_*_smallval8/summary.json")"
  DEFAULT_TASK640V2_REF="${DEFAULT_TASK640V2_REF:-policy_eval/task640v2_both_both_smallval_t${TEACHER_TASK_ID}_reval/summary.json}"
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smallval_t${TEACHER_TASK_ID}/summary.json"
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635_smallval8/summary_with_induced.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smallval636v2/summary.json"
  DEFAULT_TASK639V3_REF="policy_eval/task639v3_task639v3_t612/summary.json"
else
  DEFAULT_SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
  DEFAULT_SIMULATOR_PATH="results_l2/task650_simulator/task650_smoke_t${TEACHER_TASK_ID}/simulator.pt"
  DEFAULT_TASK640V2_REF="policy_eval/task640v2_both_both_smoke_t${TEACHER_TASK_ID}_reval/summary.json"
  DEFAULT_TASK640V3_REF="policy_eval/task640v3_task640v3_smoke_t${TEACHER_TASK_ID}/summary.json"
  DEFAULT_TASK634_REF="policy_eval/task634_smoke634_smoke/summary.json"
  DEFAULT_TASK635_REF="policy_eval/task635_smoke635/summary.json"
  DEFAULT_TASK636_REF="policy_eval/task636_smoke636/summary.json"
  DEFAULT_TASK639V3_REF="policy_eval/task639v3_task639v3_t612/summary.json"
fi

CACHE_PATH="${CACHE_PATH:-results_l2/task660_cache/${JOB_ID}/return_cache.pt}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-$DEFAULT_SUBSET_MANIFEST}"
SIMULATOR_PATH="${SIMULATOR_PATH:-$DEFAULT_SIMULATOR_PATH}"
PLANNER_ROOT="${PLANNER_ROOT:-results_l2/task660_planner/${JOB_ID}}"
POLICY_EVAL_ROOT="${POLICY_EVAL_ROOT:-policy_eval/task660_${JOB_ID}}"
SUMMARY_JSON="${SUMMARY_JSON:-${PLANNER_ROOT}/summary.json}"
SUMMARY_MD="${SUMMARY_MD:-${PLANNER_ROOT}/summary.md}"
SUMMARY_CSV="${SUMMARY_CSV:-${PLANNER_ROOT}/summary.csv}"
PLAN_PAYLOAD_PATH="${PLAN_PAYLOAD_PATH:-${PLANNER_ROOT}/plan_payload.pt}"
PER_ACTION_ADVANTAGE_STATS_CSV="${PER_ACTION_ADVANTAGE_STATS_CSV:-${PLANNER_ROOT}/per_action_advantage_stats.csv}"
PER_ACTION_BEST_CSV="${PER_ACTION_BEST_CSV:-${PLANNER_ROOT}/per_action_best_over_base.csv}"
FILE_LEVEL_LEADERBOARD_CSV="${FILE_LEVEL_LEADERBOARD_CSV:-${PLANNER_ROOT}/file_level_leaderboard.csv}"
PLANNER_VS_BASE_CONFUSION_CSV="${PLANNER_VS_BASE_CONFUSION_CSV:-${PLANNER_ROOT}/planner_vs_base_confusion.csv}"

TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-$DEFAULT_TASK634_REF}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-$DEFAULT_TASK635_REF}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-$DEFAULT_TASK636_REF}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-$DEFAULT_TASK639V3_REF}"
TASK640V3_REF_SUMMARY="${TASK640V3_REF_SUMMARY:-$DEFAULT_TASK640V3_REF}"
TASK640V2_REF_SUMMARY="${TASK640V2_REF_SUMMARY:-$DEFAULT_TASK640V2_REF}"

"${PYTHON_BIN[@]}" task660_pipeline.py plan \
  --teacher-task-id "$TEACHER_TASK_ID" \
  --run-mode "$RUN_MODE" \
  --cache-path "$CACHE_PATH" \
  --simulator-path "$SIMULATOR_PATH" \
  --subset-manifest "$SUBSET_MANIFEST" \
  --device "$DEVICE_ARG" \
  --evaluator-job-id "$EVALUATOR_JOB_ID" \
  --output-root "$PLANNER_ROOT" \
  --policy-eval-root "$POLICY_EVAL_ROOT" \
  --summary-json "$SUMMARY_JSON" \
  --summary-md "$SUMMARY_MD" \
  --summary-csv "$SUMMARY_CSV" \
  --plan-payload-path "$PLAN_PAYLOAD_PATH" \
  --per-action-advantage-stats-csv "$PER_ACTION_ADVANTAGE_STATS_CSV" \
  --per-action-best-csv "$PER_ACTION_BEST_CSV" \
  --file-level-leaderboard-csv "$FILE_LEVEL_LEADERBOARD_CSV" \
  --planner-vs-base-confusion-csv "$PLANNER_VS_BASE_CONFUSION_CSV" \
  --task634-ref-summary "$TASK634_REF_SUMMARY" \
  --task635-ref-summary "$TASK635_REF_SUMMARY" \
  --task636-ref-summary "$TASK636_REF_SUMMARY" \
  --task639v3-ref-summary "$TASK639V3_REF_SUMMARY" \
  --task640v3-ref-summary "$TASK640V3_REF_SUMMARY" \
  --task640v2-ref-summary "$TASK640V2_REF_SUMMARY"
