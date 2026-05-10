#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task639v3_t${TEACHER_TASK_ID}}"
RUN_MODE="${RUN_MODE:-smoke}"
DATASET_PATH="${DATASET_PATH:-/tmp/task639_smoke.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task639v3_${JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
SWITCH_COST="${SWITCH_COST:-0.0}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task639v3_${JOB_ID}_${TEACHER_TASK_ID}_induced_smoke}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smoke/summary.json}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635/summary.json}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smoke636/summary.json}"
TASK639_REF_SUMMARY="${TASK639_REF_SUMMARY:-policy_eval/task639_smoke639/summary.json}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task639v3_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task639v3 Eval 시작 ==="

eval_cmd=(
    conda run -n seld python eval_task63_policy.py
    --checkpoint "${CHECKPOINT_PATH}"
    --dataset-path "${DATASET_PATH}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --evaluator-task-id "${EVALUATOR_TASK_ID}"
    --evaluator-job-id "${EVALUATOR_JOB_ID}"
    --device "${DEVICE_ARG}"
    --switch-cost "${SWITCH_COST}"
    --switch-cost-sweep "${SWITCH_COSTS}"
    --subset-manifest "${SUBSET_MANIFEST}"
    --task634-ref-summary "${TASK634_REF_SUMMARY}"
    --task635-ref-summary "${TASK635_REF_SUMMARY}"
    --task636-ref-summary "${TASK636_REF_SUMMARY}"
    --task639-ref-summary "${TASK639_REF_SUMMARY}"
)
if [[ -n "${ROLLOUT_DIR_OVERRIDE}" ]]; then eval_cmd+=(--rollout-dir-override "${ROLLOUT_DIR_OVERRIDE}"); fi
if [[ -n "${EVAL_DIR_OVERRIDE}" ]]; then eval_cmd+=(--eval-dir-override "${EVAL_DIR_OVERRIDE}"); fi
if [[ -n "${INDUCED_OUTPUT_DIR}" ]]; then eval_cmd+=(--induced-output-dir "${INDUCED_OUTPUT_DIR}"); fi
if [[ "${FORCE_REBUILD}" == "1" ]]; then eval_cmd+=(--force-rebuild); fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then eval_cmd+=(--skip-induced-seld); fi
"${eval_cmd[@]}"

echo "=== $(date '+%F %T') Task639v3 Eval 종료 ==="
