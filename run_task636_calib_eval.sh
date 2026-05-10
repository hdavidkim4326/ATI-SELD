#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RUN_MODE="${RUN_MODE:-smoke}"
TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task636calib_${RUN_MODE}}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"
SWITCH_COST="${SWITCH_COST:-0.0}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005,0.01,0.02}"
TAU_HOLD="${TAU_HOLD:-0.0}"
TAU_HOLDS="${TAU_HOLDS:-0.0,0.01,0.02,0.05}"
TAU_MARGIN="${TAU_MARGIN:-0.0}"
TAU_MARGINS="${TAU_MARGINS:-0.0,0.01,0.02}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
DATASET_PATH="${DATASET_PATH:-}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-}"
ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"

if [[ -z "${CHECKPOINT_PATH}" || -z "${DATASET_PATH}" || -z "${SUBSET_MANIFEST}" ]]; then
    if [[ "${RUN_MODE}" == "smoke" ]]; then
        CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task636_smoke636/best.pt}"
        DATASET_PATH="${DATASET_PATH:-/tmp/task636_smoke.pt}"
        SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"
        EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-policy_eval/task636_calib_${JOB_ID}}"
        ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-teacher_actions/policy_rollouts/task636_calib_${JOB_ID}}"
        INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task636_calib_${JOB_ID}_smoke_induced}"
        TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smoke636/summary.json}"
        TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smoke/summary.json}"
        TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635/summary.json}"
    elif [[ "${RUN_MODE}" == "smallval" ]]; then
        CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task636_smallval636v2/best.pt}"
        DATASET_PATH="${DATASET_PATH:-/tmp/task636_smalltrain2_smallval8.pt}"
        SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_smallval8_subset.json}"
        EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-policy_eval/task636_calib_${JOB_ID}}"
        ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-teacher_actions/policy_rollouts/task636_calib_${JOB_ID}}"
        INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task636_calib_${JOB_ID}_smallval8_induced}"
        TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smallval636v2/summary.json}"
        TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json}"
        TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635_smallval8/summary_with_induced.json}"
    fi
fi

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task636_calib_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task636 Calibration Eval 시작 ==="
echo "RUN_MODE=${RUN_MODE}, JOB_ID=${JOB_ID}"
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "SWITCH_COSTS=${SWITCH_COSTS}, TAU_HOLDS=${TAU_HOLDS}, TAU_MARGINS=${TAU_MARGINS}"
echo "SUBSET_MANIFEST=${SUBSET_MANIFEST}"

CMD=(
    conda run -n seld python eval_task63_policy.py
    --checkpoint "${CHECKPOINT_PATH}"
    --dataset-path "${DATASET_PATH}"
    --teacher-task-id "${TEACHER_TASK_ID}"
    --evaluator-task-id "${EVALUATOR_TASK_ID}"
    --evaluator-job-id "${EVALUATOR_JOB_ID}"
    --device "${DEVICE_ARG}"
    --switch-cost "${SWITCH_COST}"
    --switch-cost-sweep "${SWITCH_COSTS}"
    --tau-hold "${TAU_HOLD}"
    --tau-hold-sweep "${TAU_HOLDS}"
    --tau-margin "${TAU_MARGIN}"
    --tau-margin-sweep "${TAU_MARGINS}"
)
if [[ -n "${SUBSET_MANIFEST}" ]]; then CMD+=(--subset-manifest "${SUBSET_MANIFEST}"); fi
if [[ -n "${ROLLOUT_DIR_OVERRIDE}" ]]; then CMD+=(--rollout-dir-override "${ROLLOUT_DIR_OVERRIDE}"); fi
if [[ -n "${EVAL_DIR_OVERRIDE}" ]]; then CMD+=(--eval-dir-override "${EVAL_DIR_OVERRIDE}"); fi
if [[ -n "${INDUCED_OUTPUT_DIR}" ]]; then CMD+=(--induced-output-dir "${INDUCED_OUTPUT_DIR}"); fi
if [[ -n "${TASK634_REF_SUMMARY}" ]]; then CMD+=(--task634-ref-summary "${TASK634_REF_SUMMARY}"); fi
if [[ -n "${TASK635_REF_SUMMARY}" ]]; then CMD+=(--task635-ref-summary "${TASK635_REF_SUMMARY}"); fi
if [[ -n "${TASK636_REF_SUMMARY}" ]]; then CMD+=(--task636-ref-summary "${TASK636_REF_SUMMARY}"); fi
if [[ "${FORCE_REBUILD}" == "1" ]]; then CMD+=(--force-rebuild); fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then CMD+=(--skip-induced-seld); fi
"${CMD[@]}"
