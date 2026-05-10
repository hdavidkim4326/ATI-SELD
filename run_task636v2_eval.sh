#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
JOB_ID="${JOB_ID:-task636v2_t${TEACHER_TASK_ID}}"
RUN_MODE="${RUN_MODE:-smoke}"
DATASET_PATH="${DATASET_PATH:-policy_datasets/task636v2_teacher${TEACHER_TASK_ID}_utility.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task636v2_${JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-}"
SWITCH_COST="${SWITCH_COST:-0.01}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.005,0.01,0.02}"
ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-}"
TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-}"

if [[ -z "${SUBSET_MANIFEST}" ]]; then
    if [[ "${RUN_MODE}" == "smoke" ]]; then
        SUBSET_MANIFEST="policy_datasets/subsets/task63_smoke_subset.json"
        INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task636v2_${JOB_ID}_smoke_induced}"
        TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smoke636/summary.json}"
        TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smoke/summary.json}"
        TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635/summary.json}"
    elif [[ "${RUN_MODE}" == "smallval" ]]; then
        SUBSET_MANIFEST="policy_datasets/subsets/task63_smallval8_subset.json"
        INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task636v2_${JOB_ID}_smallval8_induced}"
        TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smallval636v2/summary.json}"
        TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smallval8_thr0p3_quick/summary_with_induced.json}"
        TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635_smallval8/summary_with_induced.json}"
    fi
fi

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task636v2_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task636v2 Eval 시작 ==="
echo "JOB_ID=${JOB_ID}, TEACHER_TASK_ID=${TEACHER_TASK_ID}, EVALUATOR_TASK_ID=${EVALUATOR_TASK_ID}, EVALUATOR_JOB_ID=${EVALUATOR_JOB_ID}"
echo "CHECKPOINT_PATH=${CHECKPOINT_PATH}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "SUBSET_MANIFEST=${SUBSET_MANIFEST:-none}, SWITCH_COST=${SWITCH_COST}, SWITCH_COSTS=${SWITCH_COSTS}"
echo "LOG_FILE=${LOG_FILE}"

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
)
if [[ -n "${SUBSET_MANIFEST}" ]]; then
    CMD+=(--subset-manifest "${SUBSET_MANIFEST}")
fi
if [[ -n "${ROLLOUT_DIR_OVERRIDE}" ]]; then
    CMD+=(--rollout-dir-override "${ROLLOUT_DIR_OVERRIDE}")
fi
if [[ -n "${EVAL_DIR_OVERRIDE}" ]]; then
    CMD+=(--eval-dir-override "${EVAL_DIR_OVERRIDE}")
fi
if [[ -n "${INDUCED_OUTPUT_DIR}" ]]; then
    CMD+=(--induced-output-dir "${INDUCED_OUTPUT_DIR}")
fi
if [[ -n "${TASK634_REF_SUMMARY}" ]]; then
    CMD+=(--task634-ref-summary "${TASK634_REF_SUMMARY}")
fi
if [[ -n "${TASK635_REF_SUMMARY}" ]]; then
    CMD+=(--task635-ref-summary "${TASK635_REF_SUMMARY}")
fi
if [[ -n "${TASK636_REF_SUMMARY}" ]]; then
    CMD+=(--task636-ref-summary "${TASK636_REF_SUMMARY}")
fi
if [[ "${FORCE_REBUILD}" == "1" ]]; then
    CMD+=(--force-rebuild)
fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then
    CMD+=(--skip-induced-seld)
fi
"${CMD[@]}"
