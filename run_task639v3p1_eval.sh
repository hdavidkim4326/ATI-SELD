#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
SOURCE_JOB_ID="${SOURCE_JOB_ID:-task639v3_t${TEACHER_TASK_ID}}"
JOB_ID="${JOB_ID:-task639v3p1_t${TEACHER_TASK_ID}}"
RUN_MODE="${RUN_MODE:-smoke}"
DATASET_PATH="${DATASET_PATH:-/tmp/task639_smoke.pt}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-policy_models/task639v3_${SOURCE_JOB_ID}/best.pt}"
EVALUATOR_TASK_ID="${EVALUATOR_TASK_ID:-${TEACHER_TASK_ID}}"
EVALUATOR_JOB_ID="${EVALUATOR_JOB_ID:-oracle${EVALUATOR_TASK_ID}}"
DEVICE_ARG="${DEVICE_ARG:-auto}"
FORCE_REBUILD="${FORCE_REBUILD:-1}"
SKIP_INDUCED_SELD="${SKIP_INDUCED_SELD:-0}"
SUBSET_MANIFEST="${SUBSET_MANIFEST:-policy_datasets/subsets/task63_smoke_subset.json}"

SWITCH_COST="${SWITCH_COST:-0.0}"
SWITCH_COSTS="${SWITCH_COSTS:-0.0,0.001,0.005}"
TAU_HOLD="${TAU_HOLD:-0.0}"
TAU_HOLDS="${TAU_HOLDS:-0.0,0.02}"
TAU_MARGIN="${TAU_MARGIN:-0.0}"
TAU_MARGINS="${TAU_MARGINS:-0.0,0.01}"
TAU_AMB="${TAU_AMB:-disabled}"
TAU_AMBS="${TAU_AMBS:-disabled,0.75}"
TAU_HOLD_AMB="${TAU_HOLD_AMB:-0.02}"
TAU_HOLD_AMBS="${TAU_HOLD_AMBS:-0.02}"
SCORE_TEMPERATURE="${SCORE_TEMPERATURE:-1.0}"
SCORE_TEMPS="${SCORE_TEMPS:-1.0,0.75,1.25}"

ROLLOUT_DIR_OVERRIDE="${ROLLOUT_DIR_OVERRIDE:-teacher_actions/policy_rollouts/task639v3p1_${JOB_ID}}"
EVAL_DIR_OVERRIDE="${EVAL_DIR_OVERRIDE:-policy_eval/task639v3p1_${JOB_ID}}"
INDUCED_OUTPUT_DIR="${INDUCED_OUTPUT_DIR:-results_audio/task639v3p1_${JOB_ID}_smoke_induced}"

TASK634_REF_SUMMARY="${TASK634_REF_SUMMARY:-policy_eval/task634_smoke634_smoke/summary.json}"
TASK635_REF_SUMMARY="${TASK635_REF_SUMMARY:-policy_eval/task635_smoke635/summary.json}"
TASK636_REF_SUMMARY="${TASK636_REF_SUMMARY:-policy_eval/task636_smoke636/summary.json}"
TASK639_REF_SUMMARY="${TASK639_REF_SUMMARY:-policy_eval/task639_smoke639/summary.json}"
TASK639V3_REF_SUMMARY="${TASK639V3_REF_SUMMARY:-policy_eval/task639v3_${SOURCE_JOB_ID}/summary.json}"

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task639v3p1_eval_${JOB_ID}_${TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $(date '+%F %T') Task639v3.1 Inference Calibration 시작 ==="
echo "checkpoint=${CHECKPOINT_PATH}"
echo "subset_manifest=${SUBSET_MANIFEST}"
echo "sweep: switch_costs=${SWITCH_COSTS} tau_holds=${TAU_HOLDS} tau_margins=${TAU_MARGINS} tau_ambs=${TAU_AMBS} tau_hold_ambs=${TAU_HOLD_AMBS} temps=${SCORE_TEMPS}"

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
    --tau-hold "${TAU_HOLD}"
    --tau-hold-sweep "${TAU_HOLDS}"
    --tau-margin "${TAU_MARGIN}"
    --tau-margin-sweep "${TAU_MARGINS}"
    --tau-amb "${TAU_AMB}"
    --tau-amb-sweep "${TAU_AMBS}"
    --tau-hold-amb "${TAU_HOLD_AMB}"
    --tau-hold-amb-sweep "${TAU_HOLD_AMBS}"
    --score-temperature "${SCORE_TEMPERATURE}"
    --score-temperature-sweep "${SCORE_TEMPS}"
    --subset-manifest "${SUBSET_MANIFEST}"
    --rollout-dir-override "${ROLLOUT_DIR_OVERRIDE}"
    --eval-dir-override "${EVAL_DIR_OVERRIDE}"
    --induced-output-dir "${INDUCED_OUTPUT_DIR}"
    --task634-ref-summary "${TASK634_REF_SUMMARY}"
    --task635-ref-summary "${TASK635_REF_SUMMARY}"
    --task636-ref-summary "${TASK636_REF_SUMMARY}"
    --task639-ref-summary "${TASK639_REF_SUMMARY}"
    --task639v3-ref-summary "${TASK639V3_REF_SUMMARY}"
    --evaluation-variant "task639v3p1"
    --experiment-purpose "Inference-only hold competition calibration on current task639v3 checkpoint; no retraining"
)
if [[ "${FORCE_REBUILD}" == "1" ]]; then eval_cmd+=(--force-rebuild); fi
if [[ "${SKIP_INDUCED_SELD}" == "1" ]]; then eval_cmd+=(--skip-induced-seld); fi
"${eval_cmd[@]}"

echo "=== $(date '+%F %T') Task639v3.1 Inference Calibration 종료 ==="
