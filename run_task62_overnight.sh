#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] line ${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TASK_ID=62
JOB_ID="${JOB_ID:-beamoracle62v2}"
GPU_ID="${GPU_ID:-1}"
RUN_FEAT="${RUN_FEAT:-auto}" # auto | 1 | 0
RUN_SCORE="${RUN_SCORE:-1}" # 1 | 0
RUN_TEST_ONLY="${RUN_TEST_ONLY:-1}" # 1 | 0

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="logs/task62_${JOB_ID}_${TS}.log"
SUMMARY_FILE="logs/task62_${JOB_ID}_${TS}_summary.txt"

exec > >(tee -a "$LOG_FILE") 2>&1

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export SELD_BOOT_LOG="${SELD_BOOT_LOG:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_ID}}"

echo "=== $(date '+%F %T') Task62-v2(Model-aware Sensor-Action Oracle) 시작 ==="
echo "TASK_ID=${TASK_ID}, JOB_ID=${JOB_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, RUN_FEAT=${RUN_FEAT}, RUN_SCORE=${RUN_SCORE}, RUN_TEST_ONLY=${RUN_TEST_ONLY}"
echo "LOG_FILE=${LOG_FILE}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "seld" ]]; then
    if [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
        # 원클릭 실행을 위해 가능하면 seld 환경으로 자동 전환한다.
        # shellcheck disable=SC1091
        source "${HOME}/miniconda3/etc/profile.d/conda.sh"
        conda activate seld
        echo "[Info] conda env를 seld로 전환했습니다."
    else
        echo "[경고] conda env가 seld가 아닙니다. (현재: ${CONDA_DEFAULT_ENV:-none})"
        echo "[경고] numpy/torch 모듈 문제를 피하려면 conda activate seld 후 재실행하세요."
    fi
fi

BEAM_NORM_DIR="../DCASE2024_SELD_dataset/seld_feat_label/foa_dev_l2foa_beamoraclev2_norm"

DO_FEAT=1
if [[ "${RUN_FEAT}" == "0" ]]; then
    DO_FEAT=0
elif [[ "${RUN_FEAT}" == "auto" ]]; then
    if [[ -d "${BEAM_NORM_DIR}" ]] && find "${BEAM_NORM_DIR}" -name '*.npy' -print -quit | grep -q .; then
        DO_FEAT=0
        echo "Task62 정규화 feature가 이미 존재하여 Step1을 생략합니다: ${BEAM_NORM_DIR}"
    fi
fi

if [[ "${DO_FEAT}" == "1" ]]; then
    echo "=== $(date '+%F %T') Step 1: Feature Extraction (task 62) ==="
    stdbuf -oL -eL python3 -u -X faulthandler batch_feature_extraction.py "${TASK_ID}"
else
    echo "=== $(date '+%F %T') Step 1: Feature Extraction 생략 ==="
fi

echo "=== $(date '+%F %T') Step 2: Train + Test Eval (task 62, job ${JOB_ID}) ==="
stdbuf -oL -eL python3 -u -X faulthandler train_seldnet.py "${TASK_ID}" "${JOB_ID}"

if [[ "${RUN_SCORE}" == "1" ]]; then
    echo "=== $(date '+%F %T') Step 3: Official Scoring (cls_compute_seld_results) ==="
    stdbuf -oL -eL python3 -u -X faulthandler cls_compute_seld_results.py "${TASK_ID}" "${JOB_ID}" || true
fi

if [[ "${RUN_TEST_ONLY}" == "1" ]]; then
    echo "=== $(date '+%F %T') Step 4: Test-Only Eval (eval_test_only) ==="
    stdbuf -oL -eL python3 -u -X faulthandler eval_test_only.py "${TASK_ID}" "${JOB_ID}" || true
fi

LATEST_RESULT_DIR="$(grep -E 'Dumping recording-wise test results in:' "${LOG_FILE}" | tail -n1 | sed 's/.*in: //')"
if [[ -z "${LATEST_RESULT_DIR}" ]]; then
    LATEST_RESULT_DIR="$(grep -E 'Dumping recording-wise val results in:' "${LOG_FILE}" | tail -n1 | sed 's/.*in: //')"
fi

{
    echo "=== Task62-v2 요약 ==="
    echo "완료시각: $(date '+%F %T')"
    echo "로그: ${LOG_FILE}"
    echo "결과폴더: ${LATEST_RESULT_DIR:-N/A}"
    echo
    echo "[최종 지표]"
    grep -E "SELD score \\(early stopping metric\\)|SED metrics: F-score|DOA metrics: Angular error|Distance metrics:|Relative Distance metrics:" "${LOG_FILE}" | tail -n 5 || true
    echo
    echo "[모델 파일 후보]"
    ls -1t models_audio/*"${JOB_ID}"*_model.h5 2>/dev/null | head -n 3 || true
} | tee "${SUMMARY_FILE}"

echo "=== $(date '+%F %T') 완료 ==="
echo "SUMMARY_FILE=${SUMMARY_FILE}"
