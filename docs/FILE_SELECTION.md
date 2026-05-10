# 파일 선정 기준

이 문서는 handoff repo에 **무엇을 왜 복사했는지**를 기록합니다.

## 기본 원칙

이 repo는 **논문 공개용 최소본보다 넓고**, **작업 서버 전체보다는 훨씬 가볍게** 유지하는 것을 목표로 했습니다.

넣은 것:

- 연구 흐름을 이해하고 이어갈 때 필요한 코드
- 주요 branch를 다시 실행하거나 읽어볼 수 있는 스크립트
- subset manifest와 작은 support 디렉터리
- 핵심 실험의 compact summary artifact

뺀 것:

- 대용량 결과물
- 모델 weight
- simulator dump
- cache array
- 로그 / 임시 산출물

## 포함한 코드 범위

### 공통 프레임워크

- `SELD_evaluation_metrics.py`
- `ati_infer.py`
- `batch_feature_extraction.py`
- `cls_*.py`
- `parameters.py`
- `seldnet_model.py`
- `train_seldnet.py`

### 600번대

- root-level `task6*.py`
- root-level `run_task6*.sh`
- root-level `train_task6*.sh`
- root-level `build_task6*.sh`
- `eval_task6*.py`
- `eval_task6*.sh`

### 700번대

- root-level `task7*.py`
- root-level `run_task7*.sh`
- root-level `train_task7*.sh`
- root-level `build_task7*.sh`

### 800번대 + selector/L2 line

- root-level `task8*.py`
- root-level `task45*.py`
- root-level `task860*.py`
- root-level `run_task8*.sh`
- root-level `train_task8*.sh`
- root-level `build_task8*.sh`
- `evaluate_task8*.py`
- `search_task8*.py`

### Physical 유틸리티

- `physical_*.py`
- `physical_offline/`
- `run_task903_two_stage_dropin.py`
- `train_task903_local_sed_gate.py`
- `train_task903_two_stage_seld.py`
- `train_task906_430_physical_doa_calibrated.py`
- `train_task907_430_sed_gate.py`
- `summarize_task907_430_sed_gate.py`
- `summarize_430_physical_experiment.py`
- `prepare_430_yaw_augmented_dataset.py`
- `run_430_yaw_control_eval.py`
- `run_430_yaw_augmented_evaluator_pipeline.sh`
- `train_task910_conservative_yaw_selector.py`
- `run_task910_conservative_yaw_selector.sh`
- `train_task911_false_correction_guard.py`
- `run_task911_false_correction_guard.sh`
- `train_task912_frame_feature_selector.py`
- `run_task912_frame_feature_selector.sh`
- `train_task913_topk_probe_selector.py`
- `run_task913_topk_probe_selector.sh`
- `prepare_task914_synthetic_mixtures.py`
- `run_task914_synthetic_mixtures.sh`
- `run_task914_synthetic_stress_eval.sh`
- `eval_task914_static_task913_k4.py`
- `run_task914_static_task913_k4.sh`
- `eval_task915_synthetic_guard.py`
- `run_task915_synthetic_guard.sh`
- `prepare_task916_synthetic_split.py`
- `summarize_task916_external_validation.py`
- `run_task916_external_validation.sh`
- `docs/OFFLINE_430_EXPERIMENT_HANDOFF.md`
- `docs/GITHUB_HANDOFF_CHECKLIST.md`

### 작은 support 디렉터리

- `policy_datasets/subsets/`
- `images/`
- `offline_430/metadata/`
- `offline_430/support/seld_feat_label/foa_wts`

## 포함한 summary artifact

`artifacts/summaries/` 아래에 아래 계열을 복사했습니다.

- `task45`
- `task640`
- `task702`
- `task800`
- `task850`
- `task851`
- `task852`
- `task853`
- `physical`

Physical summary에는 최소한 아래 결과를 포함해야 합니다.

- `task904`
- `task905`
- `task907`
- `task909`
- `task910`
- `task911`
- `task912`
- `task913`
- `task914`
- `task915`
- `task916`

## 제외한 대용량 디렉터리

- `results_l2/`
- `results_audio/`
- `teacher_actions/`
- `logs/`
- `analysis_outputs/`
- `tmux_logs/`
- `models_audio/`
- `policy_models/`
- `policy_eval/`

## 현재 snapshot 크기

4:30 physical/offline metadata와 task907-916 summary를 추가한 뒤에도 repo 자체는 약 **25M** 정도입니다. 원본 raw audio와 cache/checkpoint는 수백 MB에서 수십 GB 규모라 별도 보관합니다.
