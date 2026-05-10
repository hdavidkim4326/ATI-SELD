# 4:30 Physical/Offline Bundle

이 폴더는 `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/4:30/` 녹음 이후 진행한 physical/offline SELD 실험을 이어가기 위한 **가벼운 handoff bundle**입니다.

핵심 해석과 전체 실험 흐름은 [docs/OFFLINE_430_EXPERIMENT_HANDOFF.md](../docs/OFFLINE_430_EXPERIMENT_HANDOFF.md)를 먼저 보면 됩니다.

## 포함한 것

- `metadata/430_physical_experiment/`: 4:30 real FOA 녹음의 static/overlap/moving manifest와 DCASE-style metadata CSV
- `metadata/task914_synthetic_mixtures/`: 첫 synthetic overlap/moving stress split metadata
- `metadata/task916_synthetic_mixtures/`: 두 번째 synthetic external validation split metadata
- `support/seld_feat_label/foa_wts`: feature normalization에 쓰던 작은 weight 파일
- root-level scripts: `prepare_today_430_experiment.py`, `run_430_yaw_control_eval.py`, `train_task910...`, `train_task913...`, `prepare_task914...`, `run_task916...` 등
- `artifacts/summaries/physical/`: task907, task909, task910, task911, task912, task913, task914, task915, task916 결과 요약

## 일부러 제외한 것

- raw 4:30 WAV: 약 `676M`
- Task914 synthetic WAV: 약 `231M`
- Task916 synthetic WAV: 약 `230M`
- feature cache `.npy`
- model checkpoint `.pt`, `.pth`, `.h5`
- training/eval 전체 결과 디렉터리

GitHub에는 코드, manifest, 작은 summary만 올리고 raw audio와 checkpoint는 별도 저장소나 서버 경로로 공유하는 게 안전합니다.

## 원본 raw audio 위치

현재 서버 기준 원본 위치:

```bash
/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/4:30/
/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/task914_synthetic_mixtures/
/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/task916_synthetic_mixtures/
```

새 머신에서 재현하려면 raw audio를 아래처럼 같은 상대 구조로 복원하는 것이 가장 덜 헷갈립니다.

```bash
cd /path/to/ATI-SELD-handoff
mkdir -p today_offline_20260429/inputs
mkdir -p today_offline_20260429/metadata

cp -a offline_430/metadata/430_physical_experiment today_offline_20260429/metadata/
cp -a offline_430/metadata/task914_synthetic_mixtures today_offline_20260429/metadata/
cp -a offline_430/metadata/task916_synthetic_mixtures today_offline_20260429/metadata/

mkdir -p physical_seld_results_cache_adaptive/seld_feat_label
cp offline_430/support/seld_feat_label/foa_wts physical_seld_results_cache_adaptive/seld_feat_label/foa_wts
```

raw WAV는 별도로 복사해야 합니다.

```bash
rsync -av /source/4:30/ today_offline_20260429/inputs/4:30/
```

## 주요 실행 순서

4:30 metadata 재생성:

```bash
python prepare_today_430_experiment.py
```

Yaw-augmented evaluator와 control table:

```bash
bash run_430_yaw_augmented_evaluator_pipeline.sh
python run_430_yaw_control_eval.py
```

현재 추천 selector:

```bash
bash run_task913_topk_probe_selector.sh
```

Synthetic stress와 external validation:

```bash
bash run_task914_synthetic_mixtures.sh
bash run_task914_synthetic_stress_eval.sh
bash run_task914_static_task913_k4.sh
bash run_task915_synthetic_guard.sh
bash run_task916_external_validation.sh
```

## 현재 결론

현재 physical/offline line의 practical standing은 다음과 같습니다.

- Performance mode: `task913 topk_probe_k4`
- Safety mode: `task915 manual_prediction_guard`
- 최종 논문용 강한 주장은 synthetic split만으로 하지 말고, 실제 새 overlap/moving recording split에서 paired eval을 다시 해야 합니다.
