# 4:30 Physical/Offline SELD 실험 Handoff

업데이트 날짜: **2026-05-10**

이 문서는 `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/4:30/` 녹음 파일이 만들어진 이후 진행한 physical/offline SELD 실험을 팀원과 다른 AI가 바로 이해할 수 있게 정리한 문서입니다.

## 0. 한 줄 결론

4:30 real FOA 녹음본으로 만든 physical/offline line에서는 **FOA yaw/orientation control headroom이 실제로 존재**했고, 현재 가장 실용적인 입력제어 후보는 **Task913 `topk_probe_k4`**입니다. 다만 false correction이 신경 쓰이는 장면에서는 **Task915 manual guard**를 safety mode로 함께 보고하는 것이 맞습니다.

현재 해석:

- **Performance mode:** `task913 topk_probe_k4`
- **Safety mode:** `task915 manual_prediction_guard`
- Synthetic overlap/moving 결과는 보조 evidence이고, 최종 논문용 주장은 실제 새 overlap/moving recording split에서 paired eval이 필요합니다.

## 1. 4:30 데이터셋이 무엇인가

원본 위치:

- `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/4:30/`

주요 manifest:

- Static single train/eval manifest:
  - `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/metadata/430_physical_experiment/static_single_train_manifest.csv`
- Full eval scene manifest:
  - `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/metadata/430_physical_experiment/eval_scene_manifest.csv`

파일 규칙:

- `1` = male speech
- `2` = bell
- `3` = knock
- 예: `1--30-1`은 male speech, -30도, take 1
- 예: `-30-1,3`은 -30도에서 male speech와 knock overlap
- 예: `1-(120->-30)`은 male speech moving-like recording

데이터 구성:

- Static single: 103 files
- Static overlap: 6 files
- Moving single: 3 files
- 실제 모델/selector 검증은 static single을 중심으로 시작했고, 이후 synthetic overlap/moving stress set을 만들어 확장했습니다.

중요한 전제:

- Sennheiser AMBEO/FOA 계열의 real 4-channel FOA 녹음을 사용했습니다.
- 원본 FOA는 WXYZ/ambix channel convention을 맞춰 처리합니다.
- Metadata는 DCASE 스타일 frame-level CSV로 만들었습니다.
- 전체 파일이 active event가 아니라, RMS 기반으로 소리가 큰 active 구간만 label로 사용했습니다.

## 2. 왜 이 실험을 했나

초기 real FOA drop-in inference에서는 기존 DCASE pretrained SELD 모델이 우리 방/마이크/소리 분포에서 DOA를 안정적으로 맞추지 못했습니다.

그래서 방향을 바꿨다:

- 기존 L3가 physical 환경에서 바로 잘 되는지 보는 것보다,
- 우리 controlled physical FOA 데이터에서 local SED/DOA evaluator를 만들고,
- 그 위에서 FOA yaw/orientation control이 실제로 headroom을 만드는지 검증했습니다.

즉 이 physical/offline line의 질문은:

> 실제 FOA 녹음에서도 yaw/orientation을 바꾸면 SELD/DOA 품질이 달라지는가? 그리고 learned L2 selector가 fixed yaw0/heuristic보다 나은 선택을 할 수 있는가?

## 3. 전체 실험 흐름

### Step A. 4:30 데이터 정리

관련 파일:

- `prepare_today_430_experiment.py`

한 일:

- 4:30 녹음 파일명을 파싱했습니다.
- class/angle/take/scene type을 manifest로 만들었습니다.
- 소리가 큰 active frame만 metadata로 만들었습니다.
- DCASE-style metadata CSV를 생성했습니다.

결과:

- 학습/평가 가능한 physical local dataset이 생겼습니다.
- 단, overlap/moving 파일은 수가 적어서 최종 검증용으로는 부족했습니다.

### Step B. Two-stage local SELD evaluator 정리

핵심 방향:

- 한 번에 end-to-end SELD를 새로 크게 학습하지 않고,
- `SED gate`와 `DOA regressor`를 나눠서 local physical evaluator를 만들었습니다.

관련 task:

- `task906`: physical multi-class DOA regressor
- `task907`: SED gate 보강

핵심 결과:

- `task907` 이후 SED macro active F1은 약 **0.895**까지 회복됐습니다.
- 이 시점부터 “소리가 있는지/어떤 class인지”는 꽤 안정적이고, 남은 병목은 yaw별 DOA/control 품질 쪽으로 이동했습니다.

### Step C. Task909 yaw-augmented evaluator

관련 파일:

- `run_430_yaw_augmented_evaluator_pipeline.sh`
- `run_430_yaw_control_eval.py`

문제:

- 초기 evaluator는 digital yaw replay를 걸면 SED/DOA가 흔들려서 control headroom이 작아 보였습니다.
- 즉 “yaw control이 의미 없다”가 아니라, evaluator가 yaw replay 분포를 못 버티는 문제가 컸습니다.

해결:

- yaw-augmented evaluator를 만들었습니다.
- 여러 yaw candidate에 대해 digital replay를 적용하고, 같은 frozen/local evaluator로 비교했습니다.

Task909 주요 수치:

- DOA mean oracle MAE 약 **19.73**
- median 약 **6.44**
- within-10 약 **0.639**
- yaw0 loss **27.24**
- hindsight oracle loss **21.97**
- oracle gain **+5.26**
- simple heuristic gain **+2.32**
- oracle improved rate **94.9%**

해석:

- Physical FOA에서도 yaw/orientation control headroom은 있습니다.
- 단순 yaw0 고정이 항상 최선은 아닙니다.
- 하지만 oracle은 hindsight upper bound이므로 실제 selector가 필요합니다.

### Step D. Task910 learned conservative yaw selector

관련 파일:

- `train_task910_conservative_yaw_selector.py`
- `run_task910_conservative_yaw_selector.sh`

아이디어:

- Task909 yaw sweep table을 state-action table처럼 보고,
- 각 file에서 어떤 yaw를 고를지 ridge scorer로 학습했습니다.
- take-level holdout을 유지했습니다.

결과:

- mean loss **24.67**
- gain vs yaw0 **+2.56**
- gain vs heuristic **+0.24**
- gain vs train-selected fixed yaw 약 **+0.92**
- oracle gap **2.70**
- intervention rate **82.8%**
- false correction rate **20.2%**

해석:

- 첫 learned L2 yaw selector가 yaw0와 heuristic을 모두 이겼습니다.
- 하지만 intervention rate가 높고 `-90` 선택이 많아서 shortcut risk와 false correction 문제가 남았습니다.

### Step E. Task911 false-correction guard

관련 파일:

- `train_task911_false_correction_guard.py`
- `run_task911_false_correction_guard.sh`

목표:

- Task910의 false correction을 줄이는 것.

결과:

- Balanced guard:
  - mean loss **24.70**
  - gain vs yaw0 **+2.53**
  - gain vs heuristic **+0.21**
  - false correction **18.2%**
- Conservative guard:
  - false correction **5.1%**
  - 하지만 mean loss **25.43**으로 heuristic보다 나쁩니다

해석:

- false correction을 줄이는 방향 자체는 맞습니다.
- 하지만 file-level summary feature만으로는 gain 유지와 false 감소를 동시에 크게 달성하기 어렵습니다.

### Step F. Task912 frame-feature selector

관련 파일:

- `train_task912_frame_feature_selector.py`
- `run_task912_frame_feature_selector.sh`

아이디어:

- file-level 평균 feature만 보지 말고,
- 각 yaw 후보를 실제로 probe한 뒤,
- 그 yaw에서의 SED confidence, azimuth dispersion, active segment count 같은 frame-level diagnostics를 selector input으로 사용합니다.

결과:

- yaw0-only frame scorer:
  - mean loss **24.83**
  - false correction **25.3%**
  - Task910보다 나쁩니다
- candidate-frame scorer:
  - mean loss **23.70**
  - gain vs yaw0 **+3.53**
  - gain vs heuristic **+1.21**
  - false correction **13.1%**

해석:

- 필요한 신호는 yaw0만 봐서는 부족합니다.
- 각 candidate yaw를 probe했을 때 나오는 frame-level prediction quality 안에 selector signal이 있습니다.
- 다만 full candidate probe는 yaw 7개를 모두 inference해야 하므로 offline/probe-all-yaws 방식입니다.

### Step G. Task913 top-k candidate probe selector

관련 파일:

- `train_task913_topk_probe_selector.py`
- `run_task913_topk_probe_selector.sh`

목표:

- Task912 full-probe cost를 줄이는 것.
- yaw 7개 전부를 probe하지 않고, cheap proposal로 만든 top-k 후보만 probe합니다.

결과:

- k=2:
  - mean loss **24.60**
  - gain vs heuristic **+0.31**
  - false correction **15.2%**
- k=3:
  - mean loss **24.13**
  - gain vs heuristic **+0.79**
  - false correction **16.2%**
- k=4:
  - mean loss **23.76**
  - gain vs heuristic **+1.15**
  - false correction **14.1%**
- k=7/full:
  - mean loss **23.70**
  - gain vs heuristic **+1.21**
  - false correction **13.1%**

해석:

- k=4가 full k=7과 거의 같은 성능을 냈습니다.
- full Task912와 k=4의 mean loss 차이는 약 **0.06**밖에 나지 않았습니다.
- 따라서 practical physical L2 selector는 **Task913 `topk_probe_k4`**로 보는 것이 맞습니다.

## 4. Synthetic overlap/moving stress test

실제 overlap/moving 녹음 수가 적어서, 기존 real static-single FOA 녹음을 조합해 synthetic stress set을 만들었습니다.

중요:

- Synthetic set은 논문용 최종 물리 녹음을 완전히 대체하지 않습니다.
- 하지만 static-single 밖에서 selector가 어떻게 무너지는지 빠르게 보는 stress test로는 유용합니다.

### Task914A synthetic stress set

관련 파일:

- `prepare_task914_synthetic_mixtures.py`
- `run_task914_synthetic_mixtures.sh`
- `run_task914_synthetic_stress_eval.sh`

생성 데이터:

- `static_overlap` 18 files
- `moving_single` 9 files

경로:

- audio:
  - `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/inputs/task914_synthetic_mixtures/`
- manifest:
  - `/home/hdavidkim/Audio/ATI_Online_EXP/today_offline_20260429/metadata/task914_synthetic_mixtures/synthetic_eval_manifest.csv`

Yaw sweep 결과:

- yaw0 loss **57.12**
- oracle loss **53.99**
- oracle gain **+3.13**
- heuristic loss **57.41**
- heuristic gain **-0.29**

해석:

- Task914 synthetic set은 확실히 어렵습니다.
- oracle headroom은 있지만, simple heuristic은 평균적으로 오히려 악화됐습니다.

### Task914B Task913 k4 on synthetic stress

관련 파일:

- `eval_task914_static_task913_k4.py`
- `run_task914_static_task913_k4.sh`

평가 방식:

- Synthetic set으로 새로 튜닝하지 않았습니다.
- Static-single에서 학습/선택한 Task913 k4 fold config를 그대로 synthetic set에 외부 테스트처럼 적용했습니다.

결과:

- overall mean loss **57.17**
- gain vs yaw0 **-0.05**
- gain vs heuristic **+0.24**
- false correction **25.9%**
- `static_overlap`:
  - gain vs yaw0 **+0.35**
  - gain vs heuristic **+0.30**
  - false correction **16.7%**
- `moving_single`:
  - gain vs yaw0 **-0.86**
  - gain vs heuristic **+0.13**
  - false correction **44.4%**

해석:

- Task913 k4는 overlap에서는 약하게 버팁니다.
- 하지만 moving-like scene에서는 false correction이 크게 증가합니다.

### Task915 conservative guard

관련 파일:

- `eval_task915_synthetic_guard.py`
- `run_task915_synthetic_guard.sh`

아이디어:

- Task913 k4가 고른 non-zero yaw를 다른 yaw로 바꾸지는 않습니다.
- 위험해 보이는 intervention만 yaw0로 veto합니다.
- 즉 aggressive correction이 아니라 hold-only sparse guard입니다.

Manual prediction-only guard 결과:

- mean loss **56.44**
- gain vs yaw0 **+0.68**
- gain vs heuristic **+0.98**
- false correction **7.4%**
- `static_overlap`:
  - gain vs yaw0 **+0.93**
  - gain vs heuristic **+0.87**
  - false correction **11.1%**
- `moving_single`:
  - gain vs yaw0 **+0.19**
  - gain vs heuristic **+1.18**
  - false correction **0.0%**

해석:

- Task914 split에서는 Task915 manual guard가 winner였습니다.
- aggressive yaw 선택보다 위험한 correction을 veto하는 sparse correction 철학이 맞아 보였습니다.
- 단, 이 rule은 Task914 diagnostics를 보고 만든 manual threshold라 과적합 여부를 확인해야 했습니다.

### Task916 second synthetic external split

관련 파일:

- `prepare_task916_synthetic_split.py`
- `run_task916_external_validation.sh`
- `summarize_task916_external_validation.py`

목표:

- Task914와 다른 angle/onset/gain recipe로 second synthetic split을 만들고,
- Task913 k4와 Task915 guard를 다시 외부검정합니다.

생성 데이터:

- `static_overlap` 18 files
- `moving_single` 9 files

Yaw sweep:

- yaw0 loss **56.13**
- heuristic loss **54.93**
- oracle loss **51.47**
- oracle gain **+4.65**

Task913 k4 external:

- mean loss **54.74**
- gain vs yaw0 **+1.38**
- gain vs heuristic **+0.19**
- false correction **22.2%**
- paired bootstrap CI for gain vs yaw0:
  - 약 **[+0.13, +2.81]**

Task915 manual guard external:

- mean loss **55.08**
- gain vs yaw0 **+1.05**
- gain vs heuristic **-0.14**
- false correction **7.4%**
- paired bootstrap CI for gain vs yaw0:
  - 약 **[-0.01, +2.34]**

Take-tuned guard external:

- mean loss **54.75**
- gain vs yaw0 **+1.38**
- gain vs heuristic **+0.19**
- false correction **18.5%**

해석:

- Second split에서는 Task913 k4 자체가 잘 버텼습니다.
- Task915 manual guard는 false correction을 줄였지만 helpful intervention도 많이 막아서 평균 성능은 Task913보다 낮았습니다.
- 따라서 Task915는 universal winner가 아니라 safety operating point로 봐야 합니다.

## 5. 현재 최종 standing

### 가장 중요한 결론

- 4:30 physical/offline line에서 **orientation control headroom은 실제로 존재**합니다.
- yaw-augmented evaluator를 쓰면 digital yaw replay에서도 SED/DOA가 버티고, yaw 선택에 따라 성능 차이가 납니다.
- learned selector가 heuristic을 넘을 수 있습니다.
- 가장 실용적인 selector는 **Task913 `topk_probe_k4`**입니다.
- false correction을 줄이고 싶으면 **Task915 manual guard**를 safety mode로 함께 제시할 수 있습니다.

### 추천 보고 방식

두 operating point로 정리:

- **Performance mode:** Task913 `topk_probe_k4`
  - 평균 성능이 더 좋습니다
  - second synthetic split에서 yaw0 대비 유의미한 gain
- **Safety mode:** Task915 `manual_prediction_guard`
  - false correction을 크게 줄입니다
  - 하지만 평균 성능을 조금 희생할 수 있습니다

### 성공한 것

- Real physical FOA 녹음 기반 local SED/DOA evaluator 구축
- yaw-augmented evaluator로 orientation control headroom 회복
- learned yaw selector가 yaw0/heuristic보다 나아질 수 있음을 확인
- full candidate probe 없이 k=4 후보 probe만으로 거의 full-probe 성능에 접근
- synthetic overlap/moving stress test 생성
- false correction을 줄이는 hold-only guard 가능성 확인

### 실패하거나 조심해야 할 것

- 초기 pretrained/DCASE drop-in inference는 우리 환경에서 DOA가 안정적이지 않았습니다.
- yaw0-only frame feature는 Task910보다 나빴습니다.
- direct aggressive correction은 moving-like scene에서 false correction이 커질 수 있습니다.
- Task915 manual guard는 Task914 split에서는 좋았지만 Task916 split에서는 performance winner가 아니었습니다.
- Synthetic split은 실제 새 녹음을 대체하지 않습니다.

## 6. 재현 명령어

작업 디렉토리:

```bash
cd /home/hdavidkim/Audio/ATI_Online_EXP
```

4:30 metadata 준비:

```bash
/home/hdavidkim/miniconda3/envs/seld/bin/python prepare_today_430_experiment.py
```

Yaw-augmented evaluator:

```bash
bash run_430_yaw_augmented_evaluator_pipeline.sh
```

Yaw control eval:

```bash
/home/hdavidkim/miniconda3/envs/seld/bin/python run_430_yaw_control_eval.py
```

Task910:

```bash
bash run_task910_conservative_yaw_selector.sh
```

Task911:

```bash
bash run_task911_false_correction_guard.sh
```

Task912:

```bash
bash run_task912_frame_feature_selector.sh --rebuild-frame-features
```

Task913:

```bash
bash run_task913_topk_probe_selector.sh
```

Task914 synthetic stress:

```bash
bash run_task914_synthetic_mixtures.sh
bash run_task914_synthetic_stress_eval.sh
bash run_task914_static_task913_k4.sh
```

Task915 guard:

```bash
bash run_task915_synthetic_guard.sh
```

Task916 external synthetic validation:

```bash
bash run_task916_external_validation.sh
```

## 7. 주요 output 위치

Task909:

- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_909/430_yaw_augmented_control_eval/yaw_control_summary.json`

Task913:

- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_913/topk_probe_selector/task913_summary.json`
- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_913/topk_probe_selector/task913_file_predictions.csv`

Task914:

- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_914/synthetic_mixture_yaw_eval/yaw_control_summary.json`
- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_914/static_task913_k4_on_synthetic/task914_static_task913_k4_summary.json`

Task915:

- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_915/synthetic_guard/task915_summary.json`
- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_915/synthetic_guard/task915_file_predictions.csv`

Task916:

- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_916/external_validation_report/TASK916_EXTERNAL_VALIDATION_REPORT.md`
- `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_916/external_validation_report/task916_external_validation_summary.json`

Handoff artifact copies:

- `/home/hdavidkim/ATI-SELD-handoff/artifacts/summaries/physical/`

## 8. 다음 팀원이 해야 할 일

우선순위 1:

- 실제 새 overlap/moving 녹음을 추가합니다.
- Task913 k4와 Task915 guard를 둘 다 외부 테스트로 적용합니다.
- Synthetic-only 결과는 보조 evidence로 두고, 실제 녹음 paired comparison을 최종 주장에 사용합니다.

우선순위 2:

- 실제 녹음에서 scene type별로 bootstrap CI를 뽑습니다.
- 특히 `moving_single`에서 false correction이 얼마나 줄어드는지 확인합니다.

우선순위 3:

- 논문/보고서에서는 아래 식으로 정리합니다.

권장 문장:

> In the controlled physical FOA setting, yaw/orientation control produced clear oracle headroom. A top-k candidate probe selector recovered part of this headroom with only four probed yaw candidates. A conservative hold-only guard reduced false corrections, giving a safety-oriented operating point.

한국어 버전:

> 통제된 실제 FOA 녹음 환경에서 yaw/orientation control은 명확한 oracle headroom을 만들었습니다. `topk_probe_k4` selector는 4개의 후보 yaw만 probe하면서도 이 headroom 일부를 회수했고, hold-only guard는 false correction을 줄이는 safety operating point를 제공했습니다.
