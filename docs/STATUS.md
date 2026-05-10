# 현재 상태

업데이트 날짜: **2026-05-10**

## 한눈에 보는 결론

- 현재 가장 실용적인 방향은 **selector-posterior L2**입니다
- learned gate control은 지금 시점에서는 메인라인으로 보기 어렵습니다
- 현재 메인라인은 **`task45`**
  - `task851` selector posterior를 soft / top-k yaw prior로 사용합니다
- strong-teacher build 에러를 고친 뒤 `task45` full-dev run은 끝까지 완주했고, 최종 결과는:
  - **SELD 0.50**
  - **F-score 16.0**
  - **Angular error 38.1**
  - **Distance error 0.74**
  - **Relative distance error 0.35**

즉, 이 라인은 지금 당장 다음 실험의 기준선으로 삼을 수 있는 정도까지는 올라와 있습니다.

## 계열별 best 결과

### Selector / gate 계열

- `task851 selector-only distill v2`
  - smallval `SELD = 0.6848`
  - 850번대 student 결과 중 가장 좋습니다
- `task852 gate-only distill`
  - smallval `SELD = 0.7253`
  - gate는 더 자주 열렸지만 실제 update 품질이 나빴습니다
- `task853 no-regret gate`
  - smallval `SELD = 0.7396`
  - 결국 다시 보수적인 hold 쪽으로 수렴했습니다

### Dual teacher 계열

- `task850 dual oracle teacher v1`
  - smallval `SELD = 0.6787`
  - strong-teacher schedule보다는 좋았지만 최종 해법 수준은 아닙니다
- 이후 dual-teacher v2 / v3
  - ceiling을 더 올리지 못했습니다

### Full-dev 메인라인

- `task45` soft/top-k selector posterior L2
  - full-dev `SELD = 0.50`
  - 현재 추천 메인라인

## 지금 믿고 있는 것

### 현재 맞다고 보는 판단

- 첫 번째 큰 병목은 **selector**였습니다
- selector distillation은 “trajectory 몇 개”가 아니라 **state-table dataset**으로 바꾼 뒤 크게 좋아졌습니다
- selector posterior를 **soft prior**로 쓰는 방식이, hard control policy를 억지로 학습시키는 것보다 훨씬 안정적입니다

### 틀렸다고 보는 것

- learned gate policy는 반복적으로
  - hold-collapse,
  - 혹은 손해 update 증가
  로 망했습니다
- proposal quality가 확 좋아지지 않는 한, gate line에 큰 시간을 다시 넣는 건 ROI가 낮아 보입니다

## Physical track

physical DOA line은 selector/L2 메인라인과 완전히 같은 이야기는 아니지만, 여전히 병행 가치가 있습니다.

4:30 녹음본 이후 physical/offline 실험만 따로 이어받아야 하면 먼저 아래 문서를 보면 됩니다.

- `docs/OFFLINE_430_EXPERIMENT_HANDOFF.md`

포함한 summary:

- `task904` leave-one-take-out
- `task905` leave-one-take-out
- `task906` / `task907` 4:30 physical multi-class two-stage evaluator
- `task909` yaw-augmented physical evaluator + yaw-control sanity eval
- `task910` conservative learned yaw selector

요약 수치:

- `task904` aggregate mean oracle MAE 약 **3.38**
- `task905` aggregate mean oracle MAE 약 **3.71**
- `task907` 4:30 SED gate mean macro active F1 약 **0.895**
- `task909` yaw-augmented DOA mean oracle MAE 약 **19.73**, median 약 **6.44**, within-10 약 **0.639**
- `task909` yaw control eval:
  - yaw0 loss **27.24**
  - hindsight oracle loss **21.97**
  - oracle gain **+5.26**
  - simple heuristic gain **+2.32**
  - oracle improved rate **94.9%**
- `task910` learned ridge scorer:
  - mean loss **24.67**
  - gain vs yaw0 **+2.56**
  - gain vs heuristic **+0.24**
  - gain vs train-selected fixed yaw 약 **+0.92**
  - oracle gap **2.70**
  - intervention rate **82.8%**
  - false correction rate **20.2%**
- `task911` false-correction guard:
  - balanced guard mean loss **24.70**
  - balanced gain vs yaw0 **+2.53**
  - balanced gain vs heuristic **+0.21**
  - balanced false correction rate **18.2%**
  - conservative guard false correction rate **5.1%**, but mean loss **25.43**
- `task912` frame-feature selector:
  - yaw0-only frame scorer mean loss **24.83**, false correction **25.3%**
  - candidate-frame scorer mean loss **23.70**
  - candidate-frame gain vs yaw0 **+3.53**
  - candidate-frame gain vs heuristic **+1.21**
  - candidate-frame false correction rate **13.1%**
- `task913` top-k candidate probe selector:
  - k=2 mean loss **24.60**, gain vs heuristic **+0.31**, false correction **15.2%**
  - k=3 mean loss **24.13**, gain vs heuristic **+0.79**, false correction **16.2%**
  - k=4 mean loss **23.76**, gain vs heuristic **+1.15**, false correction **14.1%**
  - k=7/full mean loss **23.70**, gain vs heuristic **+1.21**, false correction **13.1%**
- `task914A` synthetic stress eval set:
  - 기존 real static-single FOA 파일만 사용해 `static_overlap` 18개, `moving_single` 9개를 인공 합성했습니다
  - manifest: `Audio/ATI_Online_EXP/today_offline_20260429/metadata/task914_synthetic_mixtures/synthetic_eval_manifest.csv`
  - audio: `Audio/ATI_Online_EXP/today_offline_20260429/inputs/task914_synthetic_mixtures/`
  - 아직 train set이 아니라 `usable_for_l2_eval=1`, `usable_for_doa_training=0`인 stress/eval set으로 봐야 합니다
  - Task909 evaluator yaw sweep 결과: yaw0 loss **57.12**, oracle loss **53.99**, oracle gain **+3.13**, heuristic loss **57.41**
  - scenario breakdown: `static_overlap` oracle gain **+3.76**, `moving_single` oracle gain **+1.89**
- `task914B` Task913 k=4 synthetic stress check:
  - static-single에서 학습/선택한 Task913 k=4 fold config를 synthetic set에 외부 테스트처럼 적용
  - overall: mean loss **57.17**, gain vs yaw0 **-0.05**, gain vs heuristic **+0.24**, false correction **25.9%**
  - `static_overlap`: gain vs yaw0 **+0.35**, gain vs heuristic **+0.30**, false correction **16.7%**
  - `moving_single`: gain vs yaw0 **-0.86**, gain vs heuristic **+0.13**, false correction **44.4%**
  - 결론: k4는 overlap에서는 약하게 버티지만, moving-like scene에서는 아직 안정적이지 않습니다
- `task915` synthetic conservative guard:
  - Task913 k4가 고른 non-zero yaw를 다른 yaw로 바꾸지 않고, 위험할 때만 yaw0로 veto하는 guard
  - manual prediction-only guard: mean loss **56.44**, gain vs yaw0 **+0.68**, gain vs heuristic **+0.98**, false correction **7.4%**
  - `static_overlap`: gain vs yaw0 **+0.93**, gain vs heuristic **+0.87**, false correction **11.1%**
  - `moving_single`: gain vs yaw0 **+0.19**, gain vs heuristic **+1.18**, false correction **0.0%**
  - take-tuned threshold guard는 mean loss **57.41**로 약해서 아직 practical winner가 아닙니다
  - 현재 synthetic stress winner는 `task915 manual_prediction_guard`
- `task916` second synthetic external split:
  - Task914와 다른 angle/onset/gain recipe로 새 synthetic split 생성: `static_overlap` 18개, `moving_single` 9개
  - yaw sweep: yaw0 loss **56.13**, heuristic loss **54.93**, oracle loss **51.47**, oracle gain **+4.65**
  - static Task913 k4 external: mean loss **54.74**, gain vs yaw0 **+1.38**, gain vs heuristic **+0.19**, false correction **22.2%**
  - Task915 manual guard external: mean loss **55.08**, gain vs yaw0 **+1.05**, gain vs heuristic **-0.14**, false correction **7.4%**
  - take-tuned guard external: mean loss **54.75**, gain vs yaw0 **+1.38**, gain vs heuristic **+0.19**, false correction **18.5%**
  - paired bootstrap CI for Task913 k4 gain vs yaw0: **+1.38**, 95% CI approx **[+0.13, +2.81]**
  - paired bootstrap CI for Task915 manual gain vs yaw0: **+1.05**, 95% CI approx **[-0.01, +2.34]**
  - 결론: second split에서는 Task913 k4 자체가 더 잘 버텼습니다. Task915 manual guard는 false correction은 줄이지만 helpful intervention도 많이 막아 평균 성능 winner는 아닙니다

관련 파일은 `artifacts/summaries/physical/` 아래에 복사해뒀습니다.

해석:

- 이전 physical evaluator에서는 digital yaw replay를 걸면 SED가 무너져서 control headroom이 거의 없어 보였습니다
- `task909`에서 yaw-augmented evaluator를 만들자, SED 안정성과 DOA 추정이 회복됐고 yaw control oracle headroom도 다시 보였습니다
- `task910`은 yaw0 / heuristic / train-selected fixed yaw를 모두 조금씩 이긴 첫 learned selector입니다
- 다만 gain이 작고 `-90` 선택이 많아서 shortcut risk는 아직 남아 있습니다
- `task911`은 train-fold-mined veto rule로 false correction을 줄일 수 있음을 확인했지만, 성능을 크게 유지하는 balanced 버전의 개선 폭은 아직 작습니다
- `task912`에서 yaw0-only frame feature는 개선되지 않았지만, 모든 yaw 후보를 probe한 candidate-frame scorer는 Task910/Task911을 명확히 넘었습니다
- `task913`에서 k=4 probe가 full k=7 probe와 거의 같은 성능을 냈습니다
- `task914A`에서 실제 추가 녹음 없이도 overlap/moving-like stress set을 만들었고, yaw sweep 결과 oracle headroom은 있지만 simple heuristic은 평균적으로 악화됐음을 확인했습니다
- Task913 k=4를 실제로 적용한 결과, heuristic보다는 약간 낫지만 yaw0 대비 전체 이득은 거의 없고 moving scene false correction이 커졌습니다
- `task915` manual guard는 이 문제를 상당히 줄였고, synthetic stress 전체에서 yaw0/heuristic을 모두 이겼습니다
- `task916` second split에서는 Task913 k4가 yaw0를 유의미하게 이기고, Task915 manual guard는 safety 모드로 false correction을 낮추는 대신 평균 성능을 조금 희생했습니다
- 따라서 현재 standing은 **performance mode = Task913 k4**, **safety mode = Task915 manual guard**로 보는 것이 가장 정확합니다
- 따라서 physical branch의 다음 단계는 **k=4 top-k probe selector를 현재 practical L2 기준선으로 두고, synthetic overlap/moving eval에서 일반화 검정하는 것**입니다

## 지금 바로 시작하는 경우

다음 팀원이 오늘 바로 이어받는다면:

1. `task45`부터 시작하고
2. `task851`을 selector reference line으로 같이 보고
3. gate 계열은 일단 archive / secondary branch로 취급하는 것을 권장합니다
4. physical/offline 쪽은 `task913 topk_probe_k4`를 practical 기준선으로 두고, overlap/moving scene 또는 새 recording eval로 일반화 확인부터 시작합니다
