# 실험 흐름 기록

이 문서는 run-by-run 전체 로그가 아니라, **인수인계에 필요한 연구 흐름과 판단 근거**를 짧게 남긴 문서입니다.

## 600번대: teacher / utility / simulator 기반

주요 역할:

- teacher action을 만들고
- utility 스타일 타깃을 정의하고
- 이후 800번대와 `task45`에서 재사용되는 simulator / reward 맥락을 구축

중요 파일:

- `build_task63_dataset.py`
- `task63_policy.py`
- `task640_model.py`
- `task642_pipeline.py`
- `task644_pipeline.py`
- `task650_pipeline.py`
- `task651_pipeline.py`
- `task653_pipeline.py`
- `task654_pipeline.py`
- `task660_pipeline.py`

핵심 교훈:

- 600번대는 단순한 과거 유산이 아니라, 이후 모든 selector / teacher / simulator 라인의 기반입니다
- 800번대에서 안 된 이유도 “teacher stack이 없어서”가 아니라, **teacher 신호를 student가 배울 수 있는 형태로 못 썼기 때문**인 경우가 많았습니다

## 700번대: 강한 selector / classifier 기준선

주요 역할:

- classifier / selector 스타일 정책
- strong smallval 기준선 제공
- RL / gate 시도 이전의 중요한 비교점

중요 파일:

- `task700_pipeline.py`
- `task701_pipeline.py`
- `task702_pipeline.py`
- `task702_analysis.py`
- `task703_pipeline.py`
- `task703c_pipeline.py`
- `task703d_pipeline.py`

핵심 교훈:

- `task702`는 끝까지 강한 비교선으로 남았습니다
- control policy가 계속 실패하더라도, **좋은 selector 자체는 여전히 유효하다**는 사실을 계속 상기시켜주는 계열입니다

## 800번대: RL / gate / selector 분기 탐색

주요 역할:

- state-dependent yaw control을 직접 시도
- absolute action, random initial yaw, oracle-shaped reward, strong teacher 등을 실험
- 결국 selector와 gate를 분리하는 방향까지 탐색

### `task800`

- 초기 RL/control 라인
- static yaw 혹은 near-static yaw로 반복적으로 collapse
- dense reward를 준다고 해서 useful state-dependent control이 자동으로 생기지는 않는다는 점이 확인됐습니다

### `task850`

- gate + selector 2-head split의 본격적인 시작
- 진단용으로는 가치가 컸지만, 최종 성공 라인은 아닙니다

### `task850 dual teacher`

- 구조화된 teacher가 naive teacher보다 강할 수 있다는 점을 보여줬습니다
- 다만 best는 v1이었고, v2 / v3는 ceiling을 더 올리지는 못했습니다

### `task851 selector-only distillation`

- 850번대 중 가장 좋은 결과
- smallval `SELD = 0.6848`
- 여기서 나온 가장 중요한 해석:
  - 첫 번째 병목은 selector였습니다
  - gate를 같이 얹는 순간 오히려 망가지는 경향이 강했습니다

### `task852` / `task853`

- gate branch를 살리려는 시도
- `task852`: update 빈도는 늘었지만 실제 update 품질이 좋지 않았습니다
- `task853`: no-regret target을 써도 다시 지나치게 보수적인 hold 쪽으로 수렴했습니다

핵심 교훈:

- selector branch는 유지할 가치가 있습니다
- learned gate branch는 반복적으로 underperform했습니다

## `task45`: selector posterior를 L2 prior로 사용

주요 역할:

- learned gate/controller를 계속 밀기보다
- selector posterior를 **soft / top-k L2 prior**로 쓰는 방향으로 전환했습니다

핵심 파일:

- `task860_selector_l2_pipeline.py`

관련 스크립트:

- `build_task45_selector_l2.sh`
- `train_task45.sh`

핵심 결과:

- full-dev `SELD = 0.50`

핵심 교훈:

- 지금까지 나온 것 중 가장 실용적인 연결 방식
- 다만 posterior가 아직 `+60 / +90` 쪽으로 쏠리는 bias가 있어서, 개선 여지는 남아 있습니다

## Physical 904 / 905

이 라인은 `ATI_Audio_Prior` 메인 selector/L2 흐름과 완전히 동일하지는 않지만, downstream continuation 관점에서 같이 보존해야 합니다.

- `task904`: 이전 baseline보다 강한 leave-one-take-out aggregate
- `task905`: calibrated L2 physical DOA line, within-10-degree 성능이 강합니다

복사한 summary 위치:

- `artifacts/summaries/physical/`

## Physical 906 / 907 / 909

4:30 physical dataset을 기준으로 local two-stage SELD evaluator를 다시 정리한 라인입니다.

주요 역할:

- `task906`: physical multi-class DOA regressor
- `task907`: SED gate 보강
- `task909`: digital yaw replay까지 포함한 yaw-augmented evaluator
- `task910`: conservative learned yaw selector
- `task911`: false-correction guard over Task910 selections
- `task912`: frame-feature selector with yaw0-only and candidate-probe variants
- `task913`: top-k candidate-probe selector

핵심 결과:

- `task907` 이후 SED macro active F1은 약 `0.895`까지 회복됐습니다
- `task909` yaw-augmented DOA는 leave-one-take-out 기준 mean oracle MAE 약 `19.73`, median 약 `6.44`, within-10 약 `0.639`
- yaw-control sanity eval에서 yaw0 loss `27.24`, hindsight oracle loss `21.97`, oracle gain `+5.26`
- simple heuristic도 평균 `+2.32` gain을 냈지만, 일부 파일에서는 false correction이 있어 learned selector가 필요합니다
- `task910` ridge scorer는 mean loss `24.67`로 yaw0, heuristic, train-selected fixed yaw를 모두 이겼습니다
- 하지만 intervention rate `82.8%`, false correction rate `20.2%`, `-90` 선택 57/99로 아직 shortcut risk가 큽니다
- `task911` balanced guard는 train-fold-mined veto rule을 Task910 위에 얹어서 mean loss `24.70`, gain vs heuristic `+0.21`, false correction rate `18.2%`를 얻었습니다
- `task911` conservative guard는 false correction rate를 `5.1%`까지 낮췄지만 mean loss가 `25.43`으로 heuristic보다 나빠져 practical winner는 아닙니다
- `task912` yaw0-only frame scorer는 mean loss `24.83`, false correction `25.3%`로 Task910보다 나빴습니다
- `task912` candidate-frame scorer는 mean loss `23.70`, gain vs heuristic `+1.21`, false correction `13.1%`로 Task910/Task911을 명확히 넘었습니다
- `task913`은 candidate probe 수를 줄였고, k=4에서 mean loss `23.76`, gain vs heuristic `+1.15`, false correction `14.1%`를 얻었습니다
- `task914A`는 추가 녹음 없이 기존 real static-single FOA를 합성해 `static_overlap=18`, `moving_single=9` stress/eval 파일을 만들었습니다
- `task914A` yaw sweep에서는 yaw0 loss `57.12`, oracle loss `53.99`, oracle gain `+3.13`, heuristic gain `-0.29`가 나와 synthetic set이 확실히 더 어려운 stress case임을 확인했습니다
- `task914B`에서 static-single Task913 k=4를 synthetic set에 외부 적용했을 때 mean loss `57.17`, gain vs yaw0 `-0.05`, gain vs heuristic `+0.24`, false correction `25.9%`를 얻었습니다
- `task914B` breakdown: overlap은 gain vs yaw0 `+0.35`로 약하게 버티지만, moving-like는 gain vs yaw0 `-0.86`, false correction `44.4%`로 무너졌습니다
- `task915` manual prediction guard는 Task913 k4 위에 hold-only veto를 얹어 mean loss `56.44`, gain vs yaw0 `+0.68`, gain vs heuristic `+0.98`, false correction `7.4%`를 얻었습니다
- `task915` breakdown: overlap gain vs yaw0 `+0.93`, moving gain vs yaw0 `+0.19`, moving false correction `0.0%`
- 자동 take-tuned guard는 mean loss `57.41`로 아직 약해서 practical winner는 manual guard입니다
- `task916`은 Task914와 다른 recipe로 second synthetic split을 만들고 외부검정을 수행했습니다
- `task916` yaw sweep: yaw0 `56.13`, heuristic `54.93`, oracle `51.47`, oracle gain `+4.65`
- `task916` static Task913 k4 external: mean loss `54.74`, gain vs yaw0 `+1.38`, gain vs heuristic `+0.19`, false correction `22.2%`
- `task916` Task915 manual guard external: mean loss `55.08`, gain vs yaw0 `+1.05`, gain vs heuristic `-0.14`, false correction `7.4%`
- Task913 k4 gain vs yaw0 bootstrap CI는 약 `[+0.13, +2.81]`로 second split에서 양수이고, Task915 manual guard는 `[-0.01, +2.34]`로 경계적입니다

핵심 교훈:

- 이전 evaluator에서 control headroom이 작아 보였던 것은 "입력 제어가 의미 없음"이라기보다 **evaluator가 yaw replay 분포를 못 버틴 문제**가 컸습니다
- yaw-augmented evaluator를 쓰면 physical/offline branch에서도 orientation control headroom이 다시 나타납니다
- `task910`은 learned L2 selector가 heuristic을 넘길 수 있음을 처음 보여줬습니다
- `task911`은 false correction을 줄이는 방향 자체는 가능하다는 것을 보여줬지만, file-level summary feature만으로는 gain 유지와 false 감소를 동시에 크게 달성하기 어렵습니다
- `task912`는 필요한 신호가 candidate yaw의 frame-level prediction 안에 있음을 보여줬습니다. 다만 yaw0만 보는 state로는 부족했습니다
- `task913`은 모든 후보를 probe하지 않아도 k=4 정도면 full k=7에 매우 가까운 성능을 낼 수 있음을 보여줬습니다
- `task914A/B` synthetic set은 논문용 최종 물리 녹음을 대체하기보다는, static-single 밖에서 L2 selector가 어떻게 무너지는지 빠르게 보는 stress test입니다
- `task915`는 sparse correction 철학이 physical stress에서도 맞다는 쪽으로 다시 방향을 잡아줍니다. 적극적으로 yaw를 바꾸기보다, high-risk correction만 veto하면 overlap gain과 moving 안정성을 동시에 어느 정도 얻습니다
- `task916`에서 manual guard의 과적합 가능성이 일부 확인됐습니다. guard는 winner라기보다 safety operating point입니다
- 현재 synthetic external 기준으로는 Task913 k4를 performance baseline으로 두고, Task915 manual guard를 false-correction-sensitive mode로 제시하는 것이 가장 균형 잡힌 해석입니다

## 지금 시점의 정리

### 유지할 것

- 600번대 teacher / simulator 기반
- 700번대 selector/classifier 기준선
- `task851` selector-only distillation reference
- `task45` 메인라인
- physical `task909` yaw-augmented evaluator
- physical `task910` conservative yaw selector
- physical `task911` false-correction guard
- physical `task912` frame-feature selector
- physical `task913` top-k candidate-probe selector
- physical `task914A` synthetic overlap/moving stress set
- physical `task914B` static Task913 k4 on synthetic stress eval
- physical `task915` synthetic conservative guard
- physical `task916` second synthetic external validation

### archive로 두고 메인라인에서는 내릴 것

- learned gate를 주축으로 한 control line
- hard update/hold 정책을 직접 학습시키는 방향
