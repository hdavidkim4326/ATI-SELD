# ATI-SELD 인수인계 스냅샷

이 저장소는 `/home/hdavidkim/Audio/ATI_Audio_Prior`에서 진행해 온 SELD 연구 작업을 **팀 내부 인수인계용으로 정리한 private snapshot**입니다.

목표는 공개용 최소 재현본을 만드는 것이 아니라, 다음 팀원이:

- **600번대부터 이어진 연구 흐름**을 이해하고,
- **잘된 방향과 실패한 방향을 함께** 확인하고,
- 현재 메인라인을 경로 문제 없이 다시 돌려보고,
- 맥락을 처음부터 다시 복구하지 않고 바로 다음 실험으로 이어갈 수 있게 만드는 것입니다.

그래서 이 repo에는 아래를 포함했습니다.

- 공통 학습 / 평가 프레임워크 코드
- 600/700/800번대 핵심 task 코드와 실행 스크립트
- 현재 메인라인인 `task45` selector-posterior L2 코드
- 주요 실험의 작은 summary artifact
- 현재 상태, 실패 기록, 다음 액션을 정리한 문서
- 4:30 physical/offline SELD 실험 handoff 문서와 metadata bundle

반대로 아래처럼 용량이 큰 산출물은 넣지 않았습니다.

- `results_l2/`
- `results_audio/`
- checkpoint / simulator dump
- 각종 cache, 배열 파일, 임시 로그

## 현재 메인라인

현재 가장 추천하는 메인라인은 다음입니다.

- **`task45`**: `task851` selector posterior를 **soft / top-k L2 prior**로 사용하는 구조

현재 확인된 핵심 결과:

- full-dev `task45` 메인라인: **SELD 0.50**, **F-score 16.0**
- 원본 로그 위치:
  - `/home/hdavidkim/Audio/ATI_Audio_Prior/logs/task45_fulldev_train.log`

같이 봐야 하는 supporting 결과:

- **`task851 selector-only distillation`** on smallval
  - `SELD = 0.6848`
  - selector / gate 계열 student 중 가장 좋았던 결과

## 현재 우선순위가 낮은 가지

learned gate branch는 **현재 메인라인이 아닙니다.**

- `task852 gate-only distill`은 성능이 악화됐고
- `task853 no-regret gate`도 성능이 악화됐습니다
- 반복적으로 보인 실패 패턴은:
  - hold-collapse
  - 혹은 손해 update 증가

그래도 이 branch는 완전히 지운 것이 아니라,
맥락 보존과 추후 재검토를 위해 코드와 summary를 남겨뒀습니다.

## 저장소 구성

- root-level task 파일은 원본 workspace의 상대경로를 최대한 유지했습니다
- `policy_datasets/subsets/`는 많은 pipeline이 subset manifest에 의존해서 같이 넣었습니다
- `physical_offline/`과 physical summary들도 같이 넣어서 physical DOA line도 이어볼 수 있게 했습니다
- physical yaw-control branch는 `task909` evaluator, `task910` learned selector, `task911` false-correction guard, `task912` frame-feature selector, `task913` top-k probe selector까지 포함했습니다
- 4:30 physical/offline branch는 `offline_430/` metadata bundle과 [docs/OFFLINE_430_EXPERIMENT_HANDOFF.md](docs/OFFLINE_430_EXPERIMENT_HANDOFF.md)에 따로 정리했습니다
- `artifacts/summaries/`에는 원본 workspace에서 선별 복사한 JSON/MD/CSV summary가 들어 있습니다
- `docs/`에는 현재 상태, 실험 흐름, 다음 단계, 파일 선택 기준을 정리해뒀습니다

## 처음 읽는 순서

1. [docs/STATUS.md](docs/STATUS.md)
2. [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)
3. [docs/OFFLINE_430_EXPERIMENT_HANDOFF.md](docs/OFFLINE_430_EXPERIMENT_HANDOFF.md)
4. [offline_430/README.md](offline_430/README.md)
5. [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)
6. [docs/FILE_SELECTION.md](docs/FILE_SELECTION.md)
7. [docs/GITHUB_HANDOFF_CHECKLIST.md](docs/GITHUB_HANDOFF_CHECKLIST.md)
8. [artifacts/manifest.csv](artifacts/manifest.csv)

## 4:30 physical/offline SELD branch

이 branch는 실제 Sennheiser AMBEO/FOA 녹음 기반으로 yaw/orientation control이 물리 입력에서도 headroom을 만드는지 확인한 line입니다.

현재 정리는 다음과 같습니다.

- **Performance mode:** `task913 topk_probe_k4`
- **Safety mode:** `task915 manual_prediction_guard`
- raw WAV는 GitHub에 넣지 않고, manifest/metadata/summary/script만 포함했습니다
- 자세한 내용은 [docs/OFFLINE_430_EXPERIMENT_HANDOFF.md](docs/OFFLINE_430_EXPERIMENT_HANDOFF.md)를 보면 됩니다

## 빠른 시작

이 repo는 원본 workspace의 상대경로 가정을 최대한 유지한 형태입니다. 본격적인 실행 전에:

1. 원래 환경을 다시 구성하고,
2. 외부 checkpoint / simulator 경로를 확인하고,
3. digital mainline은 `docs/NEXT_STEPS.md`의 `task45 v2`를 보고,
4. physical/offline line은 `docs/OFFLINE_430_EXPERIMENT_HANDOFF.md`의 `task913` / `task915`를 보면 됩니다.

## 메모

- 이 snapshot은 논문 공개본보다 **의도적으로 더 넓게** 가져갔습니다
- 실패한 branch들도 많이 남겨둔 이유는, **실패 기록 자체가 다음 시행착오를 줄여주기 때문**입니다
- 나중에 이 작업을 외부 공개용으로 바꾸는 경우에는,
  - 공개용 최소 재현 repo와
  - 내부 연구 archive
  로 분리하는 것이 좋습니다
