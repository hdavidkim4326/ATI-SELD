# 다음 단계

이 문서는 한 가지 질문에 답합니다.

**“다음 팀원이 지금부터 어디에 시간을 쓰는 게 가장 낫나?”**

## 우선순위 1: `task45 v2`

가장 먼저 추천하는 메인라인 실험은 `task45`의 더 부드럽고 보수적인 selector-posterior L2 prior 버전입니다.

목표:

- selector posterior 사용 시 `+60 / +90` bias를 줄이고
- selector 신호의 장점은 유지하되 spatial feature를 과하게 덮어쓰지 않기

추천 설정:

- `SELECTOR_L2_TOPK=3`
- `SELECTOR_L2_BLEND_ALPHA=0.30`
- `SELECTOR_L2_WEIGHT_POWER=0.70`
- `SELECTOR_L2_CONFIDENCE_FLOOR=0.50`
- `POSTERIOR_TEMPERATURE=1.6`
- `CURRENT_YAW_UPDATE_MODE=expected`

권장 명령:

```bash
tmux new-session -d -s task45-v2 "bash -lc '
cd /home/hdavidkim/Audio/ATI_Audio_Prior &&
RUN_MODE=fulldev \
BUILD_PRIOR=1 \
BUILD_DATASET=0 \
BUILD_SIMULATOR=0 \
BUILD_FEATURES=1 \
TRAIN_MODEL=1 \
TEACHER_TASK_ID=612 \
JOB_ID=largev2_45_fulldev_t612_v2soft \
PRIOR_ROOT=results_l2/task45_selector_l2/task45_fulldev_t612_v2soft \
SELECTOR_CHECKPOINT_PATH=results_l2/task851_selector_models/task851_selector_smallval_dualv1distill_t612/best.pt \
SELECTOR_L2_TAG=task45_fulldev_selectorv2soft \
SELECTOR_L2_TOPK=3 \
SELECTOR_L2_BLEND_ALPHA=0.30 \
SELECTOR_L2_WEIGHT_POWER=0.70 \
SELECTOR_L2_CONFIDENCE_FLOOR=0.50 \
POSTERIOR_TEMPERATURE=1.6 \
CURRENT_YAW_UPDATE_MODE=expected \
INITIAL_YAW_MODE=fixed \
INITIAL_YAW_CHOICES_DEG=0 \
TOPK=3 \
bash ./train_task45.sh |& tee logs/task45_fulldev_v2soft_$(date +%Y%m%d_%H%M%S).log;
exec bash
'"
```

성공 기준:

- `task45 v1`의 full-dev `SELD = 0.50`을 넘기기

## 우선순위 2: posterior quality 진단

만약 `task45 v2`가 비슷하거나 더 나쁘다면, 바로 learned gate로 되돌아가지 않는 걸 권장합니다.

그 대신:

1. posterior action histogram을 확인하고
2. top-k가 여전히 `+60 / +90`에 몰리는지 보고
3. temperature / confidence / blend sweep을 더 먼저 해보는 편이 좋습니다

이유:

- 현재 메인라인 병목은 control logic 부재보다 **posterior quality / bias** 쪽으로 보입니다

## 우선순위 3: `task851`은 selector 기준선으로 유지

`task851`은 반드시 reference line으로 남겨두는 것이 좋습니다.

기준 결과:

- smallval `SELD = 0.6848`

새로운 selector 아이디어를 실험할 때는 최소한 아래와 비교해야 합니다.

- 기존 `task851`
- dual-teacher upper bound

## 지금은 비추천하는 작업

아래는 다음 메인라인 투자처로는 추천하지 않습니다. 전제가 바뀌지 않는 이상 우선순위를 낮게 두는 편이 좋습니다.

- `task852` 스타일 gate-only distillation
- `task853` 스타일 no-regret gate
- 기존 gate threshold를 계속 손으로 미세조정하는 작업

이유:

- selector-only + soft prior에 비해 반복적으로 underperform했습니다

## Physical track

physical DOA line은 계속 보존하되, `task910` 이후에는 실제 learned offline input-control baseline이 생겼습니다.

권장 방식:

- `task909` yaw-augmented evaluator를 기준 evaluator로 사용
- `task910` conservative yaw selector를 learned baseline으로 사용
- 그 다음 overlap / moving file로 확장

현재 기준 수치:

- yaw0 loss `27.24`
- hindsight oracle loss `21.97`
- oracle gain `+5.26`
- heuristic gain `+2.32`
- task910 ridge-scorer gain vs yaw0 `+2.56`
- task910 ridge-scorer gain vs heuristic `+0.24`
- task910 false correction rate `20.2%`
- task911 balanced guard gain vs heuristic `+0.21`
- task911 balanced guard false correction rate `18.2%`
- task911 conservative guard false correction rate `5.1%`, 단 mean loss가 `25.43`으로 heuristic보다 나쁩니다
- task912 yaw0-only frame scorer mean loss `24.83`, false correction `25.3%`
- task912 candidate-frame scorer mean loss `23.70`, gain vs heuristic `+1.21`, false correction `13.1%`
- task913 top-k probe:
  - k=2 loss `24.60`, gain vs heuristic `+0.31`, false correction `15.2%`
  - k=3 loss `24.13`, gain vs heuristic `+0.79`, false correction `16.2%`
  - k=4 loss `23.76`, gain vs heuristic `+1.15`, false correction `14.1%`
  - k=7/full loss `23.70`, gain vs heuristic `+1.21`, false correction `13.1%`

Task911 해석:

- `balanced_rule_guarded_task910`은 practical safety variant입니다. Task910보다 mean loss는 약 `+0.03` 나빠지지만 false correction을 조금 줄이고 heuristic보다 좋습니다.
- `conservative_rule_guarded_task910`은 false correction을 크게 줄이는 diagnostic variant입니다. 안전하지만 너무 많이 hold해서 practical winner는 아닙니다.
- `manual_rule_guarded_task910`은 전체 실패 케이스를 보고 만든 진단용 규칙이므로 논문용 winner로 쓰면 안 됩니다.

Task912 해석:

- 단순히 yaw0 frame confidence/dispersion을 state에 추가하는 것만으로는 Task910을 넘지 못했습니다.
- 반대로 각 yaw 후보를 digital replay로 probe하고, 후보별 frame confidence/dispersion을 같이 쓰면 Task910/Task911을 명확히 넘었습니다.
- 따라서 현재 가장 강한 physical/offline L2 baseline은 `task912 candidate_frame_scorer`입니다.
- 단, 이 방식은 모든 yaw 후보를 inference해야 하므로 runtime controller라기보다는 offline/probe-all-yaws selector입니다.

Task913 해석:

- k=4 probe가 full k=7 probe와 거의 같은 성능을 냈습니다.
- full Task912와 k=4의 mean loss gap은 약 `0.06`뿐입니다.
- 따라서 현재 practical physical L2 selector는 `task913 topk_probe_k4`로 보는 것이 맞습니다.

다음 구현 목표:

- 실제 새 overlap/moving 녹음이 생기면 Task913 k4와 Task915 manual guard를 모두 외부 테스트로 적용
- 보고 시에는 두 operating point로 정리: `Task913 k4 = performance mode`, `Task915 manual guard = safety mode`
- 지금까지는 static-single 중심이므로, 논문용으로는 동시/이동/난이도 높은 scene에서 paired eval이 필요합니다
- synthetic-only 결과는 보조 evidence로 두고, 최종 주장은 실제 새 recording split에서 paired eval이 필요합니다

주의:

- oracle best yaw가 `-90`에 많이 몰려 있으므로, constant `-90` shortcut이 생기지 않게 class/angle/take별 holdout을 반드시 같이 봐야 합니다
- 현재 결과는 static-single 기준입니다. overlap/moving은 별도 eval set으로 두고, 바로 train에 섞지 않는 편이 안전합니다
- Task915 manual guard는 false correction을 줄이는 데는 강하지만, second split에서는 평균 성능 winner가 아니었습니다
