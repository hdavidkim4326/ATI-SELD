# Task910 conservative yaw selector

## 설정

- input sweep: `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_909/430_yaw_augmented_control_eval/yaw_sweep_rows.csv`
- control summary: `/home/hdavidkim/Audio/ATI_Online_EXP/physical_seld_results_runs_909/430_yaw_augmented_control_eval/control_file_summary.csv`
- split은 take 1/2/3 기준 leave-one-take-out입니다.
- state feature는 yaw0 prediction summary와 class identity를 함께 사용했습니다.
- action label은 yaw별 full-information Task909 control loss입니다.

## 기준선

- yaw0 mean loss: `27.238`
- heuristic mean loss: `24.917`
- oracle mean loss: `21.975`
- best train-selected fixed yaw mean loss: `25.590`

## 학습된 정책

### ridge_scorer

- mean loss: `24.674`
- gain vs yaw0: `2.564`
- gain vs heuristic: `0.243`
- oracle gap: `2.699`
- intervention rate: `0.828`
- false correction rate: `0.202`
- selected yaw counts: `{'90': 20, '-90': 57, '30': 1, '0': 17, '-60': 2, '-30': 1, '60': 1}`

### heuristic_gate

- mean loss: `25.525`
- gain vs yaw0: `1.713`
- gain vs heuristic: `-0.609`
- oracle gap: `3.551`
- intervention rate: `0.677`
- false correction rate: `0.152`
- selected yaw counts: `{'90': 21, '0': 32, '30': 6, '60': 7, '-90': 23, '-60': 7, '-30': 3}`

## Winner

- selected policy: `ridge_scorer`
- 이유: learned conservative policy 중 held-out mean loss가 가장 낮았습니다.

## 해석

- learned selector는 held-out take aggregate에서 simple heuristic을 이겼습니다.
- train-selected fixed-yaw shortcut도 이겼기 때문에, adaptive-control sanity check는 통과한 것으로 봅니다.
- 다음 단계는 false-correction file을 확인하고, overlap/moving scene으로 넘어가기 전에 state representation을 보강하는 것입니다.
