# Task912 frame-feature selector

## 목표

Task910 selector state에 prediction-only frame diagnostic을 추가했습니다.
실용적인 질문은 confidence/dispersion feature가 Task910 gain을 잃지 않으면서 false correction을 줄일 수 있는지입니다.

## 기준선

- yaw0 mean loss: `27.238`
- heuristic mean loss: `24.917`
- oracle mean loss: `21.975`
- task910 ridge: loss `24.674`, false `0.202`
- task911 balanced: loss `24.704`, false `0.182`

## Task912 정책

### candidate_frame_scorer

- mean loss: `23.704`
- gain vs yaw0: `3.534`
- gain vs heuristic: `1.212`
- oracle gap: `1.729`
- false correction rate: `0.131`
- intervention rate: `0.929`
- selected yaw counts: `{'60': 10, '-60': 12, '-90': 42, '30': 10, '0': 7, '90': 12, '-30': 6}`

### task910_like_rerun

- mean loss: `24.791`
- gain vs yaw0: `2.447`
- gain vs heuristic: `0.126`
- oracle gap: `2.816`
- false correction rate: `0.283`
- intervention rate: `0.960`
- selected yaw counts: `{'90': 22, '-90': 57, '30': 4, '0': 4, '-30': 8, '-60': 3, '60': 1}`

### yaw0_frame_scorer

- mean loss: `24.828`
- gain vs yaw0: `2.410`
- gain vs heuristic: `0.088`
- oracle gap: `2.854`
- false correction rate: `0.253`
- intervention rate: `0.909`
- selected yaw counts: `{'90': 23, '30': 3, '0': 9, '-90': 52, '-30': 5, '-60': 5, '60': 2}`

## Winner

- overall/offline winner policy: `candidate_frame_scorer`
- yaw0-only runtime policy: `yaw0_frame_scorer`

## 남은 False Correction

- `4_30_2-90-1` class=bell angle=+90 selected=+90 gain=-14.92
- `4_30_2-150-1` class=bell angle=+150 selected=-30 gain=-7.02
- `4_30_3-30-3` class=knock angle=+30 selected=+90 gain=-6.31
- `4_30_2--120-1` class=bell angle=-120 selected=+30 gain=-2.48
- `4_30_1-30-1` class=male_speech angle=+30 selected=+30 gain=-2.20
- `4_30_1-30-3` class=male_speech angle=+30 selected=-30 gain=-1.94
- `4_30_1--60-2` class=male_speech angle=-60 selected=-90 gain=-1.64
- `4_30_3-0-3` class=knock angle=+0 selected=+60 gain=-1.49
- `4_30_3-0-1` class=knock angle=+0 selected=-90 gain=-1.13
- `4_30_1-0-2` class=male_speech angle=+0 selected=-90 gain=-0.37
- `4_30_2--150-3` class=bell angle=-150 selected=-90 gain=-0.30
- `4_30_2-60-3` class=bell angle=+60 selected=+60 gain=-0.23

## 해석

- overall/offline winner는 Task910보다 mean loss가 좋아졌습니다.
- overall/offline winner는 Task910보다 false correction도 줄였습니다.
- yaw0-only frame feature는 Task910보다 mean loss를 개선하지 못했습니다.
- yaw0-only frame feature는 Task910 대비 false correction도 줄이지 못했습니다.
- candidate-frame feature는 offline/probe-all-yaws setting입니다. 반대로 yaw0-frame feature는 더 현실적인 controller setting입니다.
