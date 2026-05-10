# Task911 false-correction guard

## 목표

Task910은 yaw0/heuristic/fixed-yaw를 이겼지만 false correction이 아직 높았습니다.
Task911은 candidate benefit을 직접 예측하는 gain guard를 학습하고, predicted gain이 충분히 신뢰될 때만 act하도록 만든 실험입니다.
또한 각 train fold에서만 rule을 추출한 Task910 veto guard도 함께 봤습니다. `manual_` policy는 diagnostic으로만 보고 winner selection에서는 제외했습니다.

## 기준선

- yaw0 mean loss: `27.238`
- heuristic mean loss: `24.917`
- task910 ridge mean loss: `24.674`
- oracle mean loss: `21.975`

## 학습된 정책

### balanced_rule_guarded_task910

- mean loss: `24.704`
- gain vs yaw0: `2.534`
- gain vs heuristic: `0.212`
- gain vs task910 ridge: `-0.030`
- false correction rate: `0.182`
- intervention rate: `0.778`
- selected yaw counts: `{'90': 20, '-90': 52, '30': 1, '0': 22, '-60': 2, '-30': 1, '60': 1}`

### conservative_rule_guarded_task910

- mean loss: `25.431`
- gain vs yaw0: `1.807`
- gain vs heuristic: `-0.514`
- gain vs task910 ridge: `-0.757`
- false correction rate: `0.051`
- intervention rate: `0.404`
- selected yaw counts: `{'90': 8, '0': 59, '-90': 31, '-60': 1}`

### gain_guard

- mean loss: `25.494`
- gain vs yaw0: `1.744`
- gain vs heuristic: `-0.577`
- gain vs task910 ridge: `-0.820`
- false correction rate: `0.172`
- intervention rate: `0.636`
- selected yaw counts: `{'90': 14, '0': 36, '-90': 40, '-30': 3, '-60': 2, '30': 1, '60': 3}`

### manual_rule_guarded_task910

- mean loss: `24.575`
- gain vs yaw0: `2.663`
- gain vs heuristic: `0.341`
- gain vs task910 ridge: `0.098`
- false correction rate: `0.162`
- intervention rate: `0.758`
- selected yaw counts: `{'90': 20, '-90': 50, '30': 1, '0': 24, '-60': 2, '-30': 1, '60': 1}`

## Winner

- winner policy: `balanced_rule_guarded_task910`

## 남은 False Correction

- `4_30_2--30-2` class=bell angle=-30 selected=-90 gain=-10.31
- `4_30_2--120-2` class=bell angle=-120 selected=-90 gain=-8.50
- `4_30_3--60-2` class=knock angle=-60 selected=+90 gain=-8.01
- `4_30_1-150-1` class=male_speech angle=+150 selected=-90 gain=-6.45
- `4_30_1-60-3` class=male_speech angle=+60 selected=-90 gain=-4.39
- `4_30_1--90-1` class=male_speech angle=-90 selected=+90 gain=-2.82
- `4_30_3-90-1` class=knock angle=+90 selected=-60 gain=-2.55
- `4_30_2-30-2` class=bell angle=+30 selected=-90 gain=-2.43
- `4_30_1--90-2` class=male_speech angle=-90 selected=+90 gain=-2.13
- `4_30_1--60-2` class=male_speech angle=-60 selected=+90 gain=-1.97
- `4_30_2-60-2` class=bell angle=+60 selected=-90 gain=-1.21
- `4_30_1--150-3` class=male_speech angle=-150 selected=-90 gain=-0.94

## 해석

- Task910 대비 false correction은 줄었습니다.
- 하지만 mean loss는 Task910보다 좋아지지 않았습니다. 따라서 이 guard는 새 winner라기보다 더 안전한 diagnostic variant로 보는 것이 맞습니다.
- 다음 단계는 frame-level confidence/dispersion feature를 추가하는 것입니다. file-level yaw0 summary만으로는 모든 risky case를 안정적으로 구분하기 어렵습니다.
