# Task913 top-k probe selector

## 목표

Task912 candidate-frame probe 비용을 줄이기 위해, 작은 proposed yaw subset만 평가했습니다.

## 기준선

- yaw0 mean loss: `27.238`
- heuristic mean loss: `24.917`
- oracle mean loss: `21.975`
- task912 full candidate-frame: loss `23.704`, false `0.131`, candidates `7.0`

## Winner

- overall winner policy: `topk_probe_k7`
- mean loss: `23.704`
- gain vs yaw0: `3.534`
- gain vs heuristic: `1.212`
- false correction rate: `0.131`
- mean candidate count: `7.00`
- selected yaw counts: `{'60': 10, '-60': 12, '-90': 42, '30': 10, '0': 7, '90': 12, '-30': 6}`

- practical sub-7 winner policy: `topk_probe_k4`
- practical mean loss: `23.762`
- practical gain vs heuristic: `1.155`
- practical false correction rate: `0.141`
- practical mean candidate count: `4.00`

## Budget Sweep

- `topk_probe_k2`: loss `24.605`, gain_vs_heuristic `0.312`, false `0.152`, candidates `2.00`
- `topk_probe_k3`: loss `24.130`, gain_vs_heuristic `0.786`, false `0.162`, candidates `3.00`
- `topk_probe_k4`: loss `23.762`, gain_vs_heuristic `1.155`, false `0.141`, candidates `4.00`
- `topk_probe_k7`: loss `23.704`, gain_vs_heuristic `1.212`, false `0.131`, candidates `7.00`

## Fold Configs

- holdout 1: strategy=core_fixed_neighbors k=2 val_loss=31.563 candidates=2.00
- holdout 1: strategy=core_fixed_neighbors k=3 val_loss=31.569 candidates=3.00
- holdout 1: strategy=core_fixed_neighbors k=4 val_loss=31.127 candidates=4.00
- holdout 1: strategy=core k=7 val_loss=31.651 candidates=7.00
- holdout 2: strategy=core k=2 val_loss=19.276 candidates=2.00
- holdout 2: strategy=core k=3 val_loss=18.834 candidates=3.00
- holdout 2: strategy=core_fixed_neighbors k=4 val_loss=18.330 candidates=4.00
- holdout 2: strategy=core k=7 val_loss=17.678 candidates=7.00
- holdout 3: strategy=core k=2 val_loss=22.974 candidates=2.00
- holdout 3: strategy=core k=3 val_loss=21.988 candidates=3.00
- holdout 3: strategy=core_fixed_neighbors k=4 val_loss=21.829 candidates=4.00
- holdout 3: strategy=core k=7 val_loss=21.784 candidates=7.00

## 남은 False Correction

- `4_30_2-90-1` class=bell angle=+90 selected=+90 candidates=0;-30;-90;90;-60;60;30 gain=-14.92
- `4_30_2-150-1` class=bell angle=+150 selected=-30 candidates=0;-90;90;-60;60;-30;30 gain=-7.02
- `4_30_3-30-3` class=knock angle=+30 selected=+90 candidates=0;-30;-90;90;-60;60;30 gain=-6.31
- `4_30_2--120-1` class=bell angle=-120 selected=+30 candidates=0;-90;90;-60;60;-30;30 gain=-2.48
- `4_30_1-30-1` class=male_speech angle=+30 selected=+30 candidates=0;-30;-90;90;-60;60;30 gain=-2.20
- `4_30_1-30-3` class=male_speech angle=+30 selected=-30 candidates=0;-30;-90;90;-60;60;30 gain=-1.94
- `4_30_1--60-2` class=male_speech angle=-60 selected=-90 candidates=0;60;90;-90;-60;-30;30 gain=-1.64
- `4_30_3-0-3` class=knock angle=+0 selected=+60 candidates=0;-90;90;-60;60;-30;30 gain=-1.49
- `4_30_3-0-1` class=knock angle=+0 selected=-90 candidates=0;-90;90;-60;60;-30;30 gain=-1.13
- `4_30_1-0-2` class=male_speech angle=+0 selected=-90 candidates=0;-90;90;-60;60;-30;30 gain=-0.37
- `4_30_2--150-3` class=bell angle=-150 selected=-90 candidates=0;90;-90;-60;60;-30;30 gain=-0.30
- `4_30_2-60-3` class=bell angle=+60 selected=+60 candidates=0;-60;-90;90;60;-30;30 gain=-0.23

## 해석

- top-k probe와 full Task912의 mean-loss gap은 `0.000`입니다.
- practical sub-7 setting과 full Task912의 mean-loss gap은 `0.058`입니다.
- 따라서 Task913은 Task910 one-shot selection과 Task912 full probe-all-yaws selection 사이의 practical bridge로 볼 수 있습니다.
