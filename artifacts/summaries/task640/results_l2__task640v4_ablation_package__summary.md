# Task640v4 Ablation Package

## 실험 목적
- task640v2_both를 base objective로 유지하고, hold_near_best subset-specific refinement만 작게 추가했습니다.
- 목표는 task640v3에서 보였던 global over-hold behavior를 만들지 않으면서 hold를 조금 되살리는 것입니다.

## task640v2_both를 base로 유지한 이유
- 아직 best generalizing line입니다. small-val SELD 0.670437로 lag_prev_teacher 0.673133을 이깁니다.
- 약점은 under-hold입니다. smoke와 small-val hold_ratio가 모두 0.0입니다.
- task640v3는 hold revival은 풀었지만 generalization을 깨뜨렸기 때문에, 이 실험은 task640v2_both에 훨씬 가깝게 유지했습니다.

## Smoke Results
| candidate | subset_extra_weight | subset_gap_weight | SELD | hold_ratio | switch_rate | yaw_MAE | gap_to_lag | gap_to_v2 | gap_to_v3 | hnb_hold_chosen | raw_hold_win | promote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sw1p0_gw0p2_sw1p0_gw0p2 | 1.0 | 0.2 | 0.837939 | 0.1497 | 0.4608 | 49.5640 | +0.007795 | +0.000335 | +0.010252 | 0.2545 | 0.1497 | false |
| sw1p5_gw0p2_sw1p5_gw0p2 | 1.5 | 0.2 | 0.844634 | 0.1088 | 0.3379 | 63.9627 | +0.014490 | +0.007030 | +0.016947 | 0.1529 | 0.1088 | false |
| sw1p0_gw0p1_sw1p0_gw0p1 | 1.0 | 0.1 | 0.848364 | 0.0102 | 0.2901 | 65.0825 | +0.018220 | +0.010761 | +0.020678 | 0.0063 | 0.0102 | false |
| sw1p5_gw0p1_sw1p5_gw0p1 | 1.5 | 0.1 | 0.849960 | 0.0510 | 0.3481 | 77.1435 | +0.019816 | +0.012357 | +0.022274 | 0.0779 | 0.0510 | false |
| sw0p5_gw0p1_sw0p5_gw0p1 | 0.5 | 0.1 | 0.851600 | 0.0340 | 0.2389 | 75.1473 | +0.021456 | +0.013997 | +0.023914 | 0.0530 | 0.0340 | false |

## Promotion Decision
- smoke gate: SELD <= 0.837604, hold_ratio in (0, 0.40), gap_to_lag <= +0.007460, hold_near_best_hold_chosen_ratio > 0
- small-val로 올릴 candidate는 없었습니다.
- 가장 가까웠던 candidate는 `sw1p0_gw0p2`입니다. SELD 0.837939 vs task640v2_both 0.837604, hold_ratio 0.1497, hold_near_best_hold_chosen_ratio 0.2545입니다.

## 해석
- small subset-only refinement는 task640v3-style over-hold로 폭발하지 않으면서 hold를 조금 되살릴 수 있습니다.
- best candidate가 task640v2_both에 매우 가까우므로, 방향 자체가 명백히 틀렸다고 보기는 어렵습니다.
- 하지만 smoke gate를 넘지 못했기 때문에, 현재 evidence만으로 small-val budget을 쓰기에는 부족합니다.
- 따라서 best generalizing line은 task640v2_both로 유지합니다.

## 추천
- Final candidate recommendation: promoted candidate는 없습니다
- Best near-miss: `sw1p0_gw0p2`
- full run: 진행하지 않습니다
- task64: 진행하지 않습니다
- next step: 이 line을 계속한다면 더 넓게 sweep하지 말고 near-miss setting 주변만 조정하는 것이 좋습니다.
