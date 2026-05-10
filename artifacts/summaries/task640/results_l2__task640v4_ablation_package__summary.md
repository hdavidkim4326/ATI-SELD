# Task640v4 Ablation Package

## Experiment Purpose
- Keep task640v2_both as the base objective and add only a small hold_near_best subset-specific refinement.
- Goal: revive hold a little without introducing the global over-hold behavior seen in task640v3.

## Why task640v2_both remains the base
- It is still the best generalizing line: small-val SELD 0.670437 beats lag_prev_teacher 0.673133.
- Its weakness is under-hold: smoke and small-val hold_ratio are both 0.0.
- task640v3 solved hold revival but broke generalization, so this experiment stayed much closer to task640v2_both.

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
- no candidate promoted to small-val
- closest candidate: `sw1p0_gw0p2`, SELD 0.837939 vs task640v2_both 0.837604, hold_ratio 0.1497, hold_near_best_hold_chosen_ratio 0.2545

## Interpretation
- Small subset-only refinement can revive hold a little without exploding into task640v3-style over-hold.
- The best candidate is very close to task640v2_both, which means the direction is not obviously wrong.
- But it still does not clear the smoke gate, so current evidence is not strong enough to spend small-val budget on it.
- Therefore the best generalizing line stays task640v2_both.

## Recommendation
- Final candidate recommendation: none promoted
- Best near-miss: `sw1p0_gw0p2`
- full run: not allowed
- task64: not allowed
- next step: if we continue this line, tune only around the near-miss setting instead of sweeping wider.