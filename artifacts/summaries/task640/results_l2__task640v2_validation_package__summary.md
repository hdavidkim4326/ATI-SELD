# Task640v2 Validation Package

- 목적: Task640v2 objective ablation + hold-aware ranking validation using fixed task640 all-prev-yaw dataset and richer FOA patch state.
- 핵심 가설: ordering / hold-near-best 구조가 병목이며, top1 CE 제거 + hold-aware ranking 조합이 가장 유효할 수 있다.
- teacher smoke top1-top2 margin mean: 0.008185
- teacher smoke hold_near_best_ratio: 0.580175
- teacher small-val top1-top2 margin mean: 0.003940
- teacher small-val hold_near_best_ratio: 0.679401

## Objective Definitions

- `task640v2_base`: KL/soft preference matching + auxiliary top1 CE.
- `task640v2_no_top1ce`: KL/soft preference matching only, no top1 CE.
- `task640v2_hold_ranking`: Base objective + hold-aware pairwise ranking.
- `task640v2_both`: No top1 CE + hold-aware pairwise ranking.

## Smoke Results

| variant | induced SELD | gap vs task636 | gap vs task639v3 | gap vs lag_prev_teacher | pairwise | hold_near_best_pairwise | hold_vs_bad | hold_ratio | switch_rate | abs_yaw_MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| task640v2_both | 0.837604 | -0.007463 | -0.004818 | +0.007460 | 0.5446 | 0.6131 | 0.6983 | 0.0000 | 0.4983 | 55.89 |
| task640v2_base | 0.845412 | +0.000345 | +0.002991 | +0.015268 | 0.5469 | 0.6191 | 0.3948 | 0.0000 | 0.4983 | 75.07 |
| task640v2_no_top1ce | 0.847151 | +0.002084 | +0.004729 | +0.017007 | 0.5669 | 0.6271 | 0.4712 | 0.0000 | 0.5324 | 78.04 |
| task640v2_hold_ranking | 0.895045 | +0.049978 | +0.052624 | +0.064901 | 0.6061 | 0.6998 | 0.7573 | 0.0000 | 0.6894 | 75.05 |

## Ordering Metrics Interpretation

- `task640v2_hold_ranking`은 ordering 지표는 가장 높았지만 induced SELD는 크게 악화됐다. ranking-only pressure는 과도했다.
- `task640v2_no_top1ce`는 base보다 ordering은 일부 좋아졌지만 induced SELD는 나빠졌다. top1 CE 제거만으로는 부족했다.
- `task640v2_both`는 base 대비 hold-vs-bad ordering과 hold-near-best ordering success를 크게 끌어올리면서 induced SELD도 가장 좋았다.

## Hold-Near-Best Subset

| variant | hold_near_best_ordering_success | hold_near_best_pairwise | hold_vs_bad | hold_chosen_ratio |
|---|---:|---:|---:|---:|
| task640v2_both | 0.8348 | 0.6131 | 0.6983 | 0.0000 |
| task640v2_base | 0.4542 | 0.6191 | 0.3948 | 0.0000 |
| task640v2_no_top1ce | 0.5885 | 0.6271 | 0.4712 | 0.0000 |
| task640v2_hold_ranking | 0.8580 | 0.6998 | 0.7573 | 0.0000 |

## Small-Val Result

| variant | induced SELD | gap vs task636 | gap vs task634 | gap vs task635 | gap vs lag_prev_teacher | gap vs always_hold | pairwise | hold_near_best_pairwise | hold_vs_bad | hold_ratio | switch_rate | abs_yaw_MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| task640v2_both | 0.670437 | -0.014316 | -0.021906 | -0.067754 | -0.002696 | -0.067754 | 0.5509 | 0.5844 | 0.8625 | 0.0000 | 0.2105 | 63.24 |

## Hypothesis Verdict

- 병목이 ordering이었는가?: 예
- top1 CE가 단독으로 해로운가?: 아니오
- top1 CE가 hold-aware ranking과 충돌하는가?: 예
- hold-aware ranking이 hold를 실제로 살렸는가?: 아니오
- hold-aware ranking이 ordering을 개선했는가?: 예

## Recommendation

- 현재 best objective: `task640v2_both`
- full run: 이번 단계에서는 금지
- task64 RL: 이번 단계에서는 금지
- 다음 단계: `task640v2_both`를 mainline 후보로 보고, hold를 실제로 선택하게 만드는 score-space coupling 또는 light calibration을 small-val 기준으로 추가 검증