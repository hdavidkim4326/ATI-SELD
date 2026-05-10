# Task640v3 Generalization Package

- purpose: `smoke hold revival이 small-val까지 일반화되는지 확인`
- verdict: `behavior 관점의 hold revival은 일반화됐지만 SELD는 일반화되지 않았습니다. task640v3는 small-val에서 over-hold합니다.`

## Smoke vs Small-Val
| line | subset | SELD | hold_ratio | switch_rate | yaw_MAE | gap_to_lag_prev | gap_to_task636 | raw_hold_win | shaped_hold_win |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| task640v3_smoke | smoke | 0.827687 | 0.8809523809523809 | 0.17064846416382254 | 33.68683274558022 | -0.002457 | -0.01738028983919293 | 0.8775510204081632 | 0.07142857142857142 |
| task640v3_smallval | smallval8 | 0.698583 | 0.8666666666666667 | 0.20099143758449753 | 69.76027750139042 | +0.025451 | 0.013830559669230857 | 0.8612612612612612 | 0.08873873873873873 |
| task640v2_both_smallval | smallval8 | 0.670437 | 0.0 | 0.21045515998197387 | 63.24411229251935 | -0.002696 | -0.014315705880865504 | 0.0 | 0.1382882882882883 |

## 주요 해석
- smoke success는 실제였습니다. hold가 되살아났고 SELD도 좋아졌습니다.
- small-val failure도 실제였습니다. hold behavior는 유지됐지만 SELD는 악화됐습니다.
- 즉 task640v3는 원래의 `hold never wins` 문제를 풀었지만, 더 어려운 validation data에서는 `hold wins too often`으로 과하게 넘어갔습니다.
- 여기서는 두 가지 새 diagnostic이 유용합니다.
  - `hold_would_win_without_switch_cost_ratio`는 small-val에서 높게 유지됩니다 (`0.8613`).
  - `hold_would_win_after_target_shaping_ratio`는 낮게 유지됩니다 (`0.0887`).
  - 따라서 learned score space가 teacher target 자체보다 훨씬 hold-dominant해진 상태입니다.

## 추천
- `task640v2_both`를 현재 best generalizing line으로 유지합니다.
- `task640v3`는 successful hold-revival experiment로 보존하되, 다음 mainline으로는 두지 않습니다.
- 현재 상태의 task640v3에서 full run이나 task64를 바로 시작하지 않습니다.
