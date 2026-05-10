# Task640v3 Generalization Package

- purpose: `verify whether smoke hold revival generalizes to small-val`
- verdict: `hold revival generalizes behaviorally, but not in SELD; task640v3 over-holds on small-val`

## Smoke vs Small-Val
| line | subset | SELD | hold_ratio | switch_rate | yaw_MAE | gap_to_lag_prev | gap_to_task636 | raw_hold_win | shaped_hold_win |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| task640v3_smoke | smoke | 0.827687 | 0.8809523809523809 | 0.17064846416382254 | 33.68683274558022 | -0.002457 | -0.01738028983919293 | 0.8775510204081632 | 0.07142857142857142 |
| task640v3_smallval | smallval8 | 0.698583 | 0.8666666666666667 | 0.20099143758449753 | 69.76027750139042 | +0.025451 | 0.013830559669230857 | 0.8612612612612612 | 0.08873873873873873 |
| task640v2_both_smallval | smallval8 | 0.670437 | 0.0 | 0.21045515998197387 | 63.24411229251935 | -0.002696 | -0.014315705880865504 | 0.0 | 0.1382882882882883 |

## Main Interpretation
- smoke success was real: hold revived and SELD improved
- small-val failure is also real: hold stayed revived, but SELD regressed
- this means task640v3 solved the original `hold never wins` problem, but overshot into `hold wins too often` on harder validation data
- the two new diagnostics are useful here:
  - `hold_would_win_without_switch_cost_ratio` stays high on small-val (`0.8613`)
  - `hold_would_win_after_target_shaping_ratio` stays low (`0.0887`)
  - so the learned score space is now far more hold-dominant than the teacher target itself

## Recommendation
- keep `task640v2_both` as current best generalizing line
- keep `task640v3` as a successful hold-revival experiment, but not the next mainline
- do not start full run or task64 from task640v3 as-is
