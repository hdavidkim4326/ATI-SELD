# Task916 External Validation

## Policy Summary

- `manual_prediction_guard`: loss `55.078`, gain_vs_yaw0 `1.047` [-0.007, 2.342], gain_vs_heuristic `-0.145`, false `0.074`
- `take_tuned_prediction_guard`: loss `54.747`, gain_vs_yaw0 `1.378` [0.174, 2.741], gain_vs_heuristic `0.186`, false `0.185`
- `task913_k4_base`: loss `54.741`, gain_vs_yaw0 `1.384` [0.134, 2.806], gain_vs_heuristic `0.192`, false `0.222`

## Paired Comparisons

- `manual_prediction_guard` vs `task913_k4_base`: mean loss reduction `-0.337` [-1.043, 0.309]
- `manual_prediction_guard` vs `take_tuned_prediction_guard`: mean loss reduction `-0.331` [-0.981, 0.216]

## 해석

- positive `gain_vs_yaw0`는 paired file 기준으로 해당 policy가 fixed yaw0를 이긴다는 뜻입니다.
- positive paired loss reduction은 `policy_a`의 loss가 `policy_b`보다 낮다는 뜻입니다.
- 이 split은 Task914와 다른 synthetic recipe를 사용하지만, 같은 real source pool을 재사용합니다.
