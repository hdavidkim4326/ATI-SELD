# Physical Offline FOA Evaluation

이 패키지는 기존 frozen SELD pipeline 위에 DCASE-style wrapper를 얹어서, L3를 재학습하지 않고 Stage A real-FOA offline 실험을 돌리기 위한 구성입니다.

권장 실험 디렉터리 구조는 다음과 같습니다.

```text
<experiment-root>/
  dataset/
    foa_dev/dev-train-physical/*.wav
    metadata_dev/dev-train-physical/*.csv
  cache/seld_feat_label/
  manifests/
    clip_manifest.csv
    event_manifest.csv
    all_files.json
  rollouts/
  eval/
  reports/
  calibration/
```

핵심 convention은 다음과 같습니다.

- clip id는 `fold4_room1_mix001` 같은 DCASE-style 이름을 사용합니다.
- `metadata_dev/*.csv`는 DCASE frame-level polar format을 유지합니다: `frame,class_idx,source_id,azimuth_deg,elevation_deg,distance_m`.
- Sennheiser AMBEO VR Mic을 사용할 때 `raw_audio_path`는 raw 4-capsule A-format 녹음이 아니라, 변환이 끝난 4-channel FOA B-format wav를 가리켜야 합니다.
- 현재 ATI pipeline은 channel slot `0=W`, channel slots `1:4 = X,Y,Z` 순서를 가정합니다.
- AMBEO export가 `ambiX`라면 converter output order는 `W,Y,Z,X`입니다. 이 경우 pipeline에 넣기 전에 `W,X,Y,Z`로 재정렬해야 합니다.
- Stage A digital yaw replay에서 rollout CSV의 `yaw_deg`는 raw recorded clip에 적용한 digital rotation을 뜻합니다.
- 따라서 event azimuth/elevation은 recorded clip coordinate frame 기준으로 적어야 합니다.
- `yaw_recorded_deg`는 bookkeeping과 이후 Stage B physical yaw 분석을 위해 `clip_manifest.csv`에 남겨둡니다.

주요 entrypoint는 다음과 같습니다.

- `physical_init_experiment.py`
- `physical_build_policy_dataset.py`
- `physical_eval_stageA.py`
- `physical_generate_report.py`
- `physical_calibration_tools.py`
