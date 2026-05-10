# Physical Offline FOA Evaluation

This package adds a DCASE-style wrapper around the existing frozen SELD pipeline so we can run Stage A real-FOA offline experiments without retraining L3.

Recommended experiment tree:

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

Key conventions:

- Use DCASE-style clip ids such as `fold4_room1_mix001`.
- Keep `metadata_dev/*.csv` in DCASE frame-level polar format: `frame,class_idx,source_id,azimuth_deg,elevation_deg,distance_m`.
- For Sennheiser AMBEO VR Mic, `raw_audio_path` should point to a post-converted 4-channel FOA B-format wav, not the raw 4-capsule A-format recording.
- The current ATI pipeline assumes channel slot `0=W` and channel slots `1:4 = X,Y,Z` in that order.
- If AMBEO export is `ambiX`, the converter output order is `W,Y,Z,X`; reorder it to `W,X,Y,Z` before feeding this pipeline.
- For Stage A digital yaw replay, `yaw_deg` in rollout CSV means the digital rotation applied to the raw recorded clip.
- Event azimuth/elevation should therefore be expressed in the recorded clip coordinate frame.
- `yaw_recorded_deg` stays in `clip_manifest.csv` for bookkeeping and later Stage B physical yaw analysis.

Main entrypoints:

- `physical_init_experiment.py`
- `physical_build_policy_dataset.py`
- `physical_eval_stageA.py`
- `physical_generate_report.py`
- `physical_calibration_tools.py`
