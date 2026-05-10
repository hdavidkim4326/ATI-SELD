# GitHub Handoff Checklist

이 문서는 `ATI-SELD-handoff`를 GitHub에 올리고 팀원이 이어받을 때 확인할 체크리스트입니다.

현재 이 로컬 repo의 remote는 다음으로 잡혀 있습니다.

```bash
origin https://github.com/hdavidkim4326/ATI-SELD.git
```

## 올리기 전 확인

작업 디렉토리:

```bash
cd /home/hdavidkim/ATI-SELD-handoff
```

Git 상태 확인:

```bash
git status --short
```

대용량 파일 확인:

```bash
du -sh .
find . -type f -size +50M -print
```

위 `find` 명령에서 raw `.wav`, checkpoint, cache `.npy`가 나오면 Git에 넣지 않는 것이 맞습니다.

## 반드시 Git에 넣을 것

- `docs/OFFLINE_430_EXPERIMENT_HANDOFF.md`
- `offline_430/README.md`
- `offline_430/metadata/`
- `offline_430/support/seld_feat_label/foa_wts`
- `artifacts/summaries/physical/`
- `artifacts/manifest.csv`
- root-level task903, task906, task907, task909-916 관련 `.py` / `.sh`
- `docs/STATUS.md`, `docs/NEXT_STEPS.md`, `docs/FILE_SELECTION.md`, `docs/EXPERIMENT_LOG.md`

## Git에 넣지 말 것

- raw 4:30 WAV
- synthetic WAV
- `.npy` feature cache
- `.pt`, `.pth`, `.h5` checkpoint
- 전체 training result directory
- tmux log, temporary debug output

## 추천 커밋 절차

```bash
cd /home/hdavidkim/ATI-SELD-handoff
git status --short
find . -type f -size +50M -print

git add README.md docs offline_430 artifacts/manifest.csv artifacts/summaries/physical \
  prepare_today_430_experiment.py \
  prepare_430_yaw_augmented_dataset.py \
  run_430_yaw_augmented_evaluator_pipeline.sh \
  run_430_yaw_control_eval.py \
  run_task903_two_stage_dropin.py \
  train_task903_local_sed_gate.py \
  train_task903_two_stage_seld.py \
  train_task906_430_physical_doa_calibrated.py \
  train_task907_430_sed_gate.py \
  summarize_task907_430_sed_gate.py \
  summarize_430_physical_experiment.py \
  train_task910_conservative_yaw_selector.py \
  run_task910_conservative_yaw_selector.sh \
  train_task911_false_correction_guard.py \
  run_task911_false_correction_guard.sh \
  train_task912_frame_feature_selector.py \
  run_task912_frame_feature_selector.sh \
  train_task913_topk_probe_selector.py \
  run_task913_topk_probe_selector.sh \
  prepare_task914_synthetic_mixtures.py \
  run_task914_synthetic_mixtures.sh \
  run_task914_synthetic_stress_eval.sh \
  eval_task914_static_task913_k4.py \
  run_task914_static_task913_k4.sh \
  eval_task915_synthetic_guard.py \
  run_task915_synthetic_guard.sh \
  prepare_task916_synthetic_split.py \
  summarize_task916_external_validation.py \
  run_task916_external_validation.sh

git commit -m "Add 4:30 physical offline SELD handoff"
git push origin main
```

브랜치가 `main`이 아니면 마지막 줄만 현재 브랜치 이름에 맞춰 바꿉니다.

```bash
git branch --show-current
git push origin <branch-name>
```

## 팀원에게 전달할 최소 안내

팀원이 처음 받으면 이 순서로 읽으면 됩니다.

1. [README.md](../README.md)
2. [docs/STATUS.md](STATUS.md)
3. [docs/OFFLINE_430_EXPERIMENT_HANDOFF.md](OFFLINE_430_EXPERIMENT_HANDOFF.md)
4. [offline_430/README.md](../offline_430/README.md)
5. [docs/NEXT_STEPS.md](NEXT_STEPS.md)

raw audio는 GitHub repo에 없으므로 서버 경로나 별도 드라이브로 받아야 합니다.
