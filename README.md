# ATI-SELD Handoff Snapshot

This repository is a **private handoff snapshot** of the SELD research workspace under `/home/hdavidkim/Audio/ATI_Audio_Prior`.

The goal is not to be a minimal public release. The goal is to let the next teammate:

- understand the full research arc from the **600-series** onward,
- see the **failed branches** as well as the working ones,
- rerun the current mainline with minimal path breakage,
- continue development without reconstructing context from scratch.

To keep the handoff practical, the repository includes:

- core training / evaluation framework files,
- 600/700/800-series task code and scripts,
- the current mainline `task45` selector-posterior L2 code,
- small summary artifacts for key experiments,
- status and next-step docs.

It does **not** include large generated outputs such as `results_l2/`, `results_audio/`, checkpoints, simulator dumps, or cached arrays.

## Current Mainline

The current recommended line is:

- **`task45`**: use the `task851` selector posterior as a **soft / top-k L2 prior**

Key result:

- full-dev `task45` mainline: **SELD 0.50**, **F-score 16.0**
- log reference from original workspace:
  - `/home/hdavidkim/Audio/ATI_Audio_Prior/logs/task45_fulldev_train.log`

Important supporting result:

- **`task851 selector-only distillation`** on smallval:
  - `SELD = 0.6848`
  - this was the strongest student-side result in the selector / gate line

## De-prioritized Branch

The learned gate branch is **not** the current mainline.

- `task852 gate-only distill` underperformed
- `task853 no-regret gate` underperformed
- repeated failure mode: hold-collapse or harmful updates

These branches remain in the repository for context, diagnostics, and future revisiting, but they are not the recommended place to spend the next block of mainline effort.

## Repository Layout

- root-level task files are intentionally kept close to the original workspace layout
- `policy_datasets/subsets/` is included because subset manifests are part of many pipelines
- `physical_offline/` and small physical summary artifacts are included for the physical DOA line
- `artifacts/summaries/` contains curated JSON/MD/CSV summaries copied from the original workspace
- `docs/` explains status, experiment history, next steps, and selected file scope

## Recommended Reading Order

1. [docs/STATUS.md](docs/STATUS.md)
2. [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)
3. [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)
4. [docs/FILE_SELECTION.md](docs/FILE_SELECTION.md)
5. [artifacts/manifest.csv](artifacts/manifest.csv)

## Quick Start

This repo is designed around the same relative-path assumptions as the original workspace. Before running anything substantial:

1. recreate the original environment,
2. verify external checkpoints / simulators referenced by scripts,
3. check `docs/NEXT_STEPS.md` for the current recommended `task45 v2` run.

## Notes

- The handoff snapshot is intentionally broader than a paper-release repo.
- Many archived task files are here because the **negative results matter** for avoiding repeated dead ends.
- If this later becomes a public repo, split it into:
  - a minimal public reproduction repo, and
  - a separate internal research archive.

