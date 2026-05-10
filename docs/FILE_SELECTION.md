# File Selection

This document records what was intentionally copied into the handoff repo.

## Principle

The handoff repo is **broader than a paper release**, but **narrower than the full workstation**.

We kept:

- code needed to understand and continue the work,
- scripts needed to rerun or inspect major branches,
- subset manifests and small support directories,
- compact summary artifacts for key experiments.

We excluded:

- large generated results,
- model weights,
- simulator dumps,
- cached arrays,
- logs and temporary outputs.

## Included Code Scope

### Core framework

- `SELD_evaluation_metrics.py`
- `ati_infer.py`
- `batch_feature_extraction.py`
- `cls_*.py`
- `parameters.py`
- `seldnet_model.py`
- `train_seldnet.py`

### 600-series

- root-level `task6*.py`
- root-level `run_task6*.sh`
- root-level `train_task6*.sh`
- root-level `build_task6*.sh`
- `eval_task6*.py`
- `eval_task6*.sh`

### 700-series

- root-level `task7*.py`
- root-level `run_task7*.sh`
- root-level `train_task7*.sh`
- root-level `build_task7*.sh`

### 800-series and selector/L2 line

- root-level `task8*.py`
- root-level `task45*.py`
- root-level `task860*.py`
- root-level `run_task8*.sh`
- root-level `train_task8*.sh`
- root-level `build_task8*.sh`
- `evaluate_task8*.py`
- `search_task8*.py`

### Physical utilities

- `physical_*.py`
- `physical_offline/`

### Small support directories

- `policy_datasets/subsets/`
- `images/`

## Included Summary Artifacts

Copied under `artifacts/summaries/`:

- `task45`
- `task640`
- `task702`
- `task800`
- `task850`
- `task851`
- `task852`
- `task853`
- `physical`

## Excluded Large Directories

- `results_l2/`
- `results_audio/`
- `teacher_actions/`
- `logs/`
- `analysis_outputs/`
- `tmux_logs/`
- `models_audio/`
- `policy_models/`
- `policy_eval/`

## Current Snapshot Size

At creation time, the handoff repo itself was about **18M**, while the original workstation had tens of gigabytes of results excluded from version control.

