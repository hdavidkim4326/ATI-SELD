# Status

Updated for handoff on **2026-05-10**.

## Executive Summary

- The most practical current direction is **selector-posterior L2**, not learned gate control.
- The current mainline is **`task45`** with `task851` selector posterior used as a soft / top-k yaw prior.
- The `task45` full-dev run completed after fixing strong-teacher build failures and reached:
  - **SELD 0.50**
  - **F-score 16.0**
  - **Angular error 38.1**
  - **Distance error 0.74**
  - **Relative distance error 0.35**
- This line is deployable enough to be a real baseline for follow-up work.

## Best Results by Theme

### Selector / gate line

- `task851 selector-only distill v2`
  - smallval `SELD = 0.6848`
  - strongest student result in the 850-series
- `task852 gate-only distill`
  - smallval `SELD = 0.7253`
  - gate opened more often but updates were often harmful
- `task853 no-regret gate`
  - smallval `SELD = 0.7396`
  - collapsed back toward overly conservative hold behavior

### Dual teacher line

- `task850 dual oracle teacher v1`
  - smallval `SELD = 0.6787`
  - better than strong-teacher schedule, but still not enough as a final solution
- later dual-teacher variants (v2 / v3)
  - did not improve the ceiling

### Full-dev mainline

- `task45` soft/top-k selector posterior L2
  - full-dev `SELD = 0.50`
  - current recommended mainline

## Current Beliefs

### What looks right

- the **selector** was the first major bottleneck
- selector distillation improved a lot once the dataset was changed from a few trajectories to a broad **state-table dataset**
- using selector posterior as a **soft prior** is more stable than trying to learn a hard control policy

### What looks wrong

- learned gate policies repeatedly converged to:
  - hold-collapse, or
  - too many bad updates
- the learned gate line has low ROI unless proposal quality changes dramatically

## Physical Track

The physical DOA track is not the same as the mainline selector/L2 story, but it is still active and worth keeping visible.

Included summaries:

- `task904` leave-one-take-out summary
- `task905` leave-one-take-out summary

High-level note:

- `task904` aggregate mean oracle MAE is about **3.38**
- `task905` aggregate mean oracle MAE is about **3.71**

See `artifacts/summaries/physical/`.

## Immediate Recommendation

If a teammate needs a starting point today:

1. start from `task45`,
2. keep `task851` as the supporting selector line,
3. treat gate work as archived / secondary unless a new selector proposal strategy changes the picture.

