# Next Steps

This file answers one question: **if you are the next teammate, where should you spend the next serious block of time?**

## Priority 1: `task45 v2`

The best next mainline experiment is a more conservative / softer version of the selector-posterior L2 prior.

Goal:

- reduce the `+60 / +90` bias in selector posterior usage
- keep the benefit of the selector signal without over-imposing it on spatial features

Recommended settings:

- `SELECTOR_L2_TOPK=3`
- `SELECTOR_L2_BLEND_ALPHA=0.30`
- `SELECTOR_L2_WEIGHT_POWER=0.70`
- `SELECTOR_L2_CONFIDENCE_FLOOR=0.50`
- `POSTERIOR_TEMPERATURE=1.6`
- `CURRENT_YAW_UPDATE_MODE=expected`

Suggested command:

```bash
tmux new-session -d -s task45-v2 "bash -lc '
cd /home/hdavidkim/Audio/ATI_Audio_Prior &&
RUN_MODE=fulldev \
BUILD_PRIOR=1 \
BUILD_DATASET=0 \
BUILD_SIMULATOR=0 \
BUILD_FEATURES=1 \
TRAIN_MODEL=1 \
TEACHER_TASK_ID=612 \
JOB_ID=largev2_45_fulldev_t612_v2soft \
PRIOR_ROOT=results_l2/task45_selector_l2/task45_fulldev_t612_v2soft \
SELECTOR_CHECKPOINT_PATH=results_l2/task851_selector_models/task851_selector_smallval_dualv1distill_t612/best.pt \
SELECTOR_L2_TAG=task45_fulldev_selectorv2soft \
SELECTOR_L2_TOPK=3 \
SELECTOR_L2_BLEND_ALPHA=0.30 \
SELECTOR_L2_WEIGHT_POWER=0.70 \
SELECTOR_L2_CONFIDENCE_FLOOR=0.50 \
POSTERIOR_TEMPERATURE=1.6 \
CURRENT_YAW_UPDATE_MODE=expected \
INITIAL_YAW_MODE=fixed \
INITIAL_YAW_CHOICES_DEG=0 \
TOPK=3 \
bash ./train_task45.sh |& tee logs/task45_fulldev_v2soft_$(date +%Y%m%d_%H%M%S).log;
exec bash
'"
```

Success criterion:

- beat `task45 v1` full-dev `SELD = 0.50`

## Priority 2: Posterior quality diagnostics

If `task45 v2` is flat or worse, do not immediately go back to learned gates.

Instead:

1. inspect posterior action histograms,
2. measure how often top-k is still dominated by `+60 / +90`,
3. test temperature / confidence / blend sweeps before changing the architecture.

Why:

- the current mainline bottleneck looks more like **posterior quality / bias** than missing control logic

## Priority 3: Keep `task851` as the selector reference

Do not lose the `task851` line. It is still the clearest proof that selector distillation itself works.

Reference result:

- smallval `SELD = 0.6848`

If you try new selector training ideas, compare against:

- existing `task851`
- dual-teacher upper bound

## De-prioritized Work

These should not be the next mainline investment unless a new premise changes the picture:

- `task852`-style gate-only distillation
- `task853`-style no-regret gate
- further hand-tuning of old gate thresholds

Reason:

- all of them underperformed relative to selector-only + soft prior usage

## Physical Track

The physical DOA line should remain visible, but it is not the blocker for the main selector/L2 story.

Suggested handling:

- keep physical work in parallel as a separate branch of effort
- use copied `task904` / `task905` summaries as the starting point for that track

