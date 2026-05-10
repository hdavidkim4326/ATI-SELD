# Experiment Log

This is a compact narrative log of the research arc that matters for handoff. It is not a complete run-by-run ledger; it is meant to preserve **decision context**.

## 600-Series: Teacher / utility / simulator foundations

Main role:

- build teacher actions,
- define utility-style targets,
- construct the simulator and reward context used later by the 800-series and `task45`.

Important files:

- `build_task63_dataset.py`
- `task63_policy.py`
- `task640_model.py`
- `task642_pipeline.py`
- `task644_pipeline.py`
- `task650_pipeline.py`
- `task651_pipeline.py`
- `task653_pipeline.py`
- `task654_pipeline.py`
- `task660_pipeline.py`

Takeaway:

- the teacher / simulator stack from the 600s is essential context, not just historical baggage
- later failures in the 800-series were often about **how** the teacher signal was used, not whether the teacher stack existed

## 700-Series: Strong selector-style baselines

Main role:

- classifier / selector style policies,
- strong smallval references,
- important comparison point before the RL / gate attempts.

Important files:

- `task700_pipeline.py`
- `task701_pipeline.py`
- `task702_pipeline.py`
- `task702_analysis.py`
- `task703_pipeline.py`
- `task703c_pipeline.py`
- `task703d_pipeline.py`

Takeaway:

- `task702` remained a strong reference point throughout
- later selector work should always be read against the lesson that a good selector can be useful even when control policies fail

## 800-Series: RL / gate / selector exploration

Main role:

- attempt state-dependent yaw control directly,
- test absolute actions, random initial yaw, oracle-shaped rewards, strong teachers,
- split the problem into selector and gate.

Important branches:

### `task800`

- initial RL/control line
- showed repeated collapse into static or near-static yaw strategies
- key lesson: dense reward alone did not reliably create useful state-dependent control

### `task850`

- first serious 2-head split into gate + selector
- useful for diagnosis
- not a final success line

### `task850 dual teacher`

- showed that a structured teacher could be stronger than a naive one
- v1 was the best of the dual-teacher variants
- v2/v3 did not raise the ceiling

### `task851 selector-only distillation`

- strongest result in the 850-series
- smallval `SELD = 0.6848`
- this strongly suggested:
  - selector quality was the first bottleneck
  - gate learning was hurting more than helping

### `task852` / `task853`

- attempts to rescue the gate branch
- `task852`: gate opened often enough, but updates were not good enough
- `task853`: no-regret target still collapsed toward overly cautious hold behavior

Takeaway:

- the selector branch was worth keeping
- the learned gate branch repeatedly underperformed

## `task45`: Selector posterior as L2 prior

Main role:

- stop trying to force a learned gate/controller,
- use the selector posterior as a **soft / top-k L2 prior** for the main SELD model.

Key file:

- `task860_selector_l2_pipeline.py`

Supporting scripts:

- `build_task45_selector_l2.sh`
- `train_task45.sh`

Key result:

- full-dev `SELD = 0.50`

Takeaway:

- this is currently the best practical bridge between the selector line and a usable L2-style mechanism
- the posterior is still biased toward `+60 / +90`, so the line is promising but not finished

## Physical 904 / 905

These runs are outside the main `ATI_Audio_Prior` line but matter for downstream continuation.

- `task904`: stronger leave-one-take-out aggregate than the old baseline
- `task905`: calibrated L2 physical DOA line with strong within-10-degree behavior

Copied summaries live in:

- `artifacts/summaries/physical/`

## Summary of What To Believe

### Keep

- 600-series teacher / simulator foundation
- 700-series selector/classifier references
- `task851` as the best selector distillation reference
- `task45` as the current mainline

### Archive, do not make mainline

- learned gate as primary control mechanism
- hard update/hold RL as the main next step

