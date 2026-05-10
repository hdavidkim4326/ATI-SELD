#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEACHER_TASK_ID="${TEACHER_TASK_ID:-612}"
DEVICE_ARG="${DEVICE_ARG:-cpu}"
SWITCH_COST="${SWITCH_COST:-0.005}"
HORIZON="${HORIZON:-3}"
GAMMA="${GAMMA:-0.9}"
VARIANTS="${VARIANTS:-short_horizon_base action_suppressed action_plus_distance conservative_full}"

if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
  PYTHON_BIN=(python)
else
  PYTHON_BIN=(conda run -n seld python)
fi

run_python_stdin() {
  local tmp_py
  tmp_py="$(mktemp)"
  cat > "$tmp_py"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "seld" ]]; then
    python "$tmp_py"
  else
    conda run -n seld python "$tmp_py"
  fi
  local rc=$?
  rm -f "$tmp_py"
  return $rc
}

latest_match() {
  local pattern="$1"
  ls -1t $pattern 2>/dev/null | head -n 1 || true
}

SMOKE_SWEEP_DIR="policy_eval/task653_sweep"
mkdir -p "$SMOKE_SWEEP_DIR"

for VARIANT in $VARIANTS; do
  SMOKE_JOB_ID="${VARIANT}_smoke_t${TEACHER_TASK_ID}"
  RUN_MODE=smoke \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$VARIANT" \
  JOB_ID="$SMOKE_JOB_ID" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COST="$SWITCH_COST" \
  HORIZON="$HORIZON" \
  GAMMA="$GAMMA" \
  ./run_task653_build_reward_cache.sh

  RUN_MODE=smoke \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$VARIANT" \
  JOB_ID="$SMOKE_JOB_ID" \
  ./run_task653_plan.sh

  POLICY_DIR="policy_eval/task653_${VARIANT}_${SMOKE_JOB_ID}"
  mkdir -p "$POLICY_DIR"
  cp "results_l2/task653_planner/${SMOKE_JOB_ID}/summary.json" "$POLICY_DIR/summary.json"
  cp "results_l2/task653_planner/${SMOKE_JOB_ID}/summary.md" "$POLICY_DIR/summary.md"
done

export TASK653_VARIANTS="$VARIANTS"
export TASK653_TEACHER_TASK_ID="$TEACHER_TASK_ID"
run_python_stdin <<'PY'
import csv
import json
import os
from pathlib import Path

root = Path("/home/hdavidkim/Audio/ATI_Audio_Prior")
variants = os.environ["TASK653_VARIANTS"].split()
teacher_task_id = os.environ["TASK653_TEACHER_TASK_ID"]
sweep_dir = root / "policy_eval" / "task653_sweep"
sweep_dir.mkdir(parents=True, exist_ok=True)

smoke_ref = json.loads((root / f"policy_eval/task640v2_both_both_smoke_t{teacher_task_id}_reval/summary.json").read_text())
smoke_ref_seld = float(smoke_ref["induced_seld"]["SELD"])
smoke_ref_gap = float(smoke_ref["comparison_gaps"]["gap_to_lag_prev_teacher_SELD"])

rows = []
eligible = []
for variant in variants:
    job_id = f"{variant}_smoke_t{teacher_task_id}"
    plan = json.loads((root / "results_l2" / "task653_planner" / job_id / "summary.json").read_text())
    cache = json.loads((root / "results_l2" / "task653_reward_cache" / job_id / "summary.json").read_text())
    planner_val = plan["planner_val"]
    row = {
        "variant": variant,
        "induced_seld": float(planner_val["induced_seld"]["SELD"]),
        "gain_over_base": float(planner_val["planner_gain_over_base"]),
        "hold_ratio": float(planner_val["imitation_metrics"]["hold_ratio"]),
        "override_rate": float(planner_val["planner_override_rate"]),
        "switch_rate": float(planner_val["imitation_metrics"]["switch_rate"]),
        "final_abs_yaw_mae": float(planner_val["imitation_metrics"]["final_absolute_yaw_sequence_mae"]),
        "gap_to_lag_prev_teacher": float(planner_val["comparison_gaps"].get("gap_to_lag_prev_teacher_SELD", "nan")),
        "gap_to_task640v2": float(planner_val["comparison_gaps"].get("gap_to_task640v2_SELD", "nan")),
        "short_positive_ratio": float(cache["positive_ratio"]["short_horizon"]),
        "redesigned_positive_ratio": float(cache["positive_ratio"]["redesigned"]),
        "short_pos_to_red_neg": int(cache["sign_flip_stats"]["short_pos_to_red_neg"]),
        "short_neg_to_red_pos": int(cache["sign_flip_stats"]["short_neg_to_red_pos"]),
    }
    rows.append(row)
    if (
        row["induced_seld"] <= smoke_ref_seld
        and row["gap_to_lag_prev_teacher"] <= smoke_ref_gap
        and row["hold_ratio"] > 0.0
        and row["hold_ratio"] < 0.5
        and row["gain_over_base"] > 0.0
    ):
        eligible.append(row)

rows.sort(key=lambda r: r["induced_seld"])
with open(sweep_dir / "smoke_results.csv", "w", encoding="utf-8", newline="") as fid:
    writer = csv.DictWriter(fid, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

promotion = {
    "task": "task653",
    "smoke_reference_seld": smoke_ref_seld,
    "smoke_reference_gap_to_lag_prev_teacher": smoke_ref_gap,
    "eligible_variants": eligible,
    "promoted_variant": eligible[0]["variant"] if eligible else None,
}
with open(sweep_dir / "promotion_decision.json", "w", encoding="utf-8") as fid:
    json.dump(promotion, fid, indent=2)
print(json.dumps(promotion, indent=2))
PY

PROMOTED_VARIANT="$(run_python_stdin <<'PY'
import json
from pathlib import Path
p = Path("/home/hdavidkim/Audio/ATI_Audio_Prior/policy_eval/task653_sweep/promotion_decision.json")
payload = json.loads(p.read_text())
print(payload["promoted_variant"] or "")
PY
)"

if [[ -n "$PROMOTED_VARIANT" ]]; then
  SMALLVAL_JOB_ID="${PROMOTED_VARIANT}_smallval_t${TEACHER_TASK_ID}"
  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$PROMOTED_VARIANT" \
  JOB_ID="$SMALLVAL_JOB_ID" \
  DEVICE_ARG="$DEVICE_ARG" \
  SWITCH_COST="$SWITCH_COST" \
  HORIZON="$HORIZON" \
  GAMMA="$GAMMA" \
  ./run_task653_build_reward_cache.sh

  RUN_MODE=smallval \
  TEACHER_TASK_ID="$TEACHER_TASK_ID" \
  VARIANT="$PROMOTED_VARIANT" \
  JOB_ID="$SMALLVAL_JOB_ID" \
  ./run_task653_plan.sh

  POLICY_DIR="policy_eval/task653_${PROMOTED_VARIANT}_${SMALLVAL_JOB_ID}"
  mkdir -p "$POLICY_DIR"
  cp "results_l2/task653_planner/${SMALLVAL_JOB_ID}/summary.json" "$POLICY_DIR/summary.json"
  cp "results_l2/task653_planner/${SMALLVAL_JOB_ID}/summary.md" "$POLICY_DIR/summary.md"

  export TASK653_PROMOTED_VARIANT="$PROMOTED_VARIANT"
  run_python_stdin <<'PY'
import csv
import json
import os
from pathlib import Path

root = Path("/home/hdavidkim/Audio/ATI_Audio_Prior")
variant = os.environ["TASK653_PROMOTED_VARIANT"]
teacher_task_id = os.environ["TASK653_TEACHER_TASK_ID"]
job_id = f"{variant}_smallval_t{teacher_task_id}"
plan = json.loads((root / "results_l2" / "task653_planner" / job_id / "summary.json").read_text())
planner_val = plan["planner_val"]
row = {
    "variant": variant,
    "induced_seld": float(planner_val["induced_seld"]["SELD"]),
    "gain_over_base": float(planner_val["planner_gain_over_base"]),
    "hold_ratio": float(planner_val["imitation_metrics"]["hold_ratio"]),
    "override_rate": float(planner_val["planner_override_rate"]),
    "switch_rate": float(planner_val["imitation_metrics"]["switch_rate"]),
    "final_abs_yaw_mae": float(planner_val["imitation_metrics"]["final_absolute_yaw_sequence_mae"]),
    "gap_to_lag_prev_teacher": float(planner_val["comparison_gaps"].get("gap_to_lag_prev_teacher_SELD", "nan")),
    "gap_to_task640v2": float(planner_val["comparison_gaps"].get("gap_to_task640v2_SELD", "nan")),
}
out = root / "policy_eval" / "task653_sweep" / "smallval_results.csv"
with open(out, "w", encoding="utf-8", newline="") as fid:
    writer = csv.DictWriter(fid, fieldnames=list(row.keys()))
    writer.writeheader()
    writer.writerow(row)
print(json.dumps(row, indent=2))
PY
else
  cat > "${SMOKE_SWEEP_DIR}/smallval_results.csv" <<'EOF'
variant,status,reason
<none>,skipped,no candidate satisfied smoke promotion rule
EOF
fi

run_python_stdin <<'PY'
import csv
import json
import os
from pathlib import Path

root = Path("/home/hdavidkim/Audio/ATI_Audio_Prior")
teacher_task_id = os.environ["TASK653_TEACHER_TASK_ID"]
variants = os.environ["TASK653_VARIANTS"].split()
package_dir = root / "results_l2" / "task653_package"
package_dir.mkdir(parents=True, exist_ok=True)

smoke_rows = list(csv.DictReader(open(root / "policy_eval" / "task653_sweep" / "smoke_results.csv", encoding="utf-8")))
smallval_rows = list(csv.DictReader(open(root / "policy_eval" / "task653_sweep" / "smallval_results.csv", encoding="utf-8")))
promotion = json.loads((root / "policy_eval" / "task653_sweep" / "promotion_decision.json").read_text())

current_v2_smoke = json.loads((root / f"policy_eval/task640v2_both_both_smoke_t{teacher_task_id}_reval/summary.json").read_text())
current_v2_smallval_path = sorted(root.glob(f"policy_eval/task640v2_both_full_t{teacher_task_id}_*_smallval8/summary.json"))
current_v2_smallval = json.loads(current_v2_smallval_path[-1].read_text()) if current_v2_smallval_path else json.loads((root / f"policy_eval/task640v2_both_both_smallval_t{teacher_task_id}_reval/summary.json").read_text())
task650 = json.loads((root / "results_l2" / "task650_planner" / f"task650_smoke_t{teacher_task_id}" / "summary.json").read_text())
task651 = json.loads((root / "results_l2" / "task651_planner" / f"task651_smoke_t{teacher_task_id}" / "summary.json").read_text())
task640v3_smoke = json.loads((root / f"policy_eval/task640v3_task640v3_smoke_t{teacher_task_id}/summary.json").read_text())
baselines_smoke = json.loads((root / "results_l2" / "baselines" / "smoke" / "summary.json").read_text())
baselines_smallval = json.loads((root / "results_l2" / "baselines" / "smallval" / "summary.json").read_text())

best_smoke = min(smoke_rows, key=lambda r: float(r["induced_seld"])) if smoke_rows else None
summary = {
    "task": "task653",
    "purpose": "Reward redesign planner-first validation that suppresses false-positive hold overrides before any RL.",
    "variants": variants,
    "smoke_results_csv": "policy_eval/task653_sweep/smoke_results.csv",
    "smallval_results_csv": "policy_eval/task653_sweep/smallval_results.csv",
    "promotion_decision": promotion,
    "best_smoke_variant": best_smoke["variant"] if best_smoke else None,
    "best_smoke_induced_seld": float(best_smoke["induced_seld"]) if best_smoke else None,
    "current_task640v2_smoke": float(current_v2_smoke["induced_seld"]["SELD"]),
    "current_task640v2_smallval": float(current_v2_smallval["induced_seld"]["SELD"]),
    "task650_smoke_planner": float(task650["planner_val"]["induced_seld"]["SELD"]),
    "task651_smoke_planner": float(task651["planner_val"]["induced_seld"]["SELD"]),
    "task640v3_smoke": float(task640v3_smoke["induced_seld"]["SELD"]),
    "lag_prev_teacher_smoke": float(baselines_smoke["baselines"]["lag_prev_teacher"]["induced_seld"]["SELD"]),
    "lag_prev_teacher_smallval": float(baselines_smallval["baselines"]["lag_prev_teacher"]["induced_seld"]["SELD"]),
    "false_positive_reduction_observed": any(float(r["redesigned_positive_ratio"]) < float(r["short_positive_ratio"]) for r in smoke_rows),
    "rl_worth_continuing": False,
    "mainline_policy": "task640v2_both",
}

with open(package_dir / "summary.json", "w", encoding="utf-8") as fid:
    json.dump(summary, fid, indent=2)

with open(package_dir / "summary.md", "w", encoding="utf-8") as fid:
    fid.write("# Task653 Reward Redesign Package\n\n")
    fid.write(f"- variants: `{', '.join(variants)}`\n")
    fid.write(f"- best smoke variant: `{summary['best_smoke_variant']}`\n")
    fid.write(f"- best smoke induced SELD: `{summary['best_smoke_induced_seld']}`\n")
    fid.write(f"- current task640v2_both smoke: `{summary['current_task640v2_smoke']:.6f}`\n")
    fid.write(f"- current task640v2_both small-val: `{summary['current_task640v2_smallval']:.6f}`\n")
    fid.write(f"- task650 smoke planner: `{summary['task650_smoke_planner']:.6f}`\n")
    fid.write(f"- task651 smoke planner: `{summary['task651_smoke_planner']:.6f}`\n")
    fid.write(f"- lag_prev_teacher smoke: `{summary['lag_prev_teacher_smoke']:.6f}`\n")
    fid.write(f"- lag_prev_teacher small-val: `{summary['lag_prev_teacher_smallval']:.6f}`\n")
    fid.write(f"- false positive reduction observed: `{summary['false_positive_reduction_observed']}`\n")
    fid.write(f"- promoted variant: `{promotion['promoted_variant']}`\n")
    fid.write("- RL worth continuing: `false`\n")
    fid.write("- keep mainline: `task640v2_both`\n")

print(json.dumps(summary, indent=2))
PY
