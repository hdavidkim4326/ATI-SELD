#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-/home/hdavidkim/miniconda3/envs/seld/bin/python}"

"$PYTHON_BIN" eval_task915_synthetic_guard.py "$@"
