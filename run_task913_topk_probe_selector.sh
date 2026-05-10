#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python train_task913_topk_probe_selector.py "$@"
