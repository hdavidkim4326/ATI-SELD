#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python train_task911_false_correction_guard.py "$@"
