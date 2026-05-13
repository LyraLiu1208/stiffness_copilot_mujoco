#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
PYTHON="${PYTHON:-/opt/anaconda3/bin/python3}"

"$PYTHON" -m compileall src scripts
"$PYTHON" scripts/evaluate_fixed_stiffness_baselines.py \
  --episodes 3 \
  --seed 0 \
  --run-id "fixed_baseline_check_$$" \
  --print-every 0
"$PYTHON" scripts/plot_fixed_stiffness_baselines.py \
  "$ROOT/artifacts/evaluations/fixed_stiffness_baselines/fixed_baseline_check_$$" >/dev/null
bash scripts/check_learning_pipeline.sh

echo "current_pipeline_check_ok"
