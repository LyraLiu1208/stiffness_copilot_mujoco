#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python3}"
RUN_A="phase3_check_a_$$"
RUN_B="phase3_check_b_$$"
RUN_ROOT="$ROOT/artifacts/scripted_runs"

cd "$ROOT"
export PYTHONPATH="$ROOT/src"

"$PYTHON_BIN" -m compileall -q src scripts
"$PYTHON_BIN" scripts/run_scripted_insertion.py
"$PYTHON_BIN" scripts/collect_scripted_data.py --episodes-per-scenario 1 --seed 0 --run-id "$RUN_A"
"$PYTHON_BIN" scripts/collect_scripted_data.py --episodes-per-scenario 1 --seed 0 --run-id "$RUN_B"
"$PYTHON_BIN" scripts/check_dataset_schema.py "$RUN_ROOT/$RUN_A"
"$PYTHON_BIN" scripts/check_dataset_schema.py "$RUN_ROOT/$RUN_B"
cmp "$RUN_ROOT/$RUN_A/summary.jsonl" "$RUN_ROOT/$RUN_B/summary.jsonl"
"$PYTHON_BIN" scripts/analyze_scripted_run.py "$RUN_ROOT/$RUN_A"

echo "phase3_check_ok run_dir=$RUN_ROOT/$RUN_A"
