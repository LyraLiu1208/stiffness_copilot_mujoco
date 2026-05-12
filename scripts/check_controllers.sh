#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
PYTHON="${PYTHON:-/opt/anaconda3/bin/python3}"

"$PYTHON" -m compileall src scripts
"$PYTHON" scripts/run_pose_controller_free_space.py --steps 3000 --print-every 0
"$PYTHON" scripts/run_scripted_insertion.py --steps 30000 --print-every 0
"$PYTHON" scripts/run_fixed_impedance_free_space.py --steps 2000 --print-every 0

echo "controller_check_ok"
