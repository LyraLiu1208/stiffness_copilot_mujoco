#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
PYTHON="${PYTHON:-/opt/anaconda3/bin/python3}"
RUN_ID="phase4_contact_check_$$"
RUN_DIR="$ROOT/artifacts/phase4_validation/$RUN_ID"

"$PYTHON" -m compileall src scripts
"$PYTHON" scripts/run_fixed_impedance_free_space.py --steps 2000 --print-every 0
"$PYTHON" scripts/run_fixed_impedance_contact_validation.py \
  --run-id "$RUN_ID" \
  --case centered \
  --case large_lateral_offset \
  --approach-hold-steps 600 \
  --descend-steps 1200 \
  --insert-steps 1800 \
  --final-hold-steps 400 \
  --jam-window-steps 300 \
  --print-every 0
"$PYTHON" scripts/check_phase4_validation_schema.py "$RUN_DIR"
"$PYTHON" scripts/analyze_phase4_validation.py "$RUN_DIR" >/dev/null

echo "phase4_contact_validation_check_ok run_dir=$RUN_DIR"
