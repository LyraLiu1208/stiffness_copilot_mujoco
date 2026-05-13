#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
PYTHON="${PYTHON:-/opt/anaconda3/bin/python3}"

"$PYTHON" -m compileall src scripts
bash scripts/check_phase4_contact_validation.sh
bash scripts/check_learning_pipeline.sh

echo "current_pipeline_check_ok"
