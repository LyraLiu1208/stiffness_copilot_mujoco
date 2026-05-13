#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
PYTHON="${PYTHON:-/opt/anaconda3/bin/python3}"
DATASET="$ROOT/artifacts/datasets/learning_v1/learning_v1_check.npz"
MODEL="$ROOT/artifacts/models/supervised_baseline/supervised_baseline_v1_check.npz"

"$PYTHON" -m compileall src scripts
"$PYTHON" scripts/check_contact_state.py
"$PYTHON" scripts/collect_learning_dataset_v1.py \
  --output "$DATASET" \
  --episodes 6 \
  --sample-stride 40 \
  --approach-steps 300 \
  --descend-steps 600 \
  --insert-steps 900 \
  --hold-steps 200
"$PYTHON" scripts/check_learning_dataset_v1.py "$DATASET"
"$PYTHON" scripts/inspect_learning_dataset_v1.py "$DATASET" >/dev/null
"$PYTHON" scripts/train_supervised_baseline.py "$DATASET" --output "$MODEL" --epochs 30 --hidden-dim 32 --lr 0.01

echo "learning_pipeline_check_ok dataset=$DATASET model=$MODEL"
