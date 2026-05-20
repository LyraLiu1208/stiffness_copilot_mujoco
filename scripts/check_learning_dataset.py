from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stiffness_copilot_mujoco.learning.dataset_schema import validate_learning_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a learning dataset NPZ file.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)

    with np.load(args.dataset, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else None
    validate_learning_dataset(arrays, metadata)
    print(f"valid: {args.dataset}")
    print(f"samples={arrays['state'].shape[0]} task_state_dim={arrays['task_state'].shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
