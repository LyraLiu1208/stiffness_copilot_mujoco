from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.dataset_schema import validate_learning_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate learning dataset v1 NPZ.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)

    with np.load(args.dataset, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    validate_learning_dataset(arrays, metadata)
    print(
        f"learning_dataset_ok path={args.dataset} "
        f"episodes={metadata['num_episodes']} samples={metadata['num_samples']} "
        f"state_dim={metadata['state_dim']} action_dim={metadata['action_dim']} contact_dim={metadata['contact_dim']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
