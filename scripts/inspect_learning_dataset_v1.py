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


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
    }


def inspect_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    validate_learning_dataset(arrays, metadata)

    contact = arrays["contact_state"]
    in_contact = contact[:, 0] > 0.5
    normal_force = contact[:, 1]
    tangential_force = contact[:, 2]
    normal_norm = np.linalg.norm(contact[:, 6:9], axis=1)
    penetration = contact[:, 9]
    contact_velocity = contact[:, 10]
    episode_ids, episode_counts = np.unique(arrays["episode_id"], return_counts=True)
    stiffness_targets, stiffness_counts = np.unique(arrays["stiffness_target"], axis=0, return_counts=True)

    report = {
        "path": str(path),
        "num_episodes": int(len(episode_ids)),
        "num_samples": int(arrays["state"].shape[0]),
        "state_dim": int(arrays["state"].shape[1]),
        "action_dim": int(arrays["action"].shape[1]),
        "contact_dim": int(contact.shape[1]),
        "contact_ratio": float(np.mean(in_contact)),
        "normal_force": _stats(normal_force),
        "normal_force_contact_only": _stats(normal_force[in_contact]),
        "tangential_force": _stats(tangential_force),
        "penetration_depth": _stats(penetration),
        "contact_velocity": _stats(contact_velocity),
        "contact_normal_norm_contact_only": _stats(normal_norm[in_contact]),
        "reward_proxy": _stats(arrays["reward_proxy"]),
        "episode_length": _stats(episode_counts),
        "stiffness_targets": [
            {"target": target.tolist(), "count": int(count)}
            for target, count in zip(stiffness_targets, stiffness_counts, strict=True)
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if np.any(in_contact) and np.max(np.abs(normal_norm[in_contact] - 1.0)) > 1e-5:
        raise RuntimeError("Contact normal norm is not approximately 1 for contact samples.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect learning dataset v1 statistics.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)
    inspect_dataset(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
