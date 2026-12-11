from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.augmented_residual_stiffness import (  # noqa: E402
    AUGMENTED_OBS_KEY,
    SCHEMA_VERSION,
    augmented_feature_names,
    build_augmented_observations,
)
from stiffness_copilot_mujoco.learning.residual_dataset import validate_residual_dataset  # noqa: E402


def default_output_for_dataset(dataset: Path, *, history_steps: int) -> Path:
    with np.load(dataset, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    scene = metadata.get("scene", "unknown")
    setting_id = metadata.get("setting_id") or metadata.get("difficulty", "unknown")
    episodes = metadata.get("num_episodes", "unknown")
    seed = metadata.get("seed", "unknown")
    return ROOT / "artifacts" / "datasets" / "residual_bc_augmented" / f"{setting_id}_{episodes}ep_seed{seed}_history{history_steps}_residual_bc.npz"


def build_dataset(dataset: Path, output: Path, *, history_steps: int) -> Path:
    validate_residual_dataset(dataset)
    with np.load(dataset, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    contact_state = np.asarray(arrays["contact_state"], dtype=float)
    augmented_obs = build_augmented_observations(
        task_state=np.asarray(arrays["task_state"], dtype=float),
        normal_force=contact_state[:, 1],
        contact_flag=contact_state[:, 0] > 0.5,
        residual_group_target=np.asarray(arrays["residual_group_target"], dtype=float),
        episode_id=np.asarray(arrays["episode_id"], dtype=int),
        history_steps=history_steps,
    )
    if not np.all(np.isfinite(augmented_obs)):
        raise ValueError("augmented_obs contains non-finite values.")
    output.parent.mkdir(parents=True, exist_ok=True)
    updated_metadata = dict(metadata)
    updated_metadata.update(
        {
            "schema_version": SCHEMA_VERSION,
            "source_schema_version": metadata.get("schema_version"),
            "source_dataset": str(dataset),
            "source_task_state_dim": int(arrays["task_state"].shape[1]),
            "augmented_obs_dim": int(augmented_obs.shape[1]),
            "history_steps": int(history_steps),
            "feature_set": augmented_feature_names(
                task_state_dim=int(arrays["task_state"].shape[1]),
                residual_dim=int(arrays["residual_group_target"].shape[1]),
            ),
            "previous_residual_training_source": "residual_group_target",
        }
    )
    arrays[AUGMENTED_OBS_KEY] = augmented_obs
    np.savez_compressed(output, **arrays, metadata=json.dumps(updated_metadata, sort_keys=True))
    with np.load(output, allow_pickle=False) as check:
        if AUGMENTED_OBS_KEY not in check.files:
            raise RuntimeError("Failed to write augmented_obs.")
        if check[AUGMENTED_OBS_KEY].shape[0] != arrays["task_state"].shape[0]:
            raise RuntimeError("augmented_obs sample count mismatch.")
    print(
        json.dumps(
            {
                "dataset": str(dataset),
                "output": str(output),
                "samples": int(augmented_obs.shape[0]),
                "augmented_obs_dim": int(augmented_obs.shape[1]),
                "history_steps": int(history_steps),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build temporal/contact-aware augmented residual BC dataset view.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--history-steps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or default_output_for_dataset(args.dataset, history_steps=args.history_steps)
    build_dataset(args.dataset, output, history_steps=args.history_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
