from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_training import DEFAULT_OUTPUT_ROOT, train_residual_bc  # noqa: E402
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


def parse_hidden_dims(value: str) -> tuple[int, ...]:
    dims = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError("hidden dims must be a comma-separated list of positive integers.")
    return dims


def default_output_for_dataset(dataset: Path, *, run_name_suffix: str | None = None) -> Path:
    try:
        with np.load(dataset, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
        scene = metadata.get("scene", "unknown")
        setting_id = metadata.get("setting_id") or metadata.get("difficulty", "unknown")
        episodes = metadata.get("num_episodes", "unknown")
        suffix = f"_{run_name_suffix}" if run_name_suffix else ""
        return DEFAULT_OUTPUT_ROOT / f"{setting_id}_{episodes}ep{suffix}_policy.npz"
    except Exception:
        suffix = f"_{run_name_suffix}" if run_name_suffix else ""
        return DEFAULT_OUTPUT_ROOT / f"residual_bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}{suffix}.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train residual BC stiffness policy.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--scene", choices=scene_names(), default=None, help="Recorded in logs only; dataset metadata remains authoritative.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--active-dims", type=str, default=None, help="Active dims are fixed by dataset metadata; kept for command symmetry.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=None, help="Legacy alias for one hidden layer.")
    parser.add_argument("--hidden-dims", type=parse_hidden_dims, default=(64,))
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-patience", type=int, default=None)
    parser.add_argument("--loss", choices=("mse", "huber"), default="mse")
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--contact-weight", type=float, default=0.0)
    parser.add_argument("--force-weight", type=float, default=0.0)
    parser.add_argument("--insert-weight", type=float, default=0.0)
    parser.add_argument("--free-delta-penalty", type=float, default=0.0)
    parser.add_argument("--failure-episode-weight", type=float, default=1.0)
    parser.add_argument("--label-gate", type=Path, default=None)
    parser.add_argument("--run-name-suffix", type=str, default=None)
    args = parser.parse_args(argv)
    output = args.output or default_output_for_dataset(args.dataset, run_name_suffix=args.run_name_suffix)
    train_residual_bc(
        args.dataset,
        output,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        hidden_dims=(args.hidden_dim,) if args.hidden_dim is not None else args.hidden_dims,
        lr=args.lr,
        seed=args.seed,
        validation_patience=args.validation_patience,
        loss=args.loss,
        huber_delta=args.huber_delta,
        contact_weight=args.contact_weight,
        force_weight=args.force_weight,
        insert_weight=args.insert_weight,
        free_delta_penalty=args.free_delta_penalty,
        failure_episode_weight=args.failure_episode_weight,
        label_gate_path=args.label_gate,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
