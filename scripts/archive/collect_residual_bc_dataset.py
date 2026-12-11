from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_dataset import collect_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect residual BC stiffness-label dataset.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=20)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--controllers-yaml", type=Path, default=ROOT / "configs" / "track_a_controllers.yaml")
    parser.add_argument("--controller-id", type=str, default=None)
    parser.add_argument("--base-profile", type=str, default=None)
    parser.add_argument("--active-dims", type=str, default=None)
    parser.add_argument("--residual-bound", type=float, default=None)
    parser.add_argument("--label-neighbors", type=int, default=32)
    parser.add_argument("--knn-block-size", type=int, default=1024)
    parser.add_argument("--label-k-min", type=float, default=300.0)
    parser.add_argument("--label-k-max", type=float, default=600.0)
    args = parser.parse_args(argv)
    output = collect_residual_dataset(
        scene=args.scene,
        output_path=args.output,
        episodes=args.episodes,
        seed=args.seed,
        sample_stride=args.sample_stride,
        gain_config=args.gain_config,
        controllers_yaml=args.controllers_yaml,
        controller_id=args.controller_id,
        base_profile=args.base_profile,
        active_dims=args.active_dims,
        residual_bound=args.residual_bound,
        label_neighbors=args.label_neighbors,
        knn_block_size=args.knn_block_size,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
    )
    print(f"wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
