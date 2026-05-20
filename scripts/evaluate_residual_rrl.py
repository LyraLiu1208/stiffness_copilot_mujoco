from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.residual_rrl import evaluate_residual_rrl  # noqa: E402
from stiffness_copilot_mujoco.robustness import difficulty_names  # noqa: E402
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate residual RRL policy against fixed and residual BC baselines.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--difficulty", choices=difficulty_names(), default="medium")
    parser.add_argument("--bc-policy", type=Path, required=True)
    parser.add_argument("--rrl-policy", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--catastrophic-force-threshold", type=float, default=1000.0)
    parser.add_argument("--low-force-success-threshold", type=float, default=200.0)
    parser.add_argument("--control-stride", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional MuJoCo step cap for smoke tests.")
    parser.add_argument("--skip-fixed", action="store_true")
    args = parser.parse_args(argv)

    kwargs = {"output_root": args.output_root} if args.output_root is not None else {}
    result = evaluate_residual_rrl(
        scene=args.scene,
        difficulty=args.difficulty,
        bc_policy_path=args.bc_policy,
        rrl_policy_path=args.rrl_policy,
        episodes=args.episodes,
        seed=args.seed,
        gain_config=args.gain_config,
        run_id=args.run_id,
        catastrophic_force_threshold=args.catastrophic_force_threshold,
        low_force_success_threshold=args.low_force_success_threshold,
        control_stride=args.control_stride,
        max_steps=args.max_steps,
        include_fixed=not args.skip_fixed,
        **kwargs,
    )
    print(f"wrote: {result.output_dir}")
    for name, aggregate in result.aggregate.items():
        print(f"{name}: {aggregate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
