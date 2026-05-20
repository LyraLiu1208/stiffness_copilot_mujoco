from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.learned_stiffness_baseline import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
    evaluate_learned_stiffness_baseline,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate supervised learned stiffness against fixed low/high baselines.")
    parser.add_argument("policy", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--gain-config", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--approach-hold-steps", type=int, default=600)
    parser.add_argument("--descend-steps", type=int, default=1200)
    parser.add_argument("--insert-steps", type=int, default=1800)
    parser.add_argument("--final-hold-steps", type=int, default=400)
    parser.add_argument("--k-min", type=float, default=50.0)
    parser.add_argument("--k-max", type=float, default=200.0)
    parser.add_argument("--base-profile", type=str, default="stiff")
    parser.add_argument("--learned-only", action="store_true")
    parser.add_argument("--hole-xy-radius", type=float, default=0.001)
    parser.add_argument("--hole-yaw-max-deg", type=float, default=1.0)
    parser.add_argument("--teleop-noise-xy-amplitude", type=float, default=0.0002)
    parser.add_argument("--stiffness-smoothing-alpha", type=float, default=0.2)
    parser.add_argument("--stiffness-smoothing-eps", type=float, default=1e-8)
    parser.add_argument("--disable-stiffness-smoothing", action="store_true")
    args = parser.parse_args(argv)

    base = RolloutConfig()
    config = RolloutConfig(
        config_path=args.config or base.config_path,
        gain_config_path=args.gain_config or base.gain_config_path,
        approach_hold_steps=args.approach_hold_steps,
        descend_steps=args.descend_steps,
        insert_steps=args.insert_steps,
        final_hold_steps=args.final_hold_steps,
        approach_height=base.approach_height,
        descend_height=base.descend_height,
        insert_depth=base.insert_depth,
        site_name=base.site_name,
        print_every=0,
    )
    result = evaluate_learned_stiffness_baseline(
        policy_path=args.policy,
        episodes=args.episodes,
        seed=args.seed,
        config=config,
        output_root=args.output_root,
        run_id=args.run_id,
        include_fixed=not args.learned_only,
        k_min=args.k_min,
        k_max=args.k_max,
        base_profile=args.base_profile,
        hole_xy_radius=args.hole_xy_radius,
        hole_yaw_max_deg=args.hole_yaw_max_deg,
        teleop_noise_xy_amplitude=args.teleop_noise_xy_amplitude,
        stiffness_smoothing_alpha=args.stiffness_smoothing_alpha,
        stiffness_smoothing_eps=args.stiffness_smoothing_eps,
        stiffness_smoothing_enabled=not args.disable_stiffness_smoothing,
    )
    print(f"wrote: {result.output_dir}")
    for baseline, aggregate in result.aggregate.items():
        print(
            f"{baseline}: episodes={aggregate['episodes']} "
            f"contact={aggregate['contact_count']} "
            f"completion_like={aggregate['completion_like_count']} "
            f"mean_depth={aggregate['mean_final_depth']:.6f} "
            f"mean_lat={aggregate['mean_final_lateral_error']:.6f} "
            f"max_normal={aggregate['max_max_normal_force']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
