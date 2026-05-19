from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig, run_fixed_stiffness_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402
from stiffness_copilot_mujoco.visualization.live_fixed_baseline import LiveViewerCallback  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one residual-BC base controller episode.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--xy-offset", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--base-profile", type=str, default=None)
    parser.add_argument("--print-every", type=int, default=250)
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args(argv)

    spec = get_scene_spec(args.scene)
    profile = args.base_profile or spec.base_profile
    loaded_profile, gains = load_task_space_impedance_gains(args.gain_config, profile)
    base_config = RolloutConfig()
    config = RolloutConfig(
        config_path=spec.config_path,
        gain_config_path=args.gain_config,
        approach_hold_steps=base_config.approach_hold_steps,
        descend_steps=base_config.descend_steps,
        insert_steps=base_config.insert_steps,
        final_hold_steps=base_config.final_hold_steps,
        approach_height=base_config.approach_height,
        descend_height=base_config.descend_height,
        insert_depth=base_config.insert_depth,
        site_name=base_config.site_name,
        print_every=0 if args.visualize else args.print_every,
        max_steps=int(args.duration / 0.002) if args.duration is not None else None,
    )
    callback = LiveViewerCallback(print_every=args.print_every) if args.visualize else None
    try:
        summary = run_fixed_stiffness_episode(
            baseline="base",  # type: ignore[arg-type]
            seed=args.seed,
            xy_offset=np.asarray(args.xy_offset, dtype=float),
            config=config,
            gains=gains,
            profile=loaded_profile,
            step_callback=callback,
        )
    finally:
        if callback is not None:
            callback.close()
    print(
        f"scene={args.scene} profile={summary.profile} success={summary.completion_like} "
        f"depth={summary.final_depth:.6f} lat={summary.final_lateral_error:.6f} "
        f"contact={summary.contact_detected} max_normal={summary.max_normal_force:.3f} "
        f"torque_saturation={summary.torque_saturation_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
