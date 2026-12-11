#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.controller_condition_calibration import (  # noqa: E402
    CALIBRATION_OUTPUT_ROOT,
    evaluate_controller_condition_calibration,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate Track A controller and contact-condition roles under the shared global-hole fixed-contact task distribution.",
    )
    parser.add_argument("--scene", default="circle")
    parser.add_argument("--setting", default="circle_calibrated_v1")
    parser.add_argument("--profile-name", default="circle_calibrated_v1_global_hole_fixed_contact")
    parser.add_argument("--contact-condition-name", default="light")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9200)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--output-root", type=Path, default=CALIBRATION_OUTPUT_ROOT)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--controller-candidate-set", choices=("current", "full"), default="full")
    parser.add_argument("--condition-sweep", action="store_true", default=False)
    parser.add_argument("--trace-stride", type=int, default=0)
    parser.add_argument("--smoothing-alpha", type=float, default=0.2)
    parser.add_argument("--policy-update-period-steps", type=int, default=6)
    parser.add_argument("--hold-between-updates", action="store_true", default=True)
    parser.add_argument("--disable-hold-between-updates", action="store_true")
    parser.add_argument("--hole-xy-radius", type=float, default=0.02)
    parser.add_argument("--fixed-teleop-noise-xy-amplitude", type=float, default=0.0010)
    parser.add_argument("--fixed-teleop-noise-cycles", type=float, default=1.0)
    parser.add_argument("--fixed-teleop-noise-phase-x", type=float, default=0.0)
    parser.add_argument("--fixed-teleop-noise-phase-y", type=float, default=1.5707963267948966)
    parser.add_argument("--fixed-clearance-delta", type=float, default=-0.0004)
    parser.add_argument("--fixed-friction-scale", type=float, default=1.15)
    parser.add_argument("--fixed-peg-tilt-x", type=float, default=0.0087)
    parser.add_argument("--fixed-peg-tilt-y", type=float, default=-0.0087)
    parser.add_argument("--fixed-hole-yaw-offset", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.disable_hold_between_updates:
        args.hold_between_updates = False

    result = evaluate_controller_condition_calibration(
        scene=args.scene,
        setting=args.setting,
        profile_name=args.profile_name,
        contact_condition_name=args.contact_condition_name,
        episodes=args.episodes,
        seed=args.seed,
        renderer_mode=args.renderer_mode,
        output_root=args.output_root,
        gain_config=args.gain_config,
        controller_candidate_set=args.controller_candidate_set,
        include_condition_sweep=bool(args.condition_sweep),
        trace_stride=args.trace_stride,
        smoothing_alpha=args.smoothing_alpha,
        policy_update_period_steps=args.policy_update_period_steps,
        hold_between_updates=bool(args.hold_between_updates),
        dry_run=bool(args.dry_run),
        hole_xy_radius=args.hole_xy_radius,
        fixed_teleop_noise_xy_amplitude=args.fixed_teleop_noise_xy_amplitude,
        fixed_teleop_noise_cycles=args.fixed_teleop_noise_cycles,
        fixed_teleop_noise_phase_x=args.fixed_teleop_noise_phase_x,
        fixed_teleop_noise_phase_y=args.fixed_teleop_noise_phase_y,
        fixed_clearance_delta=args.fixed_clearance_delta,
        fixed_friction_scale=args.fixed_friction_scale,
        fixed_peg_tilt_x=args.fixed_peg_tilt_x,
        fixed_peg_tilt_y=args.fixed_peg_tilt_y,
        fixed_hole_yaw_offset=args.fixed_hole_yaw_offset,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
