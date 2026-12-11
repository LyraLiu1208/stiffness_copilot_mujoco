from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.robustness import make_controlled_contact_profile  # noqa: E402
from stiffness_copilot_mujoco.teleop.sigma7_residual_dataset import (  # noqa: E402
    DEFAULT_CONTROLLER_ID,
    DEFAULT_OUTPUT_ROOT,
    collect_sigma7_live_residual_dataset,
)
from stiffness_copilot_mujoco.teleop.sigma7_udp import (  # noqa: E402
    SIGMA7_TIMEOUT_MODE_HOLD_LAST_TARGET,
    SIGMA7_TIMEOUT_MODE_PAUSE,
    Sigma7TeleopConfig,
)


def _teleop_config_from_args(args: argparse.Namespace) -> Sigma7TeleopConfig:
    timeout_mode = SIGMA7_TIMEOUT_MODE_HOLD_LAST_TARGET if args.timeout_mode == "hold_last_target" else SIGMA7_TIMEOUT_MODE_PAUSE
    config = Sigma7TeleopConfig(
        deadband=float(args.deadband),
        max_target_velocity=float(args.max_target_velocity),
        timeout_seconds=float(args.packet_timeout_seconds),
        timeout_mode=timeout_mode,
        workspace_min_delta=tuple(float(v) for v in args.workspace_min_delta),
        workspace_max_delta=tuple(float(v) for v in args.workspace_max_delta),
        zero_on_first_packet=not bool(args.disable_auto_zero),
    )
    config.validate()
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect Track A residual-BC data with live Sigma.7 teleop while preserving the existing training schema."
    )
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=None, help="Legacy alias for --collection-seed.")
    parser.add_argument("--collection-seed", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-stride", type=int, default=50)
    parser.add_argument("--save-rgb", action="store_true")
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--image-stride", type=int, default=50)
    parser.add_argument("--max-rgb-episodes", type=int, default=None)
    parser.add_argument("--renderer-mode", choices=("native", "legacy_debug_only"), default="native")
    parser.add_argument("--label-neighbors", type=int, default=32)
    parser.add_argument("--knn-block-size", type=int, default=1024)
    parser.add_argument("--label-k-min", type=float, default=300.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--label-k-max", type=float, default=600.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--baseline-k", type=float, default=600.0)
    parser.add_argument("--diagnostic-k-min", type=float, default=300.0)
    parser.add_argument("--diagnostic-k-max", type=float, default=900.0)
    parser.add_argument("--l21-coupling-percentile", type=float, default=95.0)
    parser.add_argument("--scenario", type=str, default="circle", help="Track A scenario identifier.")
    parser.add_argument("--controller-id", type=str, default=None, help="Select the fixed controller_id used during collection.")
    parser.add_argument(
        "--controllers-yaml",
        type=Path,
        default=ROOT / "configs" / "track_a_controllers.yaml",
        help="Track A controller registry used to validate controller_id.",
    )
    parser.add_argument(
        "--controller-profile",
        type=str,
        default=DEFAULT_CONTROLLER_ID,
        help="Fixed controller used during Sigma.7 collection. Defaults to track_a_c600.",
    )
    parser.add_argument(
        "--contact-profile",
        type=str,
        default="legacy_randomized",
        help="Select the legacy randomized profile or a scenario-specific controlled contact profile name.",
    )
    parser.add_argument("--hole-xy-radius", type=float, default=0.02)
    parser.add_argument("--fixed-teleop-noise-xy-amplitude", type=float, default=0.0010)
    parser.add_argument("--fixed-teleop-noise-cycles", type=float, default=1.0)
    parser.add_argument("--fixed-teleop-noise-phase-x", type=float, default=0.0)
    parser.add_argument("--fixed-teleop-noise-phase-y", type=float, default=1.5707963267948966)
    parser.add_argument("--fixed-clearance-delta", type=float, default=-0.0003)
    parser.add_argument("--fixed-friction-scale", type=float, default=1.15)
    parser.add_argument("--fixed-peg-tilt-x", type=float, default=0.0087)
    parser.add_argument("--fixed-peg-tilt-y", type=float, default=-0.0087)
    parser.add_argument("--fixed-hole-yaw-offset", type=float, default=0.0)
    parser.add_argument("--contact-condition-name", type=str, default=None)
    parser.add_argument("--synthetic-input", action="store_true")
    parser.add_argument("--packet-host", type=str, default="0.0.0.0")
    parser.add_argument("--packet-port", type=int, default=5005)
    parser.add_argument("--deadband", type=float, default=0.0005)
    parser.add_argument("--max-target-velocity", type=float, default=0.05)
    parser.add_argument("--packet-timeout-seconds", type=float, default=0.25)
    parser.add_argument("--timeout-mode", choices=("hold_last_target", "pause"), default="hold_last_target")
    parser.add_argument("--workspace-min-delta", type=float, nargs=3, default=(-0.03, -0.03, -0.03))
    parser.add_argument("--workspace-max-delta", type=float, nargs=3, default=(0.03, 0.03, 0.03))
    parser.add_argument("--disable-auto-zero", action="store_true")
    parser.add_argument("--operator", type=str, default=getpass.getuser())
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-realtime", action="store_true")
    args = parser.parse_args(argv)

    if args.save_rgb and args.renderer_mode != "native":
        raise ValueError("Active image dataset collection requires --renderer-mode native.")

    collection_seed = args.collection_seed if args.collection_seed is not None else (args.seed if args.seed is not None else 2000)
    teleop_config = _teleop_config_from_args(args)

    controlled_contact_profile = None
    profile_name = None
    if args.contact_profile != "legacy_randomized":
        controlled_contact_profile = make_controlled_contact_profile(
            profile_name=args.contact_profile,
            contact_condition_name=args.contact_condition_name,
            hole_xy_radius=args.hole_xy_radius,
            teleop_noise_xy_amplitude=args.fixed_teleop_noise_xy_amplitude,
            teleop_noise_cycles=args.fixed_teleop_noise_cycles,
            teleop_noise_phase_x=args.fixed_teleop_noise_phase_x,
            teleop_noise_phase_y=args.fixed_teleop_noise_phase_y,
            clearance_delta=args.fixed_clearance_delta,
            friction_scale=args.fixed_friction_scale,
            peg_tilt_x=args.fixed_peg_tilt_x,
            peg_tilt_y=args.fixed_peg_tilt_y,
            hole_yaw_offset=args.fixed_hole_yaw_offset,
        )
        profile_name = args.contact_profile

    result = collect_sigma7_live_residual_dataset(
        episodes=args.episodes,
        seed=collection_seed,
        output_root=args.output_root,
        sample_stride=args.sample_stride,
        save_rgb=args.save_rgb,
        camera_name=args.camera_name,
        image_width=args.image_width,
        image_height=args.image_height,
        image_stride=args.image_stride,
        max_rgb_episodes=args.max_rgb_episodes,
        renderer_mode=args.renderer_mode,
        controller_id=args.controller_id,
        controllers_yaml=args.controllers_yaml,
        controller_profile=args.controller_profile,
        scenario_id=args.scenario,
        profile_name=profile_name,
        controlled_contact_profile=controlled_contact_profile,
        label_neighbors=args.label_neighbors,
        knn_block_size=args.knn_block_size,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        baseline_k=args.baseline_k,
        diagnostic_k_min=args.diagnostic_k_min,
        diagnostic_k_max=args.diagnostic_k_max,
        l21_coupling_percentile=args.l21_coupling_percentile,
        synthetic_input=bool(args.synthetic_input),
        packet_host=args.packet_host,
        packet_port=args.packet_port,
        operator=args.operator,
        realtime=not bool(args.no_realtime),
        max_steps=args.max_steps,
        teleop_config=teleop_config,
    )
    summary = json.loads(result.collection_summary.read_text(encoding="utf-8"))
    print("")
    print("collection complete")
    print(f"output_dir: {result.output_dir}")
    print(f"raw_dataset: {result.raw_dataset}")
    print(f"eligible_dataset: {result.eligible_dataset}")
    print(f"teleop_trace: {result.teleop_trace}")
    print(f"episode_csv: {result.episode_csv}")
    print(f"episode_specs: {result.episode_specs}")
    print(f"frozen_paired_episode_specs: {result.frozen_episode_specs}")
    print(f"frozen_train_val_split: {result.frozen_split}")
    print(f"success/failure: {summary['successes']}/{summary['failures']}")
    print(f"eligible/quarantined: {summary['eligible_episodes']}/{summary['quarantined_episodes']}")
    print(f"eligible_contact_fraction: {summary['eligible_contact_fraction']:.6f}")
    print(f"catastrophic_episodes: {summary['catastrophic_episodes']}")
    print(f"solver_spike_suspicious_episodes: {summary['solver_spike_suspicious_episodes']}")
    print(f"raw/eligible_samples: {summary['raw_samples']}/{summary['eligible_samples']}")
    print(f"runtime_seconds: {summary['runtime_seconds']:.3f}")
    print(f"collection_seed: {summary.get('collection_seed', collection_seed)}")
    print(f"split_seed: {summary.get('split_seed')}")
    print(f"stop_reason: {summary.get('stop_reason')}")
    print(f"validation: {summary['validation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
