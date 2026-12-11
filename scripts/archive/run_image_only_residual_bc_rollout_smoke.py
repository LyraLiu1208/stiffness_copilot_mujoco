from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.shared_protocol_adapter import SharedEpisodeMetadata, write_shared_protocol_outputs  # noqa: E402
from stiffness_copilot_mujoco.controllers.impedance import TRACK_A_BASELINE_CONTROLLER_PROFILE  # noqa: E402
from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    get_robustness_preset,
    make_controlled_contact_profile,
    sample_controlled_contact_perturbations,
    sample_robustness_perturbations,
)
from stiffness_copilot_mujoco.controllers.stiffness_command_smoothing import StiffnessCommandSmoothingConfig  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402
from stiffness_copilot_mujoco.rollouts.vision_residual_bc import (  # noqa: E402
    VisionImageOnlyResidualBCEpisodeSummary,
    load_image_only_residual_bc_policy,
    run_image_only_residual_bc_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_vision_image_only_rollout_smoke"


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], *, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summary_aggregate(summaries: list[VisionImageOnlyResidualBCEpisodeSummary]) -> dict[str, object]:
    if not summaries:
        return {"episode_count": 0}
    residual_preds = np.array([row.mean_residual_pred for row in summaries], dtype=float)
    residual_after_bounds = np.array([row.mean_residual_after_bound for row in summaries], dtype=float)
    max_abs_bounds = np.array([row.max_abs_residual_after_bound for row in summaries], dtype=float)
    max_abs_preds = np.array([row.max_abs_residual_pred for row in summaries], dtype=float)
    steps = np.array([row.steps for row in summaries], dtype=int)
    return {
        "episode_count": int(len(summaries)),
        "step_count_mean": float(np.mean(steps)),
        "step_count_max": int(np.max(steps)),
        "mean_residual_pred": float(np.mean(residual_preds)),
        "max_abs_residual_pred": float(np.max(max_abs_preds)),
        "mean_residual_after_bound": float(np.mean(residual_after_bounds)),
        "max_abs_residual_after_bound": float(np.max(max_abs_bounds)),
        "renderer_modes": sorted({row.renderer_mode for row in summaries}),
        "fallback_used": bool(any(row.fallback_used for row in summaries)),
        "policy_input_type": "rgb_only",
        "uses_privileged_state_for_policy": False,
        "smoke_only": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a one-episode image-only residual BC rollout smoke.")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scene", choices=scene_names(), default="circle")
    parser.add_argument("--setting", type=str, default="circle_calibrated_v1")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--renderer-mode", choices=("native", "legacy_debug_only"), default="native")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument(
        "--base-profile",
        type=str,
        default=TRACK_A_BASELINE_CONTROLLER_PROFILE,
        help="Select the fixed task-space baseline profile used during rollout smoke.",
    )
    parser.add_argument("--write-shared-protocol", action="store_true")
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument(
        "--contact-profile",
        choices=("legacy_randomized", "circle_calibrated_v1_global_hole_fixed_contact"),
        default="legacy_randomized",
        help="Use legacy randomized perturbations or the new controlled global-hole profile.",
    )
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
    parser.add_argument("--contact-condition-name", type=str, default=None)
    parser.add_argument("--enable-stiffness-smoothing", action="store_true")
    parser.add_argument("--stiffness-smoothing-method", choices=("diagonal_ema", "log_spd_ema"), default="diagonal_ema")
    parser.add_argument("--stiffness-smoothing-alpha", type=float, default=0.2)
    parser.add_argument("--stiffness-policy-update-period-steps", type=int, default=6)
    parser.add_argument("--disable-stiffness-hold-between-updates", action="store_true")
    args = parser.parse_args(argv)

    spec = get_scene_spec(args.scene)
    preset = get_robustness_preset(args.scene)
    if preset.setting_id != args.setting:
        raise ValueError(f"--setting must match the scene robustness preset: expected {preset.setting_id!r}, observed {args.setting!r}.")
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be positive when provided.")
    if args.renderer_mode != "native":
        raise ValueError("Active image-only rollout smoke requires --renderer-mode native.")

    policy = load_image_only_residual_bc_policy(args.policy)
    policy_metadata = dict(policy.metadata)
    expected_camera = str(policy_metadata.get("camera_name"))
    expected_width = int(policy_metadata.get("image_width"))
    expected_height = int(policy_metadata.get("image_height"))
    expected_renderer_mode = str(policy_metadata.get("renderer_mode"))
    expected_fallback_used = bool(policy_metadata.get("fallback_used", False) or expected_renderer_mode != "mujoco_native")
    if args.camera_name != expected_camera:
        raise ValueError(f"Camera mismatch: policy expects {expected_camera!r}, observed {args.camera_name!r}.")
    if args.image_width != expected_width or args.image_height != expected_height:
        raise ValueError(
            "Image resolution mismatch: "
            f"policy expects {(expected_width, expected_height)}, observed {(args.image_width, args.image_height)}."
        )
    if expected_renderer_mode != "mujoco_native" or expected_fallback_used:
        raise ValueError(
            "Active image-only rollout smoke requires a native-rendered policy artifact. "
            f"Observed renderer_mode={expected_renderer_mode!r}, fallback_used={expected_fallback_used!r}."
        )

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    config = RolloutConfig(
        config_path=spec.config_path,
        gain_config_path=args.gain_config,
        max_steps=args.max_steps,
    )
    if args.contact_profile == "legacy_randomized":
        perturbations = sample_robustness_perturbations(
            scene=args.scene,
            episodes=args.episodes,
            seed=args.seed,
            preset=preset,
        )
    else:
        controlled_contact_profile = make_controlled_contact_profile(
            profile_name="circle_calibrated_v1_global_hole_fixed_contact",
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
        perturbations = sample_controlled_contact_perturbations(
            episodes=args.episodes,
            seed=args.seed,
            profile=controlled_contact_profile,
        )
    xy = np.zeros(2, dtype=float)
    stiffness_smoothing = StiffnessCommandSmoothingConfig(
        enabled=bool(args.enable_stiffness_smoothing),
        method=str(args.stiffness_smoothing_method),
        alpha=float(args.stiffness_smoothing_alpha),
        policy_update_period_steps=int(args.stiffness_policy_update_period_steps),
        hold_between_updates=not bool(args.disable_stiffness_hold_between_updates),
    )
    episode_summaries: list[VisionImageOnlyResidualBCEpisodeSummary] = []
    step_rows: list[dict[str, object]] = []
    for episode_id, perturbation in enumerate(perturbations):
        summary = run_image_only_residual_bc_episode(
            policy=policy,
            policy_path=args.policy,
            seed=args.seed,
            xy_offset=xy,
            config=config,
            episode_id=episode_id,
            base_profile=args.base_profile,
            perturbation=perturbation,
            camera_name=args.camera_name,
            image_width=args.image_width,
            image_height=args.image_height,
            renderer_mode=args.renderer_mode,
            stiffness_smoothing=stiffness_smoothing,
        )
        episode_summaries.append(summary)
        step_rows.extend(summary.full_trace)

    row_fields = [
        "episode",
        "step",
        "time",
        "phase",
        "depth",
        "lateral_error",
        "residual_pred",
        "residual_after_bound",
        "group_delta",
        "theta_delta",
        "theta",
        "stiffness_x",
        "stiffness_y",
        "stiffness_z",
        "stiffness_command_x",
        "stiffness_command_y",
        "stiffness_command_z",
        "normal_force",
        "contact_state",
        "smoothing_update_applied",
        "smoothing_hold_applied",
        "renderer_mode",
        "fallback_used",
        "policy_input_type",
        "uses_privileged_state_for_policy",
        "policy_camera_name",
    ]
    _write_csv(output_root / "vision_rollout_step_trace.csv", step_rows, fieldnames=row_fields)
    aggregate = _summary_aggregate(episode_summaries)
    summary_payload = {
        "status": "passed",
        "smoke_only": True,
        "policy_metadata_check_passed": True,
        "policy_path": str(args.policy),
        "scene": args.scene,
        "setting": args.setting,
        "episodes": int(args.episodes),
        "seed": int(args.seed),
        "camera_name": args.camera_name,
        "image_width": int(args.image_width),
        "image_height": int(args.image_height),
        "output_root": str(output_root),
        "max_steps": int(args.max_steps) if args.max_steps is not None else None,
        "policy_metadata": policy_metadata,
        "aggregate": aggregate,
        "episodes_detail": [summary.to_dict() for summary in episode_summaries],
        "step_trace_rows": int(len(step_rows)),
        "policy_input_type": "rgb_only",
        "uses_privileged_state_for_policy": False,
        "fallback_used": aggregate["fallback_used"],
        "contact_profile": args.contact_profile,
        "contact_condition_name": args.contact_condition_name,
        "stiffness_smoothing": stiffness_smoothing.to_dict(simulation_dt_seconds=0.002),
    }

    shared_protocol_dir = None
    if args.write_shared_protocol:
        shared_protocol_dir = output_root / "shared_protocol"
        shared_episodes = [
            (
                {
                    **summary.to_dict(),
                    "full_trace": summary.full_trace,
                },
                SharedEpisodeMetadata(
                    run_id="track_a_vision_image_only_rollout_smoke",
                    method="image_only_residual_bc_rollout_smoke",
                    track="track_a",
                    policy_id=args.policy.name,
                    geometry=args.scene,
                    setting_id=args.setting,
                    seed=args.seed,
                    episode_id=summary.episode_id,
                    initial_perturbation=summary.perturbation,
                    notes="Runtime integration smoke; no performance claim.",
                ),
            )
            for summary in episode_summaries
        ]
        shared_result = write_shared_protocol_outputs(shared_episodes, shared_protocol_dir, dt=0.001)
        summary_payload["shared_protocol"] = shared_result

    metadata_payload = {
        "policy_path": str(args.policy),
        "policy_metadata": policy_metadata,
        "policy_metadata_checks": {
            "method_name": policy_metadata.get("method_name"),
            "input_mode": policy_metadata.get("input_mode"),
            "uses_task_state_input": policy_metadata.get("uses_task_state_input"),
            "uses_contact_force_input": policy_metadata.get("uses_contact_force_input"),
            "uses_clearance_input": policy_metadata.get("uses_clearance_input"),
            "uses_trajectory_phase_input": policy_metadata.get("uses_trajectory_phase_input"),
            "output_space": policy_metadata.get("output_space"),
            "output_dim": policy_metadata.get("output_dim"),
            "residual_bound": policy_metadata.get("residual_bound"),
            "is_residual_policy": policy_metadata.get("is_residual_policy"),
            "is_full_stiffness_policy": policy_metadata.get("is_full_stiffness_policy"),
            "renderer_mode": policy_metadata.get("renderer_mode"),
            "fallback_used": policy_metadata.get("fallback_used", False),
        },
        "camera_name": args.camera_name,
        "image_width": int(args.image_width),
        "image_height": int(args.image_height),
        "renderer_modes": aggregate["renderer_modes"],
        "renderer_mode": args.renderer_mode,
        "fallback_used": aggregate["fallback_used"],
        "policy_input_type": "rgb_only",
        "uses_privileged_state_for_policy": False,
        "smoke_only": True,
        "policy_metadata_check_passed": True,
        "shared_protocol_written": bool(args.write_shared_protocol),
        "shared_protocol_dir": str(shared_protocol_dir) if shared_protocol_dir is not None else None,
        "run_config": {
            "scene": args.scene,
            "setting": args.setting,
            "episodes": int(args.episodes),
            "seed": int(args.seed),
            "max_steps": int(args.max_steps) if args.max_steps is not None else None,
            "camera_name": args.camera_name,
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "renderer_mode": args.renderer_mode,
            "contact_profile": args.contact_profile,
            "contact_condition_name": args.contact_condition_name,
            "stiffness_smoothing": stiffness_smoothing.to_dict(simulation_dt_seconds=0.002),
        },
        "episode_count": int(len(episode_summaries)),
        "step_trace_rows": int(len(step_rows)),
        "episode_ids": [int(summary.episode_id) for summary in episode_summaries],
    }

    _write_json(output_root / "vision_rollout_smoke_summary.json", summary_payload)
    _write_json(output_root / "vision_rollout_metadata.json", metadata_payload)

    report_lines = [
        "# Track A Image-Only Rollout Smoke",
        "",
        f"- status: {summary_payload['status']}",
        "- purpose: runtime integration smoke only, not a performance evaluation",
        f"- policy: {args.policy}",
        f"- method_name: {policy_metadata.get('method_name')}",
        f"- input_mode: {policy_metadata.get('input_mode')}",
        f"- policy_input_type: rgb_only",
        f"- renderer_mode: {aggregate['renderer_modes'][0] if aggregate['renderer_modes'] else 'unknown'}",
        f"- camera_name: {args.camera_name}",
        f"- image_resolution: {args.image_width}x{args.image_height}",
        f"- episodes: {args.episodes}",
        f"- step_trace_rows: {len(step_rows)}",
        f"- residual_bound: {policy_metadata.get('residual_bound')}",
        f"- contact_profile: {args.contact_profile}",
        f"- contact_condition_name: {args.contact_condition_name}",
        f"- shared_protocol_written: {bool(args.write_shared_protocol)}",
        "",
        "This smoke verified that the image-only vision policy can enter the rollout loop,",
        "receive RGB only, reconstruct stiffness through the existing residual/SPD path,",
        "and step the MuJoCo simulation without changing the state-only rollout path.",
        "",
        "No formal rollout evaluation or development screening was run.",
    ]
    (output_root / "vision_rollout_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
