from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.contact.state import ContactQuery, extract_contact_state  # noqa: E402
from stiffness_copilot_mujoco.learning.vision_residual_stiffness import (  # noqa: E402
    IMAGE_ONLY_RESIDUAL_BC_METHOD_NAME,
    IMAGE_ONLY_RESIDUAL_BC_OUTPUT_SPACE,
    IMAGE_ONLY_RESIDUAL_BC_RESIDUAL_BOUND,
    load_image_only_residual_bc_policy,
)
from stiffness_copilot_mujoco.metrics.task_metrics import (  # noqa: E402
    geometry_from_config,
    hole_center_position,
    insertion_depth,
    lateral_error,
    load_scene_config,
    site_position,
)
from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    ControlledContactProfile,
    make_controlled_contact_profile,
    sample_controlled_contact_perturbations,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    RolloutConfig,
    phase_for_step,
    run_fixed_stiffness_episode,
    scene_for_rollout,
    target_position_for_phase,
    target_position_with_teleop_noise,
)
from stiffness_copilot_mujoco.rollouts.vision_residual_bc import (  # noqa: E402
    VisionImageOnlyResidualBCEpisodeSummary,
    run_image_only_residual_bc_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_paired_screening_no_contact_audit"
DEFAULT_POLICY = (
    ROOT
    / "artifacts"
    / "models"
    / "vision_residual_bc"
    / "circle_calibrated_v1_circle_calibrated_v1_global_hole_fixed_contact_light_20ep_eye_in_hand_rgb_image_only_residual_bc_policy.npz"
)
DEFAULT_COLLECTION_EPISODES = (
    ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc"
    / "circle_calibrated_v1_global_hole_fixed_contact_4b"
    / "circle_calibrated_v1_open_loop_20ep_seed3300_circle_calibrated_v1_global_hole_fixed_contact_light"
    / "episodes.csv"
)
DEFAULT_PROFILE_NAME = "circle_calibrated_v1_global_hole_fixed_contact"
DEFAULT_CONTACT_CONDITION = "light"


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], *, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _to_json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _to_json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _load_collection_reference(episodes_csv: Path) -> dict[str, object]:
    if not episodes_csv.exists():
        raise FileNotFoundError(f"Collection episode CSV not found: {episodes_csv}")
    with episodes_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No episode rows in {episodes_csv}")
    chosen = None
    best_force = -np.inf
    for row in rows:
        sampled_force = float(row.get("sampled_max_force", 0.0) or 0.0)
        if sampled_force > best_force:
            best_force = sampled_force
            chosen = row
    if chosen is None:
        chosen = rows[0]
    return {
        "episode_id": int(chosen["episode_id"]),
        "trajectory_family": chosen["trajectory_family"],
        "trajectory_family_id": int(chosen["trajectory_family_id"]),
        "sample_count": int(chosen["sample_count"]),
        "total_steps": int(chosen["total_steps"]),
        "success": chosen["success"] == "True",
        "final_depth": float(chosen["final_depth"]),
        "final_lateral_error": float(chosen["final_lateral_error"]),
        "full_step_max_force": float(chosen["full_step_max_force"]),
        "sampled_max_force": float(chosen["sampled_max_force"]),
        "capture_ratio": float(chosen["capture_ratio"]),
        "contact_count": int(chosen["contact_count"]),
        "contact_onset_step": int(chosen["contact_onset_step"]),
        "max_abs_commanded_torque": float(chosen["max_abs_commanded_torque"]),
        "torque_saturation_count": int(chosen["torque_saturation_count"]),
        "clearance_delta": float(chosen["clearance_delta"]),
        "perturbation_hole_x": float(chosen["perturbation_hole_x"]),
        "perturbation_hole_y": float(chosen["perturbation_hole_y"]),
        "perturbation_hole_yaw": float(chosen["perturbation_hole_yaw"]),
        "perturbation_clearance_delta": float(chosen["perturbation_clearance_delta"]),
        "perturbation_friction_scale": float(chosen["perturbation_friction_scale"]),
        "perturbation_peg_tilt_x": float(chosen["perturbation_peg_tilt_x"]),
        "perturbation_peg_tilt_y": float(chosen["perturbation_peg_tilt_y"]),
        "perturbation_teleop_noise_xy_amplitude": float(chosen["perturbation_teleop_noise_xy_amplitude"]),
        "perturbation_teleop_noise_cycles": float(chosen["perturbation_teleop_noise_cycles"]),
    }


def _field_contains_contact(row: dict[str, object]) -> bool:
    return bool(row.get("contact_detected")) or bool(row.get("hole_contact_detected"))


def _make_trace_row(
    *,
    role: str,
    step: int,
    phase: str,
    desired: np.ndarray,
    actual: np.ndarray,
    hole_xy: np.ndarray,
    contact_detected: bool,
    hole_contact_detected: bool,
    normal_force: float,
) -> dict[str, object]:
    xy_error_to_hole = desired[:2] - hole_xy
    actual_xy_to_hole = actual[:2] - hole_xy
    return {
        "role": role,
        "step": int(step),
        "phase": phase,
        "desired_x": float(desired[0]),
        "desired_y": float(desired[1]),
        "desired_z": float(desired[2]),
        "actual_x": float(actual[0]),
        "actual_y": float(actual[1]),
        "actual_z": float(actual[2]),
        "hole_x": float(hole_xy[0]),
        "hole_y": float(hole_xy[1]),
        "desired_x_minus_hole_x": float(xy_error_to_hole[0]),
        "desired_y_minus_hole_y": float(xy_error_to_hole[1]),
        "actual_x_minus_hole_x": float(actual_xy_to_hole[0]),
        "actual_y_minus_hole_y": float(actual_xy_to_hole[1]),
        "xy_error_to_hole": float(np.linalg.norm(xy_error_to_hole)),
        "actual_xy_error_to_hole": float(np.linalg.norm(actual_xy_to_hole)),
        "desired_vs_actual_position_error": float(np.linalg.norm(desired - actual)),
        "normal_force": float(normal_force),
        "contact_detected": bool(contact_detected),
        "hole_contact_detected": bool(hole_contact_detected),
    }


@dataclass(frozen=True)
class RootCauseSummary:
    paired_outcome: str
    likely_root_cause: str
    decision: str
    rationale: str
    paired_contact_detected: bool
    paired_hole_contact_detected: bool
    paired_max_normal_force: float
    paired_contact_onset_step: int
    paired_completion_like: bool


def _paired_outcome_no_contact(
    *,
    baseline_contact_detected: bool,
    residual_contact_detected: bool,
    baseline_completion_like: bool,
    residual_completion_like: bool,
) -> str:
    if not baseline_contact_detected and not residual_contact_detected:
        if baseline_completion_like and residual_completion_like:
            return "inconclusive_no_contact"
        return "tie_failure"
    if residual_completion_like and not baseline_completion_like:
        return "residual_win"
    if baseline_completion_like and not residual_completion_like:
        return "baseline_win"
    if baseline_completion_like and residual_completion_like:
        return "tie_success"
    return "inconclusive"


def _collection_vs_screening_comparison() -> dict[str, object]:
    return {
        "collection": {
            "trajectory_generator_function": "generate_open_loop_trajectory",
            "trajectory_schedule": "OpenLoopTrajectoryPlan with family-specific curves",
            "target_pose_source": "hole_center_position + plan.target_offsets[step]",
            "trajectory_follows_randomized_hole": True,
            "teleop_noise_applied": True,
            "trajectory_family_used": True,
            "local_insertion_error_exists": True,
            "clearance_delta_application": "apply_perturbation_to_scene_config",
            "friction_scale_application": "apply_perturbation_to_scene_config",
            "peg_tilt_application": "target_rotation_with_peg_tilt",
            "contact_force_computation": "extract_contact_state + extract_net_peg_hole_contact_force_world",
            "contact_detected_computation": "extract_contact_state",
            "notes": [
                "The open-loop dataset uses family-specific insertion shapes.",
                "Contact-rich behavior can come from lateral sweeps, arcs, spirals, and diagonal approach.",
            ],
        },
        "paired_baseline": {
            "trajectory_generator_function": "phase_for_step + target_position_for_phase",
            "trajectory_schedule": "fixed phase schedule (approach/descend/insert/final_hold)",
            "target_pose_source": "hole_center_position + xy_offset + teleop_noise",
            "trajectory_follows_randomized_hole": True,
            "teleop_noise_applied": True,
            "trajectory_family_used": False,
            "local_insertion_error_exists": False,
            "clearance_delta_application": "apply_perturbation_to_scene_config",
            "friction_scale_application": "apply_perturbation_to_scene_config",
            "peg_tilt_application": "target_rotation_with_peg_tilt",
            "contact_force_computation": "extract_contact_state",
            "contact_detected_computation": "extract_contact_state",
            "notes": [
                "The paired baseline rollout follows the hole center directly with no open-loop family curve.",
                "Only teleop noise perturbs the desired xy target.",
            ],
        },
        "paired_residual": {
            "trajectory_generator_function": "phase_for_step + target_position_for_phase",
            "trajectory_schedule": "fixed phase schedule (approach/descend/insert/final_hold)",
            "target_pose_source": "hole_center_position + xy_offset + teleop_noise",
            "trajectory_follows_randomized_hole": True,
            "teleop_noise_applied": True,
            "trajectory_family_used": False,
            "local_insertion_error_exists": False,
            "clearance_delta_application": "apply_perturbation_to_scene_config",
            "friction_scale_application": "apply_perturbation_to_scene_config",
            "peg_tilt_application": "target_rotation_with_peg_tilt",
            "contact_force_computation": "extract_contact_state",
            "contact_detected_computation": "extract_contact_state",
            "notes": [
                "The residual policy changes stiffness only.",
                "It does not alter the nominal trajectory family or add sweep/spiral motion.",
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Root-cause audit for paired screening no-contact behavior.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--collection-episodes-csv", type=Path, default=DEFAULT_COLLECTION_EPISODES)
    parser.add_argument("--scene", default="circle")
    parser.add_argument("--setting", default="circle_calibrated_v1")
    parser.add_argument("--profile-name", default=DEFAULT_PROFILE_NAME)
    parser.add_argument("--contact-condition-name", default=DEFAULT_CONTACT_CONDITION)
    parser.add_argument("--seed", type=int, default=9100)
    parser.add_argument("--camera-name", default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--renderer-mode", choices=("native", "legacy_debug_only"), default="native")
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--trace-stride", type=int, default=20)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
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
    args = parser.parse_args(argv)

    if args.renderer_mode != "native":
        raise ValueError("Active paired diagnostic requires --renderer-mode native.")
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive.")
    if args.trace_stride <= 0:
        raise ValueError("--trace-stride must be positive.")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    spec = get_scene_spec(args.scene)
    scene_config = load_scene_config(spec.config_path)
    nominal_hole_xy = np.asarray(scene_config["hole"]["pos"][:2], dtype=float)
    nominal_hole_xyz = np.asarray(scene_config["hole"]["pos"], dtype=float)
    collection_reference = _load_collection_reference(args.collection_episodes_csv)
    policy = load_image_only_residual_bc_policy(args.policy)
    policy_metadata = dict(policy.metadata)
    if policy_metadata.get("method_name") != IMAGE_ONLY_RESIDUAL_BC_METHOD_NAME:
        raise ValueError("Policy method_name mismatch.")
    if policy_metadata.get("input_mode") != "image_only":
        raise ValueError("Policy input_mode must be image_only.")
    if policy_metadata.get("output_space") != IMAGE_ONLY_RESIDUAL_BC_OUTPUT_SPACE:
        raise ValueError("Policy output_space mismatch.")
    if int(policy_metadata.get("output_dim", 0)) != 1:
        raise ValueError("Policy output_dim must be 1.")
    if float(policy_metadata.get("residual_bound", -1.0)) != IMAGE_ONLY_RESIDUAL_BC_RESIDUAL_BOUND:
        raise ValueError("Policy residual bound mismatch.")
    if bool(policy_metadata.get("fallback_used", False)):
        raise ValueError("Policy artifact must be native-rendered.")
    if str(policy_metadata.get("renderer_mode")) != "mujoco_native":
        raise ValueError("Policy artifact renderer_mode must be mujoco_native.")

    controlled_profile = make_controlled_contact_profile(
        profile_name=args.profile_name,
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
    perturbation = sample_controlled_contact_perturbations(episodes=1, seed=args.seed, profile=controlled_profile)[0]

    perturbation_dict = perturbation.to_dict()
    actual_hole_xy = nominal_hole_xy + np.asarray(perturbation.hole_xy_offset, dtype=float)
    actual_hole_xyz = nominal_hole_xyz.copy()
    actual_hole_xyz[:2] = actual_hole_xy
    trajectory_center_xy = actual_hole_xy.copy()
    trajectory_minus_hole_xy = np.zeros(2, dtype=float)

    paired_rollout_config = RolloutConfig(max_steps=args.max_steps)
    paired_trace_rows: list[dict[str, object]] = []
    paired_contact_detected = False
    paired_hole_contact_detected = False
    paired_contact_onset_step = -1
    paired_max_normal_force = 0.0
    paired_max_tangential_force = 0.0
    paired_min_distance_to_hole_xy = np.inf
    paired_max_distance_to_hole_xy = 0.0
    paired_max_lateral_tracking_error = 0.0
    paired_max_vertical_tracking_error = 0.0
    paired_target_xy_at_contact_or_final = np.zeros(2, dtype=float)
    paired_target_z_start = 0.0
    paired_target_z_final = 0.0
    paired_actual_ee_xy_final = np.zeros(2, dtype=float)
    paired_actual_ee_z_final = 0.0
    paired_desired_vs_actual_position_error_final = 0.0
    paired_teleop_noise_applied = abs(args.fixed_teleop_noise_xy_amplitude) > 0.0
    paired_schedule_name = "fixed_phase_schedule"

    def _step_metrics(step: int, phase: str, model, data, metrics: dict[str, float | bool | np.ndarray], role: str) -> None:
        nonlocal paired_contact_detected, paired_hole_contact_detected, paired_contact_onset_step
        nonlocal paired_max_normal_force, paired_max_tangential_force
        nonlocal paired_min_distance_to_hole_xy, paired_max_distance_to_hole_xy
        nonlocal paired_max_lateral_tracking_error, paired_max_vertical_tracking_error
        nonlocal paired_target_xy_at_contact_or_final, paired_target_z_start, paired_target_z_final
        nonlocal paired_actual_ee_xy_final, paired_actual_ee_z_final, paired_desired_vs_actual_position_error_final

        actual = site_position(data, model.site(paired_rollout_config.site_name).id)

        phase_name, phase_step, phase_length = phase_for_step(step, paired_rollout_config)
        desired = target_position_for_phase(
            phase=phase_name,
            phase_step=phase_step,
            phase_length=phase_length,
            hole_center=actual_hole_xyz,
            xy_offset=np.zeros(2, dtype=float),
            config=paired_rollout_config,
        )
        desired = target_position_with_teleop_noise(
            desired,
            step=step,
            config=paired_rollout_config,
            perturbation=perturbation,
        )
        normal_force = float(metrics["normal_force"])
        contact_detected = bool(metrics["in_contact"])

        paired_min_distance_to_hole_xy = min(
            paired_min_distance_to_hole_xy,
            float(np.linalg.norm(actual[:2] - actual_hole_xy)),
        )
        paired_max_distance_to_hole_xy = max(
            paired_max_distance_to_hole_xy,
            float(np.linalg.norm(actual[:2] - actual_hole_xy)),
        )
        paired_max_lateral_tracking_error = max(
            paired_max_lateral_tracking_error,
            float(np.linalg.norm(actual[:2] - desired[:2])),
        )
        paired_max_vertical_tracking_error = max(
            paired_max_vertical_tracking_error,
            abs(float(actual[2] - desired[2])),
        )
        paired_max_normal_force = max(paired_max_normal_force, normal_force)
        paired_max_tangential_force = max(paired_max_tangential_force, float(metrics.get("tangential_force", 0.0)))
        if contact_detected and paired_contact_onset_step < 0:
            paired_contact_onset_step = step
            paired_target_xy_at_contact_or_final = desired[:2].copy()

        if step % args.trace_stride == 0 or step == 0 or phase == "done" or contact_detected:
            paired_trace_rows.append(
                _make_trace_row(
                    role=role,
                    step=step,
                    phase=phase,
                    desired=desired,
                    actual=actual,
                    hole_xy=actual_hole_xy,
                    contact_detected=contact_detected,
                    hole_contact_detected=contact_detected,
                    normal_force=normal_force,
                )
            )

        paired_target_z_final = float(desired[2])
        if step == 0:
            paired_target_z_start = float(desired[2])
        if phase == "done" or step == paired_rollout_config.total_steps:
            paired_actual_ee_xy_final = actual[:2].copy()
            paired_actual_ee_z_final = float(actual[2])
            paired_desired_vs_actual_position_error_final = float(np.linalg.norm(desired - actual))
            if not paired_contact_detected:
                paired_target_xy_at_contact_or_final = desired[:2].copy()
        if contact_detected:
            paired_contact_detected = True
            paired_hole_contact_detected = True

    baseline_step_rows: list[dict[str, object]] = []
    residual_step_rows: list[dict[str, object]] = []

    def _baseline_step_callback(step: int, phase: str, model, data, metrics: dict[str, float | bool | np.ndarray]) -> None:
        baseline_step_rows.append(
            {
                "role": "baseline",
                "step": step,
                "phase": phase,
                "target_x": float(np.asarray(metrics["target_position"], dtype=float)[0]),
                "target_y": float(np.asarray(metrics["target_position"], dtype=float)[1]),
                "target_z": float(np.asarray(metrics["target_position"], dtype=float)[2]),
                "actual_x": float(site_position(data, model.site(paired_rollout_config.site_name).id)[0]),
                "actual_y": float(site_position(data, model.site(paired_rollout_config.site_name).id)[1]),
                "actual_z": float(site_position(data, model.site(paired_rollout_config.site_name).id)[2]),
                "hole_x": float(actual_hole_xy[0]),
                "hole_y": float(actual_hole_xy[1]),
                "normal_force": float(metrics["normal_force"]),
                "contact_detected": bool(metrics["in_contact"]),
                "desired_vs_actual_position_error": float(metrics["position_error"]),
            }
        )
        _step_metrics(step, phase, model, data, metrics, "baseline")

    def _residual_step_callback(step: int, phase: str, model, data, metrics: dict[str, float | bool | np.ndarray]) -> None:
        residual_step_rows.append(
            {
                "role": "residual",
                "step": step,
                "phase": phase,
                "target_x": float(np.asarray(metrics["target_position"], dtype=float)[0]),
                "target_y": float(np.asarray(metrics["target_position"], dtype=float)[1]),
                "target_z": float(np.asarray(metrics["target_position"], dtype=float)[2]),
                "actual_x": float(site_position(data, model.site(paired_rollout_config.site_name).id)[0]),
                "actual_y": float(site_position(data, model.site(paired_rollout_config.site_name).id)[1]),
                "actual_z": float(site_position(data, model.site(paired_rollout_config.site_name).id)[2]),
                "hole_x": float(actual_hole_xy[0]),
                "hole_y": float(actual_hole_xy[1]),
                "normal_force": float(metrics["normal_force"]),
                "contact_detected": bool(metrics["in_contact"]),
                "desired_vs_actual_position_error": float(metrics["position_error"]),
                "residual_pred": float(metrics["residual_pred"]),
                "residual_after_bound": float(metrics["residual_after_bound"]),
            }
        )
        _step_metrics(step, phase, model, data, metrics, "residual")

    print("paired diagnostic baseline start", flush=True)
    baseline_summary = run_fixed_stiffness_episode(
        baseline="mid_high_baseline",
        seed=args.seed,
        xy_offset=np.zeros(2, dtype=float),
        config=paired_rollout_config,
        episode_id=0,
        perturbation=perturbation,
        step_callback=_baseline_step_callback,
    )
    print(
        "paired diagnostic baseline done: "
        f"completion_like={bool(baseline_summary.completion_like)} "
        f"contact={bool(baseline_summary.contact_detected)} "
        f"max_normal_force={float(baseline_summary.max_normal_force):.6f} "
        f"final_depth={float(baseline_summary.final_depth):.6f}",
        flush=True,
    )
    print("paired diagnostic residual start", flush=True)
    residual_policy = policy
    residual_summary = run_image_only_residual_bc_episode(
        policy=residual_policy,
        policy_path=args.policy,
        seed=args.seed,
        xy_offset=np.zeros(2, dtype=float),
        config=paired_rollout_config,
        episode_id=0,
        base_profile=spec.base_profile,
        perturbation=perturbation,
        camera_name=args.camera_name,
        image_width=args.image_width,
        image_height=args.image_height,
        renderer_mode=args.renderer_mode,
        step_callback=_residual_step_callback,
    )
    print(
        "paired diagnostic residual done: "
        f"completion_like={bool(residual_summary.completion_like)} "
        f"contact={bool(residual_summary.contact_detected)} "
        f"max_normal_force={float(residual_summary.max_normal_force):.6f} "
        f"final_depth={float(residual_summary.final_depth):.6f} "
        f"max_abs_residual={float(residual_summary.max_abs_residual_pred):.6f}",
        flush=True,
    )

    paired_outcome = _paired_outcome_no_contact(
        baseline_contact_detected=bool(baseline_summary.contact_detected),
        residual_contact_detected=bool(residual_summary.contact_detected),
        baseline_completion_like=bool(baseline_summary.completion_like),
        residual_completion_like=bool(residual_summary.completion_like),
    )
    if not baseline_summary.contact_detected and not residual_summary.contact_detected:
        likely_root_cause = (
            "Paired screening uses a fixed phase schedule without the family-specific open-loop "
            "local insertion shapes used in collection; the chosen paired seed did not create contact."
        )
        decision = "D"
        rationale = "No paired episodes reached contact coverage."
    else:
        likely_root_cause = "Contact coverage exists; inspect force and path deltas."
        decision = "D"
        rationale = "Single-seed diagnostic only; do not infer performance."

    summary_payload = {
        "status": "passed",
        "decision": decision,
        "rationale": rationale,
        "likely_root_cause": likely_root_cause,
        "scene": args.scene,
        "setting": args.setting,
        "profile_name": args.profile_name,
        "contact_condition_name": args.contact_condition_name,
        "seed": int(args.seed),
        "renderer_mode": args.renderer_mode,
        "fallback_used": False,
        "policy_input_type": "rgb_only",
        "uses_privileged_state_for_policy": False,
        "policy_path": str(args.policy),
        "policy_metadata": policy_metadata,
        "paired_outcome": paired_outcome,
        "paired_contact_detected": bool(baseline_summary.contact_detected or residual_summary.contact_detected),
        "paired_hole_contact_detected": bool(baseline_summary.hole_contact_detected or residual_summary.hole_contact_detected),
        "paired_max_normal_force": float(max(baseline_summary.max_normal_force, residual_summary.max_normal_force)),
        "paired_max_tangential_force": float(max(baseline_summary.max_tangential_force, residual_summary.max_tangential_force)),
        "paired_contact_onset_step": int(
            min(
                [x for x in [baseline_summary.contact_onset_step, residual_summary.contact_onset_step] if x >= 0],
                default=-1,
            )
        ),
        "paired_completion_like": bool(baseline_summary.completion_like and residual_summary.completion_like),
        "paired_trace_stride": int(args.trace_stride),
        "actual_hole_xy": actual_hole_xy.tolist(),
        "trajectory_center_xy": trajectory_center_xy.tolist(),
        "trajectory_minus_hole_xy": trajectory_minus_hole_xy.tolist(),
        "paired_max_lateral_tracking_error": float(paired_max_lateral_tracking_error),
        "paired_max_vertical_tracking_error": float(paired_max_vertical_tracking_error),
        "paired_min_distance_to_hole_xy": float(paired_min_distance_to_hole_xy if np.isfinite(paired_min_distance_to_hole_xy) else 0.0),
        "paired_max_distance_to_hole_xy": float(paired_max_distance_to_hole_xy),
        "paired_target_xy_at_contact_or_final": paired_target_xy_at_contact_or_final.tolist(),
        "paired_target_z_start": float(paired_target_z_start),
        "paired_target_z_final": float(paired_target_z_final),
        "paired_actual_ee_xy_final": paired_actual_ee_xy_final.tolist(),
        "paired_actual_ee_z_final": float(paired_actual_ee_z_final),
        "paired_desired_vs_actual_position_error_final": float(paired_desired_vs_actual_position_error_final),
        "paired_teleop_noise_applied": paired_teleop_noise_applied,
        "trajectory_family_or_schedule_name": paired_schedule_name,
        "local_insertion_error_xy_if_any": [0.0, 0.0],
        "paired_perturbation": _to_json_ready(perturbation_dict),
        "native_launcher_required": "/opt/anaconda3/bin/mjpython",
        "contact_generation_parameters_fixed": True,
        "hole_xy_offset_semantics": "global_object_placement",
        "hole_xy_offset_distribution": "uniform_disk(radius=0.02)",
        "trajectory_follows_randomized_hole": True,
        "fixed_contact_condition": {
            "teleop_noise_xy_amplitude": args.fixed_teleop_noise_xy_amplitude,
            "teleop_noise_cycles": args.fixed_teleop_noise_cycles,
            "teleop_noise_phase_x": args.fixed_teleop_noise_phase_x,
            "teleop_noise_phase_y": args.fixed_teleop_noise_phase_y,
            "clearance_delta": args.fixed_clearance_delta,
            "friction_scale": args.fixed_friction_scale,
            "peg_tilt_x": args.fixed_peg_tilt_x,
            "peg_tilt_y": args.fixed_peg_tilt_y,
            "fixed_hole_yaw_offset": args.fixed_hole_yaw_offset,
            "hole_xy_radius": args.hole_xy_radius,
        },
        "collection_reference_episode": collection_reference,
        "code_path_comparison": _collection_vs_screening_comparison(),
    }

    comparison_payload = {
        "collection": _collection_vs_screening_comparison()["collection"],
        "paired_baseline": _collection_vs_screening_comparison()["paired_baseline"],
        "paired_residual": _collection_vs_screening_comparison()["paired_residual"],
        "likely_root_cause": likely_root_cause,
        "paired_outcome": paired_outcome,
        "collection_reference_episode": collection_reference,
        "paired_episode_summary": {
            "baseline": {
                "contact_detected": bool(baseline_summary.contact_detected),
                "hole_contact_detected": bool(baseline_summary.hole_contact_detected),
                "completion_like": bool(baseline_summary.completion_like),
                "max_normal_force": float(baseline_summary.max_normal_force),
                "max_tangential_force": float(baseline_summary.max_tangential_force),
                "final_depth": float(baseline_summary.final_depth),
                "final_lateral_error": float(baseline_summary.final_lateral_error),
                "contact_onset_step": int(baseline_summary.contact_onset_step),
                "torque_saturation_count": int(baseline_summary.torque_saturation_count),
            },
            "residual": {
                "contact_detected": bool(residual_summary.contact_detected),
                "hole_contact_detected": bool(residual_summary.hole_contact_detected),
                "completion_like": bool(residual_summary.completion_like),
                "max_normal_force": float(residual_summary.max_normal_force),
                "max_tangential_force": float(residual_summary.max_tangential_force),
                "final_depth": float(residual_summary.final_depth),
                "final_lateral_error": float(residual_summary.final_lateral_error),
                "contact_onset_step": int(residual_summary.contact_onset_step),
                "torque_saturation_count": int(residual_summary.torque_saturation_count),
                "max_abs_residual_pred": float(residual_summary.max_abs_residual_pred),
                "max_abs_residual_after_bound": float(residual_summary.max_abs_residual_after_bound),
                "min_stiffness_eig": float(residual_summary.min_stiffness_eig),
                "max_stiffness_eig": float(residual_summary.max_stiffness_eig),
            },
        },
    }

    episode_rows = []
    for row in baseline_step_rows:
        episode_rows.append(row)
    for row in residual_step_rows:
        episode_rows.append(row)
    _write_csv(
        output_root / "paired_seed_9100_diagnostic_trace.csv",
        paired_trace_rows,
        fieldnames=[
            "role",
            "step",
            "phase",
            "desired_x",
            "desired_y",
            "desired_z",
            "actual_x",
            "actual_y",
            "actual_z",
            "hole_x",
            "hole_y",
            "desired_x_minus_hole_x",
            "desired_y_minus_hole_y",
            "actual_x_minus_hole_x",
            "actual_y_minus_hole_y",
            "xy_error_to_hole",
            "actual_xy_error_to_hole",
            "desired_vs_actual_position_error",
            "normal_force",
            "contact_detected",
            "hole_contact_detected",
        ],
    )
    _write_json(output_root / "no_contact_root_cause_summary.json", summary_payload)
    _write_json(output_root / "collection_vs_screening_path_comparison.json", comparison_payload)
    report_lines = [
        "# Track A Paired Screening No-Contact Root-Cause Audit",
        "",
        f"- status: {summary_payload['status']}",
        "- purpose: root-cause audit only, not a performance evaluation",
        f"- decision: {decision}",
        f"- rationale: {rationale}",
        f"- likely_root_cause: {likely_root_cause}",
        f"- paired_outcome: {paired_outcome}",
        f"- baseline_contact_detected: {bool(baseline_summary.contact_detected)}",
        f"- residual_contact_detected: {bool(residual_summary.contact_detected)}",
        f"- baseline_completion_like: {bool(baseline_summary.completion_like)}",
        f"- residual_completion_like: {bool(residual_summary.completion_like)}",
        f"- paired_max_normal_force: {summary_payload['paired_max_normal_force']:.6f}",
        f"- paired_contact_onset_step: {summary_payload['paired_contact_onset_step']}",
        f"- actual_hole_xy: {actual_hole_xy.tolist()}",
        f"- trajectory_center_xy: {trajectory_center_xy.tolist()}",
        f"- trajectory_minus_hole_xy: {trajectory_minus_hole_xy.tolist()}",
        "",
        "Collection uses family-based open-loop trajectories with local insertion shapes.",
        "Paired screening uses a fixed phase schedule that follows the hole center directly.",
        "Zero-contact paired success is classified as inconclusive_no_contact, not a residual win.",
        "No fallback renderer was used.",
    ]
    (output_root / "no_contact_root_cause_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    collection_reference_row = dict(collection_reference)
    _write_csv(
        output_root / "collection_episode_reference.csv",
        [collection_reference_row],
        fieldnames=list(collection_reference_row.keys()),
    )

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
