from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.controller_spec import (  # noqa: E402
    ControllerSpec,
    load_track_a_baseline_controller_spec,
    load_track_a_collection_controller_spec,
)
from stiffness_copilot_mujoco.controllers.gains import load_track_a_data_collection_controller_gains  # noqa: E402
from stiffness_copilot_mujoco.controllers.stiffness_command_smoothing import StiffnessCommandSmoothingConfig  # noqa: E402
from stiffness_copilot_mujoco.episodes.episode_spec import (  # noqa: E402
    EPISODE_SPEC_SCHEMA_VERSION,
    EPISODE_TRAJECTORY_SOURCE_OPEN_LOOP_FAMILY,
    EpisodeSpec,
    write_episode_specs_jsonl,
)
from stiffness_copilot_mujoco.evaluation.bad_case_registry import (  # noqa: E402
    BadCaseThresholds,
    make_bad_case_record,
    write_bad_case_registry,
)
from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    TRAJECTORY_FAMILIES,
    classify_episode_admission,
    generate_open_loop_trajectory,
)
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config, site_position  # noqa: E402
from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    get_robustness_preset,
    make_controlled_contact_profile,
    sample_controlled_contact_perturbations,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    EpisodeSummary,
    RolloutConfig,
    RolloutPerturbation,
    run_fixed_stiffness_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_controller_role_validation"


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


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(0, dtype=float)
    window = max(1, int(window))
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(values, kernel, mode="same")


@dataclass
class TraceAccumulator:
    step_count: int = 0
    contact_step_count: int = 0
    max_position_error: float = 0.0
    max_lateral_tracking_error: float = 0.0
    max_vertical_tracking_error: float = 0.0
    smoothing_update_count: int = 0
    smoothing_hold_count: int = 0
    normal_forces: list[float] = None  # type: ignore[assignment]
    tangential_forces: list[float] = None  # type: ignore[assignment]
    depths: list[float] = None  # type: ignore[assignment]
    contacts: list[bool] = None  # type: ignore[assignment]
    times: list[float] = None  # type: ignore[assignment]
    trace_rows: list[dict[str, object]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.normal_forces = []
        self.tangential_forces = []
        self.depths = []
        self.contacts = []
        self.times = []
        self.trace_rows = []


def _trace_callback(acc: TraceAccumulator):
    def callback(step: int, phase: str, model, data, metrics: dict[str, float | bool | np.ndarray]) -> None:
        target_position = np.asarray(metrics["target_position"], dtype=float)
        actual_position = site_position(data, model.site("peg_tip").id)
        acc.step_count = int(step) + 1
        in_contact = bool(metrics["in_contact"])
        acc.contact_step_count += int(in_contact)
        acc.max_position_error = max(acc.max_position_error, float(metrics["position_error"]))
        acc.max_lateral_tracking_error = max(
            acc.max_lateral_tracking_error,
            float(np.linalg.norm(actual_position[:2] - target_position[:2])),
        )
        acc.max_vertical_tracking_error = max(
            acc.max_vertical_tracking_error,
            abs(float(actual_position[2] - target_position[2])),
        )
        acc.smoothing_update_count += int(bool(metrics.get("smoothing_update_applied", False)))
        acc.smoothing_hold_count += int(bool(metrics.get("smoothing_hold_applied", False)))
        acc.normal_forces.append(float(metrics["normal_force"]))
        acc.tangential_forces.append(float(metrics["tangential_force"]))
        acc.depths.append(float(metrics["depth"]))
        acc.contacts.append(in_contact)
        acc.times.append(float(data.time))
        acc.trace_rows.append(
            {
                "step": int(step),
                "phase": phase,
                "time": float(data.time),
                "normal_force": float(metrics["normal_force"]),
                "tangential_force": float(metrics["tangential_force"]),
                "depth": float(metrics["depth"]),
                "lateral_error": float(metrics["lateral_error"]),
                "position_error": float(metrics["position_error"]),
                "in_contact": in_contact,
                "smoothing_update_applied": bool(metrics.get("smoothing_update_applied", False)),
                "smoothing_hold_applied": bool(metrics.get("smoothing_hold_applied", False)),
            }
        )

    return callback


@dataclass(frozen=True)
class ValidationCondition:
    condition_name: str
    controller_spec: ControllerSpec
    baseline_name: str
    position_stiffness_matrix: np.ndarray | None
    stiffness_smoothing: StiffnessCommandSmoothingConfig


def _condition_dict(condition: ValidationCondition, *, simulation_dt_seconds: float) -> dict[str, object]:
    return {
        "condition_name": condition.condition_name,
        "controller_spec": condition.controller_spec.to_dict(simulation_dt_seconds=simulation_dt_seconds),
        "stiffness_smoothing": condition.stiffness_smoothing.to_dict(simulation_dt_seconds=simulation_dt_seconds),
        "baseline_name": condition.baseline_name,
        "position_stiffness_matrix": None
        if condition.position_stiffness_matrix is None
        else np.asarray(condition.position_stiffness_matrix, dtype=float).tolist(),
    }


def _fixed_contact_condition(perturbation: RolloutPerturbation, hole_xy_radius: float) -> dict[str, object]:
    return {
        "teleop_noise_xy_amplitude": float(perturbation.teleop_noise_xy_amplitude),
        "teleop_noise_cycles": float(perturbation.teleop_noise_cycles),
        "teleop_noise_phase_x": float(perturbation.teleop_noise_phase_x),
        "teleop_noise_phase_y": float(perturbation.teleop_noise_phase_y),
        "clearance_delta": float(perturbation.clearance_delta),
        "friction_scale": float(perturbation.friction_scale),
        "peg_tilt_x": float(perturbation.peg_tilt_x),
        "peg_tilt_y": float(perturbation.peg_tilt_y),
        "fixed_hole_yaw_offset": float(perturbation.hole_yaw_offset),
        "hole_xy_radius": float(hole_xy_radius),
    }


def _build_episode_specs(
    *,
    scene: str,
    setting: str,
    episodes: int,
    seed: int,
    rollout_config: RolloutConfig,
    profile_name: str,
    contact_condition_name: str,
    controlled_contact_profile,
) -> list[EpisodeSpec]:
    preset = get_robustness_preset(scene)
    if preset.setting_id != setting:
        raise ValueError(f"Scene setting mismatch: expected {preset.setting_id!r}, observed {setting!r}.")
    scene_spec = get_scene_spec(scene)
    nominal_scene_config = load_scene_config(scene_spec.config_path)
    nominal_hole_position = np.asarray(nominal_scene_config["hole"]["pos"], dtype=float)
    nominal_hole_xy = np.asarray(nominal_hole_position[:2], dtype=float)
    root_seed = np.random.SeedSequence(seed)
    perturbation_seq, trajectory_seq = root_seed.spawn(2)
    perturbation_seed = int(perturbation_seq.generate_state(1, dtype=np.uint32)[0])
    trajectory_seed = int(trajectory_seq.generate_state(1, dtype=np.uint32)[0])
    perturbations = sample_controlled_contact_perturbations(
        episodes=episodes,
        seed=perturbation_seed,
        profile=controlled_contact_profile,
    )
    trajectory_rng = np.random.default_rng(trajectory_seed)
    profile_metadata = controlled_contact_profile.to_metadata()
    episode_specs: list[EpisodeSpec] = []
    for episode_id, perturbation in enumerate(perturbations):
        family = TRAJECTORY_FAMILIES[episode_id % len(TRAJECTORY_FAMILIES)]
        plan = generate_open_loop_trajectory(
            family=family,
            rng=trajectory_rng,
            perturbation=perturbation,
            base_config=rollout_config,
        )
        episode_specs.append(
            EpisodeSpec.create(
                episode_id=episode_id,
                seed=seed,
                scene=scene,
                setting_id=setting,
                profile_name=profile_name,
                contact_condition_name=contact_condition_name,
                nominal_hole_position=nominal_hole_position,
                nominal_hole_xy=nominal_hole_xy,
                hole_xy_offset=np.asarray(perturbation.hole_xy_offset, dtype=float),
                hole_yaw_offset=float(perturbation.hole_yaw_offset),
                hole_xy_radius=float(controlled_contact_profile.hole_xy_radius),
                hole_xy_offset_semantics=str(profile_metadata["hole_xy_offset_semantics"]),
                hole_xy_offset_distribution=str(profile_metadata["hole_xy_offset_distribution"]),
                trajectory_follows_randomized_hole=bool(profile_metadata["trajectory_follows_randomized_hole"]),
                contact_generation_parameters_fixed=bool(profile_metadata["contact_generation_parameters_fixed"]),
                fixed_contact_condition=_fixed_contact_condition(perturbation, controlled_contact_profile.hole_xy_radius),
                trajectory_source=EPISODE_TRAJECTORY_SOURCE_OPEN_LOOP_FAMILY,
                trajectory_family=plan.family,
                trajectory_family_id=plan.family_id,
                trajectory_parameters=plan.parameters,
                target_offsets=plan.target_offsets,
                phase_ids=plan.phase_ids,
                total_steps=plan.total_steps,
            )
        )
    return episode_specs


def _episode_row(
    *,
    run_id: str,
    condition: ValidationCondition,
    summary: EpisodeSummary,
    trace: TraceAccumulator,
    thresholds: BadCaseThresholds,
) -> tuple[dict[str, object], dict[str, object]]:
    all_forces = np.asarray(trace.normal_forces, dtype=float) if trace.normal_forces else np.zeros(0, dtype=float)
    contact_forces = all_forces[np.asarray(trace.contacts, dtype=bool)] if trace.contacts else np.zeros(0, dtype=float)
    tangential = np.asarray(trace.tangential_forces, dtype=float) if trace.tangential_forces else np.zeros(0, dtype=float)
    depths = np.asarray(trace.depths, dtype=float) if trace.depths else np.zeros(0, dtype=float)
    high_force_steps = int(np.sum(all_forces >= thresholds.low_force_success_threshold))
    raw_max_force = float(summary.max_normal_force)
    sampled_max_force = float(np.max(all_forces)) if all_forces.size else 0.0
    _, solver_spike_suspicious, _ = classify_episode_admission(
        episode_complete=bool(summary.depth_reached),
        arrays_finite=True,
        full_step_max_force=raw_max_force,
        sampled_max_force=sampled_max_force,
    )
    low_force_success = bool(summary.low_force_success)
    raw_max_force_step = int(np.argmax(all_forces)) if all_forces.size else -1
    short_filtered = _moving_average(all_forces, 5)
    long_filtered = _moving_average(all_forces, 25)
    filtered_short_max = float(np.max(short_filtered)) if short_filtered.size else 0.0
    filtered_long_max = float(np.max(long_filtered)) if long_filtered.size else 0.0
    all_p95 = float(np.percentile(all_forces, 95)) if all_forces.size else 0.0
    all_p99 = float(np.percentile(all_forces, 99)) if all_forces.size else 0.0
    contact_p95 = float(np.percentile(contact_forces, 95)) if contact_forces.size else 0.0
    contact_p99 = float(np.percentile(contact_forces, 99)) if contact_forces.size else 0.0
    contact_duration_steps = int(trace.contact_step_count)
    peak_depth = float(depths[raw_max_force_step]) if depths.size and raw_max_force_step >= 0 else float(summary.final_depth)
    metrics = {
        "raw_max_force": raw_max_force,
        "raw_max_force_step": raw_max_force_step,
        "raw_max_force_time": float(trace.times[raw_max_force_step]) if trace.times and raw_max_force_step >= 0 else None,
        "raw_max_force_contact_state": bool(trace.contacts[raw_max_force_step]) if trace.contacts and raw_max_force_step >= 0 else False,
        "contact_only_p95_force": contact_p95,
        "contact_only_p99_force": contact_p99,
        "all_step_p95_force": all_p95,
        "all_step_p99_force": all_p99,
        "filtered_max_force_short_window": filtered_short_max,
        "filtered_max_force_long_window": filtered_long_max,
        "high_force_duration_steps": high_force_steps,
        "high_force_duration": float(high_force_steps * 0.002),
        "high_force_fraction": float(high_force_steps / max(trace.step_count, 1)),
        "raw_to_p99_ratio": float(raw_max_force / max(all_p99, 1e-9)),
        "raw_to_filtered_ratio": float(raw_max_force / max(filtered_long_max, 1e-9)),
    }
    context = {
        "success": bool(summary.depth_reached),
        "depth_reached": bool(summary.depth_reached),
        "low_force_success": low_force_success,
        "final_depth": float(summary.final_depth),
        "depth_progress_around_peak": float(summary.final_depth - peak_depth),
        "contact_duration_steps": contact_duration_steps,
        "contact_duration": float(contact_duration_steps * 0.002),
        "action_jump_around_peak": 0.0,
        "residual_rate_around_peak": 0.0,
        "rebound": False,
        "trace_incomplete": False,
    }
    bad_case_record = make_bad_case_record(
        run_id=run_id,
        method=condition.condition_name,
        track="track_a",
        policy_id=None,
        geometry="circle",
        setting_id="circle_calibrated_v1",
        seed=int(summary.seed),
        episode_id=int(summary.episode_id),
        metrics=metrics,
        trace_context=context,
        initial_perturbation=summary.perturbation,
    )
    row = {
        "condition_name": condition.condition_name,
        "controller_role": condition.controller_spec.controller_role,
        "episode_id": int(summary.episode_id),
        "seed": int(summary.seed),
        "trajectory_family": str(summary.perturbation.get("trajectory_family", "")) if isinstance(summary.perturbation, dict) else "",
        "depth_reached": bool(summary.depth_reached),
        "low_force_success": low_force_success,
        "contact_detected": bool(summary.contact_detected),
        "hole_contact_detected": bool(summary.hole_contact_detected),
        "contact_fraction": float(contact_duration_steps / max(trace.step_count, 1)),
        "contact_onset_step": int(summary.contact_onset_step),
        "max_normal_force": raw_max_force,
        "p95_normal_force": all_p95,
        "p99_normal_force": all_p99,
        "max_tangential_force": float(summary.max_tangential_force),
        "catastrophic": bool(raw_max_force >= thresholds.catastrophic_force_threshold),
        "solver_spike_suspicious": bool(solver_spike_suspicious),
        "torque_saturation_count": int(summary.torque_saturation_count),
        "final_depth": float(summary.final_depth),
        "final_lateral_error": float(summary.final_lateral_error),
        "max_position_error": float(trace.max_position_error),
        "max_lateral_tracking_error": float(trace.max_lateral_tracking_error),
        "max_vertical_tracking_error": float(trace.max_vertical_tracking_error),
        "smoothing_enabled": bool(summary.smoothing_enabled),
        "smoothing_method": str(summary.smoothing_method),
        "smoothing_alpha": float(summary.smoothing_alpha),
        "policy_update_period_steps": int(summary.policy_update_period_steps),
        "hold_between_updates": bool(summary.hold_between_updates),
        "smoothing_update_count": int(trace.smoothing_update_count),
        "smoothing_hold_count": int(trace.smoothing_hold_count),
        "automatic_bad_case_classification": bad_case_record["automatic_classification"],
    }
    return row, bad_case_record


def _aggregate_condition(rows: list[dict[str, object]], *, thresholds: BadCaseThresholds) -> dict[str, object]:
    if not rows:
        return {"episode_count": 0}
    max_forces = np.asarray([float(row["max_normal_force"]) for row in rows], dtype=float)
    depth_reached = np.asarray([bool(row["depth_reached"]) for row in rows], dtype=bool)
    low_force = np.asarray([bool(row["low_force_success"]) for row in rows], dtype=bool)
    contact_fraction = np.asarray([float(row["contact_fraction"]) for row in rows], dtype=float)
    contact_onset = np.asarray(
        [int(row["contact_onset_step"]) for row in rows if int(row["contact_onset_step"]) >= 0],
        dtype=int,
    )
    return {
        "episode_count": int(len(rows)),
        "depth_reached_rate": float(np.mean(depth_reached)),
        "low_force_success_rate": float(np.mean(low_force)),
        "contact_fraction_mean": float(np.mean(contact_fraction)),
        "hole_contact_episode_count": int(sum(bool(row["hole_contact_detected"]) for row in rows)),
        "contact_onset_mean": float(np.mean(contact_onset)) if contact_onset.size else None,
        "contact_onset_median": float(np.median(contact_onset)) if contact_onset.size else None,
        "mean_max_normal_force": float(np.mean(max_forces)),
        "p95_max_normal_force": float(np.percentile(max_forces, 95)),
        "p99_max_normal_force": float(np.percentile(max_forces, 99)),
        "mean_final_depth": float(np.mean([float(row["final_depth"]) for row in rows])),
        "mean_final_lateral_error": float(np.mean([float(row["final_lateral_error"]) for row in rows])),
        "mean_max_position_error": float(np.mean([float(row["max_position_error"]) for row in rows])),
        "mean_max_lateral_tracking_error": float(np.mean([float(row["max_lateral_tracking_error"]) for row in rows])),
        "mean_max_vertical_tracking_error": float(np.mean([float(row["max_vertical_tracking_error"]) for row in rows])),
        "catastrophic_count": int(np.sum(max_forces >= thresholds.catastrophic_force_threshold)),
        "solver_spike_count": int(sum(bool(row["solver_spike_suspicious"]) for row in rows)),
        "torque_saturation_total": int(sum(int(row["torque_saturation_count"]) for row in rows)),
        "smoothing_update_count_mean": float(np.mean([int(row["smoothing_update_count"]) for row in rows])),
        "smoothing_hold_count_mean": float(np.mean([int(row["smoothing_hold_count"]) for row in rows])),
        "smoothing_enabled": bool(rows[0]["smoothing_enabled"]),
        "smoothing_method": str(rows[0]["smoothing_method"]),
        "smoothing_alpha": float(rows[0]["smoothing_alpha"]),
        "policy_update_period_steps": int(rows[0]["policy_update_period_steps"]),
        "hold_between_updates": bool(rows[0]["hold_between_updates"]),
    }


def _assess_collection_role(aggregate: dict[str, object]) -> str:
    if int(aggregate["episode_count"]) == 0:
        return "inconclusive"
    if (
        float(aggregate["contact_fraction_mean"]) >= 0.05
        and int(aggregate["hole_contact_episode_count"]) >= max(1, int(0.6 * int(aggregate["episode_count"])))
        and int(aggregate["catastrophic_count"]) == 0
    ):
        return "suitable"
    return "not_yet_suitable"


def _assess_baseline_role(aggregate: dict[str, object]) -> str:
    if int(aggregate["episode_count"]) == 0:
        return "inconclusive"
    depth_reached = float(aggregate["depth_reached_rate"])
    if 0.2 <= depth_reached <= 0.95 and int(aggregate["catastrophic_count"]) == 0:
        return "suitable"
    return "not_yet_suitable"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Track A controller roles under the shared global-hole fixed-contact task distribution.")
    parser.add_argument("--scene", default="circle")
    parser.add_argument("--setting", default="circle_calibrated_v1")
    parser.add_argument("--profile-name", default="circle_calibrated_v1_global_hole_fixed_contact")
    parser.add_argument("--contact-condition-name", default="light")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=9100)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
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
    args = parser.parse_args(argv)

    if args.scene != "circle" or args.setting != "circle_calibrated_v1":
        raise ValueError("Track A controller role validation currently supports only circle / circle_calibrated_v1.")
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.renderer_mode != "native":
        raise ValueError("Active controller role validation requires --renderer-mode native.")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    scene_spec = get_scene_spec(args.scene)
    scene_config = load_scene_config(scene_spec.config_path)
    simulation_dt_seconds = float(scene_config.get("physics", {}).get("timestep", 0.002))
    rollout_config = RolloutConfig(
        config_path=scene_spec.config_path,
        gain_config_path=args.gain_config,
    )
    controlled_contact_profile = make_controlled_contact_profile(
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
    episode_specs = _build_episode_specs(
        scene=args.scene,
        setting=args.setting,
        episodes=args.episodes,
        seed=args.seed,
        rollout_config=rollout_config,
        profile_name=args.profile_name,
        contact_condition_name=args.contact_condition_name,
        controlled_contact_profile=controlled_contact_profile,
    )
    episode_specs_path = output_root / "episode_specs.jsonl"
    write_episode_specs_jsonl(episode_specs_path, episode_specs)

    _, collection_gains = load_track_a_data_collection_controller_gains(args.gain_config)
    collection_base_spec = BaseStiffnessSpec.from_stiffness_diag(
        collection_gains.position_stiffness,
        active_groups=scene_spec.active_groups,
        active_group_names=scene_spec.active_group_names,
        residual_bound=scene_spec.residual_bound,
    )
    collection_controller_spec = load_track_a_collection_controller_spec(
        args.gain_config,
        position_stiffness_matrix=collection_base_spec.base_matrix,
        position_stiffness_matrix_source="collection_base_spec.base_matrix",
    )
    baseline_controller_spec = load_track_a_baseline_controller_spec(args.gain_config)
    smoothing_disabled = StiffnessCommandSmoothingConfig(enabled=False)
    smoothing_enabled = StiffnessCommandSmoothingConfig(
        enabled=True,
        method="diagonal_ema",
        alpha=args.smoothing_alpha,
        policy_update_period_steps=args.policy_update_period_steps,
        hold_between_updates=not args.disable_hold_between_updates,
    )
    conditions = [
        ValidationCondition(
            condition_name="collection_controller_no_smoothing",
            controller_spec=collection_controller_spec,
            baseline_name="mid_high_collection",
            position_stiffness_matrix=collection_base_spec.base_matrix,
            stiffness_smoothing=smoothing_disabled,
        ),
        ValidationCondition(
            condition_name="collection_controller_with_smoothing",
            controller_spec=collection_controller_spec,
            baseline_name="mid_high_collection",
            position_stiffness_matrix=collection_base_spec.base_matrix,
            stiffness_smoothing=smoothing_enabled,
        ),
        ValidationCondition(
            condition_name="baseline_controller_no_smoothing",
            controller_spec=baseline_controller_spec,
            baseline_name="mid_high_baseline",
            position_stiffness_matrix=None,
            stiffness_smoothing=smoothing_disabled,
        ),
        ValidationCondition(
            condition_name="baseline_controller_with_smoothing",
            controller_spec=baseline_controller_spec,
            baseline_name="mid_high_baseline",
            position_stiffness_matrix=None,
            stiffness_smoothing=smoothing_enabled,
        ),
    ]

    thresholds = BadCaseThresholds()
    episode_rows: list[dict[str, object]] = []
    bad_case_records: list[dict[str, object]] = []
    decimated_trace_rows: list[dict[str, object]] = []
    run_id = f"track_a_controller_role_validation_seed{args.seed}_{args.episodes}ep"

    for condition in conditions:
        print(f"condition start: {condition.condition_name}", flush=True)
        for spec in episode_specs:
            trace = TraceAccumulator()
            summary = run_fixed_stiffness_episode(
                baseline=condition.baseline_name,  # type: ignore[arg-type]
                seed=int(spec.seed),
                xy_offset=np.zeros(2, dtype=float),
                config=rollout_config,
                episode_id=int(spec.episode_id),
                gains=condition.controller_spec.gains,
                profile=condition.controller_spec.selected_profile,
                position_stiffness_matrix=condition.position_stiffness_matrix,
                stiffness_smoothing=condition.stiffness_smoothing,
                perturbation=None,
                episode_spec=spec,
                step_callback=_trace_callback(trace),
            )
            row, bad_case_record = _episode_row(
                run_id=run_id,
                condition=condition,
                summary=summary,
                trace=trace,
                thresholds=thresholds,
            )
            row["episode_spec_id"] = spec.episode_spec_id
            row["trajectory_family"] = spec.trajectory_family
            row["trajectory_family_id"] = int(spec.trajectory_family_id)
            row["trajectory_total_steps"] = int(spec.total_steps)
            row["hole_xy_offset"] = _to_json_ready(spec.hole_xy_offset)
            row["actual_hole_xy"] = _to_json_ready(spec.actual_hole_xy)
            episode_rows.append(row)
            bad_case_records.append(bad_case_record)
            if args.trace_stride > 0:
                for trace_row in trace.trace_rows:
                    if int(trace_row["step"]) % int(args.trace_stride) == 0:
                        decimated_trace_rows.append(
                            {
                                "condition_name": condition.condition_name,
                                "controller_role": condition.controller_spec.controller_role,
                                "episode_id": int(summary.episode_id),
                                **trace_row,
                            }
                        )
            print(
                f"  episode {spec.episode_id}/{args.episodes} done: "
                f"contact={bool(summary.contact_detected)} "
                f"depth_reached={bool(summary.depth_reached)} "
                f"max_normal_force={float(summary.max_normal_force):.6f} "
                f"final_depth={float(summary.final_depth):.6f}",
                flush=True,
            )

    aggregate = {
        condition.condition_name: _aggregate_condition(
            [row for row in episode_rows if row["condition_name"] == condition.condition_name],
            thresholds=thresholds,
        )
        for condition in conditions
    }
    role_assessment = {
        "collection_controller_no_smoothing": _assess_collection_role(aggregate["collection_controller_no_smoothing"]),
        "collection_controller_with_smoothing": _assess_collection_role(aggregate["collection_controller_with_smoothing"]),
        "baseline_controller_no_smoothing": _assess_baseline_role(aggregate["baseline_controller_no_smoothing"]),
        "baseline_controller_with_smoothing": _assess_baseline_role(aggregate["baseline_controller_with_smoothing"]),
    }
    summary_payload = {
        "status": "passed",
        "scene": args.scene,
        "setting": args.setting,
        "profile_name": args.profile_name,
        "contact_condition_name": args.contact_condition_name,
        "renderer_mode": args.renderer_mode,
        "fallback_used": False,
        "episode_count": int(args.episodes),
        "seed": int(args.seed),
        "episode_specs_path": str(episode_specs_path),
        "episode_spec_schema_version": EPISODE_SPEC_SCHEMA_VERSION,
        "controlled_contact_profile": controlled_contact_profile.to_metadata(),
        "conditions": {
            condition.condition_name: _condition_dict(condition, simulation_dt_seconds=simulation_dt_seconds)
            for condition in conditions
        },
        "aggregate": aggregate,
        "role_assessment": role_assessment,
        "bad_case_registry_path": str(output_root / "bad_case_registry.jsonl"),
        "trace_stride": int(args.trace_stride),
    }

    fieldnames = [
        "condition_name",
        "controller_role",
        "episode_id",
        "episode_spec_id",
        "seed",
        "trajectory_family",
        "trajectory_family_id",
        "trajectory_total_steps",
        "hole_xy_offset",
        "actual_hole_xy",
        "depth_reached",
        "low_force_success",
        "contact_detected",
        "hole_contact_detected",
        "contact_fraction",
        "contact_onset_step",
        "max_normal_force",
        "p95_normal_force",
        "p99_normal_force",
        "max_tangential_force",
        "catastrophic",
        "solver_spike_suspicious",
        "torque_saturation_count",
        "final_depth",
        "final_lateral_error",
        "max_position_error",
        "max_lateral_tracking_error",
        "max_vertical_tracking_error",
        "smoothing_enabled",
        "smoothing_method",
        "smoothing_alpha",
        "policy_update_period_steps",
        "hold_between_updates",
        "smoothing_update_count",
        "smoothing_hold_count",
        "automatic_bad_case_classification",
    ]
    _write_json(output_root / "controller_role_validation_summary.json", summary_payload)
    _write_json(
        output_root / "controller_role_validation_metadata.json",
        {
            "episode_specs_path": str(episode_specs_path),
            "controlled_contact_profile": controlled_contact_profile.to_metadata(),
            "conditions": {
                condition.condition_name: _condition_dict(condition, simulation_dt_seconds=simulation_dt_seconds)
                for condition in conditions
            },
        },
    )
    _write_csv(output_root / "controller_role_validation_episode_metrics.csv", episode_rows, fieldnames=fieldnames)
    if args.trace_stride > 0:
        _write_csv(
            output_root / "controller_role_validation_trace.csv",
            decimated_trace_rows,
            fieldnames=[
                "condition_name",
                "controller_role",
                "episode_id",
                "step",
                "phase",
                "time",
                "normal_force",
                "tangential_force",
                "depth",
                "lateral_error",
                "position_error",
                "in_contact",
                "smoothing_update_applied",
                "smoothing_hold_applied",
            ],
        )
    write_bad_case_registry(bad_case_records, output_root / "bad_case_registry.jsonl")

    report_lines = [
        "# Track A Controller Role Validation",
        "",
        "- status: passed",
        "- scope: controller-role validation only; no training, no formal evaluation",
        f"- scene: {args.scene}",
        f"- setting: {args.setting}",
        f"- profile_name: {args.profile_name}",
        f"- contact_condition_name: {args.contact_condition_name}",
        f"- episodes: {args.episodes}",
        f"- seed: {args.seed}",
        "",
        "Conditions:",
    ]
    for condition_name, condition_summary in aggregate.items():
        report_lines.extend(
            [
                f"- `{condition_name}`:",
                f"  depth_reached_rate={condition_summary['depth_reached_rate']:.4f}",
                f"  low_force_success_rate={condition_summary['low_force_success_rate']:.4f}",
                f"  contact_fraction_mean={condition_summary['contact_fraction_mean']:.4f}",
                f"  catastrophic_count={condition_summary['catastrophic_count']}",
                f"  torque_saturation_total={condition_summary['torque_saturation_total']}",
            ]
        )
    report_lines.extend(
        [
            "",
            "Role assessment:",
            f"- collection_controller_no_smoothing: {role_assessment['collection_controller_no_smoothing']}",
            f"- collection_controller_with_smoothing: {role_assessment['collection_controller_with_smoothing']}",
            f"- baseline_controller_no_smoothing: {role_assessment['baseline_controller_no_smoothing']}",
            f"- baseline_controller_with_smoothing: {role_assessment['baseline_controller_with_smoothing']}",
        ]
    )
    (output_root / "controller_role_validation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
