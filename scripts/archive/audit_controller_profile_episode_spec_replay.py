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
from stiffness_copilot_mujoco.episodes.episode_spec import (  # noqa: E402
    EPISODE_SPEC_SCHEMA_VERSION,
    EPISODE_TRAJECTORY_SOURCE_EPISODE_SPEC_REPLAY,
    EpisodeSpec,
    load_episode_specs_jsonl,
    select_episode_spec,
)
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import (  # noqa: E402
    insertion_depth,
    lateral_error,
    load_scene_config,
    site_position,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    EpisodeSummary,
    RolloutConfig,
    run_fixed_stiffness_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_controller_profile_replay_audit"
DEFAULT_EPISODE_SPECS = (
    ROOT / "artifacts" / "evaluations" / "track_a_episode_spec_replay_smoke" / "episode_specs_reconstructed_from_raw.jsonl"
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


def _load_collection_reference_row(path: Path, *, episode_id: int | None = None) -> dict[str, object] | None:
    if not path.exists():
        return None
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    if episode_id is not None:
        matches = [row for row in rows if int(row["episode_id"]) == int(episode_id)]
        if matches:
            row = matches[0]
            return {
                "episode_id": int(row["episode_id"]),
                "trajectory_family": row["trajectory_family"],
                "trajectory_family_id": int(row["trajectory_family_id"]),
                "sample_count": int(row["sample_count"]),
                "total_steps": int(row["total_steps"]),
                "success": row["success"] == "True",
                "final_depth": float(row["final_depth"]),
                "final_lateral_error": float(row["final_lateral_error"]),
                "full_step_max_force": float(row["full_step_max_force"]),
                "sampled_max_force": float(row["sampled_max_force"]),
                "capture_ratio": float(row["capture_ratio"]),
                "contact_count": int(row["contact_count"]),
                "contact_onset_step": int(row["contact_onset_step"]),
                "max_abs_commanded_torque": float(row["max_abs_commanded_torque"]),
                "torque_saturation_count": int(row["torque_saturation_count"]),
            }
    return None


@dataclass
class TraceStats:
    max_position_error: float = 0.0
    max_lateral_tracking_error: float = 0.0
    max_vertical_tracking_error: float = 0.0
    final_position_error: float = 0.0
    final_actual_x: float = 0.0
    final_actual_y: float = 0.0
    final_actual_z: float = 0.0
    final_target_x: float = 0.0
    final_target_y: float = 0.0
    final_target_z: float = 0.0
    steps: int = 0


def _step_trace_callback(
    *,
    role: str,
    rows: list[dict[str, object]],
    normal_forces: list[float],
    stats: TraceStats,
) -> Any:
    def callback(step: int, phase: str, model, data, metrics: dict[str, float | bool | np.ndarray]) -> None:
        target_position = np.asarray(metrics["target_position"], dtype=float)
        actual_position = site_position(data, model.site("peg_tip").id)
        normal_force = float(metrics["normal_force"])
        normal_forces.append(normal_force)
        stats.max_position_error = max(stats.max_position_error, float(metrics["position_error"]))
        stats.max_lateral_tracking_error = max(
            stats.max_lateral_tracking_error,
            float(np.linalg.norm(actual_position[:2] - target_position[:2])),
        )
        stats.max_vertical_tracking_error = max(
            stats.max_vertical_tracking_error,
            abs(float(actual_position[2] - target_position[2])),
        )
        stats.final_position_error = float(metrics["position_error"])
        stats.final_actual_x = float(actual_position[0])
        stats.final_actual_y = float(actual_position[1])
        stats.final_actual_z = float(actual_position[2])
        stats.final_target_x = float(target_position[0])
        stats.final_target_y = float(target_position[1])
        stats.final_target_z = float(target_position[2])
        stats.steps = int(step)
        rows.append(
            {
                "controller_role": role,
                "step": int(step),
                "phase": phase,
                "target_x": float(target_position[0]),
                "target_y": float(target_position[1]),
                "target_z": float(target_position[2]),
                "actual_x": float(actual_position[0]),
                "actual_y": float(actual_position[1]),
                "actual_z": float(actual_position[2]),
                "position_error": float(metrics["position_error"]),
                "lateral_error": float(metrics["lateral_error"]),
                "depth": float(metrics["depth"]),
                "normal_force": normal_force,
                "tangential_force": float(metrics["tangential_force"]),
                "penetration_depth": float(metrics["penetration_depth"]),
                "torque_saturated": bool(metrics["torque_saturated"]),
                "in_contact": bool(metrics["in_contact"]),
            }
        )

    return callback


def _summarize_run(
    *,
    summary: EpisodeSummary,
    controller_spec: ControllerSpec,
    normal_forces: list[float],
    trace_stats: TraceStats,
    episode_spec: EpisodeSpec,
    simulation_dt_seconds: float,
) -> dict[str, object]:
    forces = np.asarray(normal_forces, dtype=float) if normal_forces else np.zeros(0, dtype=float)
    return {
        "controller_spec": controller_spec.to_dict(simulation_dt_seconds=simulation_dt_seconds),
        "summary": summary.to_dict(),
        "episode_spec_id": episode_spec.episode_spec_id,
        "episode_spec_schema_version": EPISODE_SPEC_SCHEMA_VERSION,
        "trajectory_source": EPISODE_TRAJECTORY_SOURCE_EPISODE_SPEC_REPLAY,
        "trajectory_family": episode_spec.trajectory_family,
        "trajectory_family_id": int(episode_spec.trajectory_family_id),
        "trajectory_parameters": _to_json_ready(episode_spec.trajectory_parameters),
        "trajectory_total_steps": int(episode_spec.total_steps),
        "contact_detected": bool(summary.contact_detected),
        "hole_contact_detected": bool(summary.hole_contact_detected),
        "contact_onset_step": int(summary.contact_onset_step),
        "max_normal_force": float(summary.max_normal_force),
        "p95_normal_force": float(np.percentile(forces, 95)) if forces.size else 0.0,
        "p99_normal_force": float(np.percentile(forces, 99)) if forces.size else 0.0,
        "final_depth": float(summary.final_depth),
        "final_lateral_error": float(summary.final_lateral_error),
        "torque_saturation_count": int(summary.torque_saturation_count),
        "max_position_error": float(trace_stats.max_position_error),
        "max_lateral_tracking_error": float(trace_stats.max_lateral_tracking_error),
        "max_vertical_tracking_error": float(trace_stats.max_vertical_tracking_error),
        "final_position_error": float(trace_stats.final_position_error),
        "final_actual_position": [trace_stats.final_actual_x, trace_stats.final_actual_y, trace_stats.final_actual_z],
        "final_target_position": [trace_stats.final_target_x, trace_stats.final_target_y, trace_stats.final_target_z],
        "step_count": int(trace_stats.steps) + 1,
        "termination_condition_observed": "episode_spec_done" if int(summary.steps) >= int(episode_spec.total_steps) else "early_stop",
        "force_accounting_mode": "full_step_trace",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit controller-profile replay on a shared EpisodeSpec.")
    parser.add_argument("--scene", default="circle")
    parser.add_argument("--setting", default="circle_calibrated_v1")
    parser.add_argument("--episode-specs", type=Path, default=DEFAULT_EPISODE_SPECS)
    parser.add_argument("--episode-spec-id", type=str, default=None)
    parser.add_argument("--episode-id", type=int, default=14)
    parser.add_argument("--collection-episodes-csv", type=Path, default=DEFAULT_COLLECTION_EPISODES)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--trace-stride", type=int, default=1)
    args = parser.parse_args(argv)

    if args.renderer_mode != "native":
        raise ValueError("Active controller-profile replay audit requires --renderer-mode native.")
    if args.trace_stride <= 0:
        raise ValueError("--trace-stride must be positive.")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    spec = get_scene_spec(args.scene)
    if args.setting != "circle_calibrated_v1":
        raise ValueError(f"Expected setting circle_calibrated_v1 for Track A audit, observed {args.setting!r}.")

    replay_specs = load_episode_specs_jsonl(args.episode_specs)
    if args.episode_spec_id is not None:
        episode_spec = select_episode_spec(replay_specs, episode_spec_id=args.episode_spec_id)
    else:
        episode_spec = select_episode_spec(replay_specs, episode_id=args.episode_id)
    if episode_spec.scene != args.scene:
        raise ValueError(f"EpisodeSpec scene mismatch: expected {args.scene!r}, observed {episode_spec.scene!r}.")
    if episode_spec.setting_id != args.setting:
        raise ValueError(f"EpisodeSpec setting mismatch: expected {args.setting!r}, observed {episode_spec.setting_id!r}.")

    scene_config = load_scene_config(spec.config_path)
    simulation_dt_seconds = float(scene_config.get("physics", {}).get("timestep", 0.002))

    rollout_config = RolloutConfig(
        config_path=spec.config_path,
        gain_config_path=args.gain_config,
        max_steps=episode_spec.total_steps,
    )

    _, collection_gains = load_track_a_data_collection_controller_gains(args.gain_config)
    collection_base_spec = BaseStiffnessSpec.from_stiffness_diag(
        collection_gains.position_stiffness,
        active_groups=spec.active_groups,
        active_group_names=spec.active_group_names,
        residual_bound=spec.residual_bound,
    )
    collection_controller_spec = load_track_a_collection_controller_spec(
        args.gain_config,
        position_stiffness_matrix=collection_base_spec.base_matrix,
        position_stiffness_matrix_source="collection_base_spec.base_matrix",
    )
    baseline_controller_spec = load_track_a_baseline_controller_spec(args.gain_config)

    collection_trace_rows: list[dict[str, object]] = []
    collection_normal_forces: list[float] = []
    collection_stats = TraceStats()
    print("collection controller replay start", flush=True)
    collection_summary = run_fixed_stiffness_episode(
        baseline="mid_high_collection",
        seed=int(episode_spec.seed),
        xy_offset=np.zeros(2, dtype=float),
        config=rollout_config,
        episode_id=int(episode_spec.episode_id),
        gains=collection_controller_spec.gains,
        profile=collection_controller_spec.selected_profile,
        position_stiffness_matrix=collection_controller_spec.position_stiffness_matrix,
        perturbation=None,
        episode_spec=episode_spec,
        step_callback=_step_trace_callback(
            role=collection_controller_spec.controller_role,
            rows=collection_trace_rows,
            normal_forces=collection_normal_forces,
            stats=collection_stats,
        ),
    )
    print(
        "collection controller replay done: "
        f"completion_like={bool(collection_summary.completion_like)} "
        f"contact={bool(collection_summary.contact_detected)} "
        f"max_normal_force={float(collection_summary.max_normal_force):.6f} "
        f"final_depth={float(collection_summary.final_depth):.6f}",
        flush=True,
    )

    baseline_trace_rows: list[dict[str, object]] = []
    baseline_normal_forces: list[float] = []
    baseline_stats = TraceStats()
    print("baseline controller replay start", flush=True)
    baseline_summary = run_fixed_stiffness_episode(
        baseline="mid_high_baseline",
        seed=int(episode_spec.seed),
        xy_offset=np.zeros(2, dtype=float),
        config=rollout_config,
        episode_id=int(episode_spec.episode_id),
        gains=baseline_controller_spec.gains,
        profile=baseline_controller_spec.selected_profile,
        position_stiffness_matrix=baseline_controller_spec.position_stiffness_matrix,
        perturbation=None,
        episode_spec=episode_spec,
        step_callback=_step_trace_callback(
            role=baseline_controller_spec.controller_role,
            rows=baseline_trace_rows,
            normal_forces=baseline_normal_forces,
            stats=baseline_stats,
        ),
    )
    print(
        "baseline controller replay done: "
        f"completion_like={bool(baseline_summary.completion_like)} "
        f"contact={bool(baseline_summary.contact_detected)} "
        f"max_normal_force={float(baseline_summary.max_normal_force):.6f} "
        f"final_depth={float(baseline_summary.final_depth):.6f}",
        flush=True,
    )

    collection_run = _summarize_run(
        summary=collection_summary,
        controller_spec=collection_controller_spec,
        normal_forces=collection_normal_forces,
        trace_stats=collection_stats,
        episode_spec=episode_spec,
        simulation_dt_seconds=simulation_dt_seconds,
    )
    baseline_run = _summarize_run(
        summary=baseline_summary,
        controller_spec=baseline_controller_spec,
        normal_forces=baseline_normal_forces,
        trace_stats=baseline_stats,
        episode_spec=episode_spec,
        simulation_dt_seconds=simulation_dt_seconds,
    )

    if collection_summary.contact_detected and not baseline_summary.contact_detected:
        root_cause = "controller_profile_execution_mismatch"
        decision = "open_controller_audit"
        rationale = "The collection controller reproduces contact-rich behavior on the shared EpisodeSpec, while the baseline controller does not."
    elif not collection_summary.contact_detected and not baseline_summary.contact_detected:
        root_cause = "controller_audit_inconclusive_no_contact"
        decision = "open_controller_audit"
        rationale = "Neither fixed controller reproduced contact-rich behavior on the shared EpisodeSpec; keep the controller audit open."
    else:
        root_cause = "controller_profile_difference_present"
        decision = "controller_audit_completed"
        rationale = "Both fixed controllers reached contact on the shared EpisodeSpec; compare force and tracking deltas before moving on."

    comparison_row = {
        "episode_spec_id": episode_spec.episode_spec_id,
        "episode_id": int(episode_spec.episode_id),
        "trajectory_family": episode_spec.trajectory_family,
        "trajectory_total_steps": int(episode_spec.total_steps),
        "collection_contact_detected": bool(collection_summary.contact_detected),
        "baseline_contact_detected": bool(baseline_summary.contact_detected),
        "collection_hole_contact_detected": bool(collection_summary.hole_contact_detected),
        "baseline_hole_contact_detected": bool(baseline_summary.hole_contact_detected),
        "collection_contact_onset_step": int(collection_summary.contact_onset_step),
        "baseline_contact_onset_step": int(baseline_summary.contact_onset_step),
        "collection_max_normal_force": float(collection_summary.max_normal_force),
        "baseline_max_normal_force": float(baseline_summary.max_normal_force),
        "collection_p95_normal_force": float(collection_run["p95_normal_force"]),
        "baseline_p95_normal_force": float(baseline_run["p95_normal_force"]),
        "collection_p99_normal_force": float(collection_run["p99_normal_force"]),
        "baseline_p99_normal_force": float(baseline_run["p99_normal_force"]),
        "collection_final_depth": float(collection_summary.final_depth),
        "baseline_final_depth": float(baseline_summary.final_depth),
        "collection_final_lateral_error": float(collection_summary.final_lateral_error),
        "baseline_final_lateral_error": float(baseline_summary.final_lateral_error),
        "collection_torque_saturation_count": int(collection_summary.torque_saturation_count),
        "baseline_torque_saturation_count": int(baseline_summary.torque_saturation_count),
        "collection_max_position_error": float(collection_stats.max_position_error),
        "baseline_max_position_error": float(baseline_stats.max_position_error),
        "collection_max_lateral_tracking_error": float(collection_stats.max_lateral_tracking_error),
        "baseline_max_lateral_tracking_error": float(baseline_stats.max_lateral_tracking_error),
        "collection_max_vertical_tracking_error": float(collection_stats.max_vertical_tracking_error),
        "baseline_max_vertical_tracking_error": float(baseline_stats.max_vertical_tracking_error),
        "collection_final_position_error": float(collection_stats.final_position_error),
        "baseline_final_position_error": float(baseline_stats.final_position_error),
        "collection_step_count": int(collection_run["step_count"]),
        "baseline_step_count": int(baseline_run["step_count"]),
        "collection_termination_condition_observed": str(collection_run["termination_condition_observed"]),
        "baseline_termination_condition_observed": str(baseline_run["termination_condition_observed"]),
        "collection_profile": collection_controller_spec.selected_profile,
        "baseline_profile": baseline_controller_spec.selected_profile,
        "collection_position_stiffness_mode": "explicit_matrix",
        "baseline_position_stiffness_mode": "diagonal_from_gains",
    }

    summary_payload = {
        "status": "passed",
        "scene": args.scene,
        "setting": args.setting,
        "renderer_mode": args.renderer_mode,
        "fallback_used": False,
        "trajectory_source": EPISODE_TRAJECTORY_SOURCE_EPISODE_SPEC_REPLAY,
        "episode_specs_path": str(args.episode_specs),
        "episode_spec_schema_version": EPISODE_SPEC_SCHEMA_VERSION,
        "episode_spec_id": episode_spec.episode_spec_id,
        "episode_id": int(episode_spec.episode_id),
        "trajectory_family": episode_spec.trajectory_family,
        "trajectory_family_id": int(episode_spec.trajectory_family_id),
        "trajectory_total_steps": int(episode_spec.total_steps),
        "profile_name": episode_spec.profile_name,
        "contact_condition_name": episode_spec.contact_condition_name,
        "hole_xy_offset": _to_json_ready(episode_spec.hole_xy_offset),
        "actual_hole_xy": _to_json_ready(episode_spec.actual_hole_xy),
        "trajectory_center_xy": _to_json_ready(episode_spec.trajectory_center_xy),
        "trajectory_minus_hole_xy": _to_json_ready(episode_spec.trajectory_minus_hole_xy),
        "collection_controller_run": collection_run,
        "baseline_controller_run": baseline_run,
        "collection_reference_episode": _load_collection_reference_row(
            args.collection_episodes_csv,
            episode_id=int(episode_spec.episode_id),
        ),
        "root_cause_classification": root_cause,
        "decision": decision,
        "rationale": rationale,
    }

    trace_fieldnames = [
        "controller_role",
        "step",
        "phase",
        "target_x",
        "target_y",
        "target_z",
        "actual_x",
        "actual_y",
        "actual_z",
        "position_error",
        "lateral_error",
        "depth",
        "normal_force",
        "tangential_force",
        "penetration_depth",
        "torque_saturated",
        "in_contact",
    ]
    decimated_trace_rows = [
        row for row in collection_trace_rows + baseline_trace_rows if int(row["step"]) % int(args.trace_stride) == 0
    ]
    comparison_fieldnames = list(comparison_row.keys())

    _write_json(output_root / "controller_profile_replay_summary.json", summary_payload)
    _write_json(
        output_root / "controller_profile_replay_metadata.json",
        {
            "episode_specs_path": str(args.episode_specs),
            "episode_spec_id": episode_spec.episode_spec_id,
            "episode_id": int(episode_spec.episode_id),
            "episode_spec_schema_version": EPISODE_SPEC_SCHEMA_VERSION,
            "trajectory_source": EPISODE_TRAJECTORY_SOURCE_EPISODE_SPEC_REPLAY,
            "collection_controller_spec": collection_controller_spec.to_dict(
                simulation_dt_seconds=simulation_dt_seconds
            ),
            "baseline_controller_spec": baseline_controller_spec.to_dict(
                simulation_dt_seconds=simulation_dt_seconds
            ),
        },
    )
    _write_csv(output_root / "controller_profile_replay_episode_metrics.csv", [comparison_row], fieldnames=comparison_fieldnames)
    _write_csv(output_root / "controller_profile_replay_trace.csv", decimated_trace_rows, fieldnames=trace_fieldnames)

    report_lines = [
        "# Track A Phase 1b Controller Profile Replay Audit",
        "",
        "- status: passed",
        "- scope: diagnosis only; no training, no formal evaluation, no smoothing",
        f"- scene: {args.scene}",
        f"- setting: {args.setting}",
        f"- trajectory_source: {EPISODE_TRAJECTORY_SOURCE_EPISODE_SPEC_REPLAY}",
        f"- episode_spec_id: {episode_spec.episode_spec_id}",
        f"- episode_id: {int(episode_spec.episode_id)}",
        f"- trajectory_family: {episode_spec.trajectory_family}",
        f"- total_steps: {int(episode_spec.total_steps)}",
        f"- collection_controller_profile: {collection_controller_spec.selected_profile}",
        f"- baseline_controller_profile: {baseline_controller_spec.selected_profile}",
        f"- decision: {decision}",
        f"- rationale: {rationale}",
        "",
        "The audit replays one known collection-style EpisodeSpec under two fixed controller profiles:",
        "`mid_high_collection` and `mid_high_baseline`.",
        "",
        f"collection_contact_detected: {bool(collection_summary.contact_detected)}",
        f"baseline_contact_detected: {bool(baseline_summary.contact_detected)}",
        f"collection_max_normal_force: {float(collection_summary.max_normal_force):.6f}",
        f"baseline_max_normal_force: {float(baseline_summary.max_normal_force):.6f}",
        f"collection_final_depth: {float(collection_summary.final_depth):.6f}",
        f"baseline_final_depth: {float(baseline_summary.final_depth):.6f}",
        f"collection_torque_saturation_count: {int(collection_summary.torque_saturation_count)}",
        f"baseline_torque_saturation_count: {int(baseline_summary.torque_saturation_count)}",
        "",
        "This artifact compares controller/execution behavior while keeping the EpisodeSpec fixed.",
    ]
    (output_root / "controller_profile_replay_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
