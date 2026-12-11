from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.stiffness_command_smoothing import StiffnessCommandSmoothingConfig  # noqa: E402
from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    load_track_a_controller_runtime,
    load_track_a_controllers_registry,
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.episodes import EpisodeSpec  # noqa: E402
from stiffness_copilot_mujoco.episodes.teleop_proxy import (  # noqa: E402
    TELEOP_MODE_POSITION_ORIENTATION,
    build_target_orientations,
)
from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    TRAJECTORY_FAMILIES,
    generate_open_loop_trajectory,
)
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.robustness import get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import DEFAULT_GAIN_CONFIG, RolloutConfig, run_fixed_stiffness_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import ROOT as REPO_ROOT  # noqa: E402


FIXED_SMOOTHING_CONFIG = StiffnessCommandSmoothingConfig(
    enabled=True,
    method="diagonal_ema",
    alpha=0.2,
    policy_update_period_steps=6,
    hold_between_updates=True,
)
TELEOP_PROXY_VERSION = "orientation_aware_teleop_proxy_v1"

SCENE_DEFAULT_CONTROLLER_IDS: dict[str, tuple[str, ...]] = {
    "polygon": (
        "track_a_c500",
        "track_a_c600",
        "track_a_c700",
        "track_a_c800",
        "track_a_c900",
        "track_a_c1000",
    ),
    "star": (
        "track_a_c600",
        "track_a_c700",
        "track_a_c800",
        "track_a_c900",
        "track_a_c1000",
        "track_a_c1200",
    ),
}


def _csv_ready(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_ready(value) for key, value in row.items()})


def _available_output_dir(output_root: Path, run_name: str) -> Path:
    candidate = output_root / run_name
    rerun = 0
    while candidate.exists():
        rerun += 1
        candidate = output_root / f"{run_name}_rerun{rerun}"
    candidate.mkdir(parents=True)
    return candidate


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    success = np.asarray([bool(row["insertion_success"]) for row in rows], dtype=bool)
    force = np.asarray([float(row["max_contact_force"]) for row in rows], dtype=float)
    return {
        "num_episodes": int(len(rows)),
        "success_count": int(success.sum()),
        "success_rate": float(success.mean()) if success.size else 0.0,
        "mean_max_contact_force": float(force.mean()) if force.size else 0.0,
        "median_max_contact_force": float(np.median(force)) if force.size else 0.0,
        "max_max_contact_force": float(force.max()) if force.size else 0.0,
    }


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float, str]:
    return (
        -float(row["success_rate"]),
        float(row["mean_max_contact_force"]),
        float(row["max_max_contact_force"]),
        str(row["controller_id"]),
    )


def _render_confirmation_command(*, scenario: str, controller_id: str, controllers_yaml: Path, scenarios_yaml: Path, episodes: int, seed: int, output_root: Path) -> str:
    return (
        "PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/sweep_track_a_fixed_controllers_by_scene.py "
        f"--scenario {scenario} --scenarios-yaml {scenarios_yaml} --controllers-yaml {controllers_yaml} "
        f"--controller-ids {controller_id} --episodes {episodes} --seed {seed} --output-root {output_root}"
    )


def _build_episode_specs(
    *,
    scenario: str,
    teleop_mode: str,
    episodes: int,
    seed: int,
    rollout_config: RolloutConfig,
) -> tuple[EpisodeSpec, ...]:
    circle_preset = get_robustness_preset("circle")
    circle_like_preset = replace(circle_preset, scene=scenario, setting_id=f"{scenario}_circle_pipeline_like")

    preset_seed = np.random.SeedSequence(seed)
    perturbation_seq, trajectory_seq = preset_seed.spawn(2)
    perturbation_seed = int(perturbation_seq.generate_state(1, dtype=np.uint32)[0])
    trajectory_seed = int(trajectory_seq.generate_state(1, dtype=np.uint32)[0])

    perturbations = sample_robustness_perturbations(scene=scenario, episodes=episodes, seed=perturbation_seed, preset=circle_like_preset)
    trajectory_rng = np.random.default_rng(trajectory_seed)
    scene_spec = get_scene_spec(scenario)
    nominal_scene_config = load_scene_config(scene_spec.config_path)
    nominal_hole_position = np.asarray(nominal_scene_config["hole"]["pos"], dtype=float)
    nominal_hole_xy = np.asarray(nominal_hole_position[:2], dtype=float)

    specs: list[EpisodeSpec] = []
    for episode_id, perturbation in enumerate(perturbations):
        family = TRAJECTORY_FAMILIES[episode_id % len(TRAJECTORY_FAMILIES)]
        plan = generate_open_loop_trajectory(
            family=family,
            rng=trajectory_rng,
            perturbation=perturbation,
            base_config=rollout_config,
        )
        episode_target_rotations = None
        if teleop_mode == TELEOP_MODE_POSITION_ORIENTATION:
            episode_target_rotations = build_target_orientations(
                nominal_scene_config,
                total_steps=plan.total_steps,
                teleop_mode=teleop_mode,
            )
        specs.append(
            EpisodeSpec.create(
                episode_id=episode_id,
                seed=seed + episode_id,
                scene=scenario,
                setting_id=f"{scenario}_circle_pipeline_like",
                profile_name=f"{scenario}_controller_search_v1",
                contact_condition_name="circle_pipeline_like",
                nominal_hole_position=nominal_hole_position,
                nominal_hole_xy=nominal_hole_xy,
                hole_xy_offset=np.asarray(perturbation.hole_xy_offset, dtype=float),
                hole_yaw_offset=float(perturbation.hole_yaw_offset),
                hole_xy_radius=float(circle_like_preset.hole_xy_radius),
                hole_xy_offset_semantics="global_object_placement",
                hole_xy_offset_distribution=f"uniform_disk(radius={circle_like_preset.hole_xy_radius:g})",
                trajectory_follows_randomized_hole=True,
                contact_generation_parameters_fixed=True,
                fixed_contact_condition={
                    "teleop_noise_xy_amplitude": float(perturbation.teleop_noise_xy_amplitude),
                    "teleop_noise_cycles": float(perturbation.teleop_noise_cycles),
                    "teleop_noise_phase_x": float(perturbation.teleop_noise_phase_x),
                    "teleop_noise_phase_y": float(perturbation.teleop_noise_phase_y),
                    "clearance_delta": float(perturbation.clearance_delta),
                    "friction_scale": float(perturbation.friction_scale),
                    "peg_tilt_x": float(perturbation.peg_tilt_x),
                    "peg_tilt_y": float(perturbation.peg_tilt_y),
                    "fixed_hole_yaw_offset": float(perturbation.hole_yaw_offset),
                },
                trajectory_source="open_loop_family_episode_spec",
                trajectory_family=plan.family,
                trajectory_family_id=plan.family_id,
                trajectory_parameters=plan.parameters,
                teleop_mode=teleop_mode,
                target_rotations=episode_target_rotations,
                target_offsets=plan.target_offsets,
                phase_ids=plan.phase_ids,
                total_steps=plan.total_steps,
            )
        )
    return tuple(specs)


def _render_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# Track A Fixed Controller Search")
    lines.append("")
    lines.append("## Configuration")
    lines.append(f"- scenario_id: {summary['scenario_id']}")
    lines.append(f"- scene: {summary['scene']}")
    lines.append(f"- status: {summary['status']}")
    lines.append(f"- teleop_mode: {summary.get('teleop_mode')}")
    lines.append(f"- teleop_proxy_version: {summary.get('teleop_proxy_version')}")
    lines.append(f"- perturbation_reference_scene: {summary['perturbation_reference_scene']}")
    lines.append(f"- perturbation_source: {summary['perturbation_source']}")
    lines.append(f"- seed: {summary['seed']}")
    lines.append(f"- episodes: {summary['episodes']}")
    lines.append(f"- output_dir: {summary['output_dir']}")
    lines.append("")
    lines.append("## Recommendation")
    lines.append(f"- recommended_controller_id: {summary['recommended_controller_id']}")
    lines.append(f"- best_observed_controller_id: {summary['best_observed_controller_id']}")
    lines.append(f"- registry_best_observed_controller_id: {summary['registry_best_observed_controller_id']}")
    lines.append(f"- high_success_requirement_met: {summary['high_success_requirement_met']}")
    if summary.get("confirmation_command"):
        lines.append(f"- confirmation_command: {summary['confirmation_command']}")
    lines.append("")
    lines.append("## Ranked Controllers")
    lines.append("| controller_id | num_episodes | success_count | success_rate | mean_max_contact_force | median_max_contact_force | max_max_contact_force | high_success_requirement_met |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for item in sorted(summary["controller_metrics"], key=_selection_key):
        lines.append(
            "| {controller_id} | {num_episodes} | {success_count} | {success_rate:.3f} | {mean_max_contact_force:.6f} | {median_max_contact_force:.6f} | {max_max_contact_force:.6f} | {high_success_requirement_met} |".format(
                **item
            )
        )
    lines.append("")
    lines.append("## Episodes")
    lines.append(
        "| controller_id | episode_id | trajectory_family | teleop_mode | insertion_success | max_contact_force | final_orientation_error | axis_alignment_error | target_orientation | actual_ee_orientation | orientation_error |"
    )
    lines.append("| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |")
    for row in rows:
        lines.append(
            "| {controller_id} | {episode_id} | {trajectory_family} | {teleop_mode} | {insertion_success} | {max_contact_force:.6f} | {final_orientation_error:.6f} | {axis_alignment_error:.6f} | {target_orientation} | {actual_ee_orientation} | {orientation_error} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search Track A fixed controllers by scene using circle-pipeline disturbances.")
    parser.add_argument("--scenario", type=str, required=True, choices=sorted(SCENE_DEFAULT_CONTROLLER_IDS))
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--controller-ids", nargs="+", default=None)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=10101)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "artifacts" / "track_a_fixed_controller_search")
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    args = parser.parse_args(argv)

    scenario = get_track_a_scenario(args.scenario, scenarios_yaml=args.scenarios_yaml)
    if scenario.scene is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} does not define a scene.")
    if scenario.scene != args.scenario:
        raise ValueError(f"Scenario {scenario.scenario_id!r} declares scene {scenario.scene!r}, expected {args.scenario!r}.")

    controller_ids = tuple(args.controller_ids or SCENE_DEFAULT_CONTROLLER_IDS[args.scenario])
    if not controller_ids:
        raise ValueError("--controller-ids must contain at least one controller_id.")

    registry = load_track_a_controllers_registry(args.controllers_yaml)
    missing = [controller_id for controller_id in controller_ids if controller_id not in registry]
    if missing:
        raise KeyError(f"Unknown controller ids in sweep: {missing}")

    rollout_config = RolloutConfig(config_path=get_scene_spec(args.scenario).config_path, gain_config_path=args.gain_config)
    teleop_mode = scenario.teleop_mode or "position_only"
    episode_specs = _build_episode_specs(
        scenario=args.scenario,
        teleop_mode=teleop_mode,
        episodes=args.episodes,
        seed=args.seed,
        rollout_config=rollout_config,
    )

    all_rows: list[dict[str, Any]] = []
    controller_metrics: list[dict[str, Any]] = []
    for controller_id in controller_ids:
        entry, controller_profile, gains = load_track_a_controller_runtime(
            controller_id,
            controllers_yaml=args.controllers_yaml,
            gain_config=args.gain_config,
        )
        controller_rows: list[dict[str, Any]] = []
        print(f"scenario={args.scenario} controller={controller_id} start", flush=True)
        for episode_id, spec in enumerate(episode_specs):
            summary = run_fixed_stiffness_episode(
                baseline=controller_id,
                seed=args.seed + episode_id,
                xy_offset=np.zeros(2, dtype=float),
                config=rollout_config,
                episode_id=int(spec.episode_id),
                gains=gains,
                profile=controller_profile,
                position_stiffness_matrix=entry.position_stiffness_matrix,
                stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
                perturbation=None,
                episode_spec=spec,
            )
            row = {
                "scenario": args.scenario,
                "controller_id": controller_id,
                "episode_id": int(spec.episode_id),
                "episode_spec_id": spec.episode_spec_id,
                "trajectory_family": spec.trajectory_family,
                "teleop_mode": summary.teleop_mode,
                "insertion_success": bool(summary.depth_reached),
                "max_contact_force": float(summary.max_normal_force),
                "final_orientation_error": float(summary.final_orientation_error),
                "axis_alignment_error": float(summary.axis_alignment_error),
                "target_orientation": None if summary.target_rotation is None else summary.target_rotation.tolist(),
                "actual_ee_orientation": None if summary.actual_ee_rotation is None else summary.actual_ee_rotation.tolist(),
                "orientation_error": None
                if summary.orientation_error_vector is None
                else summary.orientation_error_vector.tolist(),
            }
            controller_rows.append(row)
            all_rows.append(row)
            print(
                f"scenario={args.scenario} controller={controller_id} episode={spec.episode_id:03d} "
                f"insertion_success={row['insertion_success']} max_contact_force={row['max_contact_force']:.6f}",
                flush=True,
            )
        metrics = _aggregate_rows(controller_rows)
        metrics.update(
            {
                "scenario": args.scenario,
                "controller_id": controller_id,
                "teleop_mode": teleop_mode,
                "high_success_requirement_met": bool(metrics["success_rate"] >= 0.95),
                "position_stiffness_matrix": entry.position_stiffness_matrix.tolist(),
                "controller_profile": controller_profile,
                "description": entry.description,
                "intended_role": entry.intended_role,
            }
        )
        controller_metrics.append(metrics)
        print(
            f"scenario={args.scenario} controller={controller_id} success_rate={metrics['success_rate']:.3f} "
            f"mean_force={metrics['mean_max_contact_force']:.6f}",
            flush=True,
        )

    ranked = sorted(controller_metrics, key=_selection_key)
    best_observed_controller_id = str(ranked[0]["controller_id"])
    qualifying = [item for item in ranked if bool(item["high_success_requirement_met"])]
    recommended_controller_id = str(qualifying[0]["controller_id"]) if qualifying else None
    high_success_requirement_met = bool(qualifying)
    registry_best_observed_controller_id = scenario.best_observed_controller_id or scenario.observation_controller_id
    candidate_controller_id = recommended_controller_id if high_success_requirement_met else None
    confirmation_command = None
    confirmation_pending = False
    if recommended_controller_id is not None:
        confirmation_pending = True
        confirmation_command = _render_confirmation_command(
            scenario=args.scenario,
            controller_id=recommended_controller_id,
            controllers_yaml=args.controllers_yaml,
            scenarios_yaml=args.scenarios_yaml,
            episodes=args.episodes,
            seed=args.seed + 1,
            output_root=args.output_root,
        )

    scenario_root = args.output_root / args.scenario
    run_name = f"{args.scenario}_{args.episodes}ep_seed{args.seed}_{'-'.join(controller_ids)}_{TELEOP_PROXY_VERSION}"
    output_dir = _available_output_dir(scenario_root, run_name)

    summary_payload: dict[str, Any] = {
        "registry_version": "track_a_fixed_controller_search_v1",
        "teleop_proxy_version": TELEOP_PROXY_VERSION,
        "scenario_id": args.scenario,
        "scene": scenario.scene,
        "status": scenario.status,
        "teleop_mode": teleop_mode,
        "seed": int(args.seed),
        "episodes": int(args.episodes),
        "controller_ids": list(controller_ids),
        "controller_metrics": controller_metrics,
        "ranked_controller_ids": [str(item["controller_id"]) for item in ranked],
        "best_observed_controller_id": best_observed_controller_id,
        "registry_best_observed_controller_id": registry_best_observed_controller_id,
        "recommended_controller_id": recommended_controller_id,
        "candidate_controller_id": candidate_controller_id,
        "high_success_requirement_met": high_success_requirement_met,
        "confirmation_pending": confirmation_pending,
        "confirmation_command": confirmation_command,
        "perturbation_source": "circle_pipeline",
        "perturbation_reference_scene": "circle",
        "circle_pipeline_preset": get_robustness_preset("circle").to_metadata(),
        "scenario_metadata": scenario.to_metadata(),
        "output_dir": str(output_dir),
        "scenario_root": str(scenario_root),
        "controllers_yaml": str(args.controllers_yaml),
        "scenarios_yaml": str(args.scenarios_yaml),
    }
    recommended_payload = {
        "scenario_id": args.scenario,
        "recommended_controller_id": recommended_controller_id,
        "best_observed_controller_id": best_observed_controller_id,
        "registry_best_observed_controller_id": registry_best_observed_controller_id,
        "candidate_controller_id": candidate_controller_id,
        "high_success_requirement_met": high_success_requirement_met,
        "confirmation_pending": confirmation_pending,
        "confirmation_command": confirmation_command,
        "controller_metrics": controller_metrics,
        "ranked_controller_ids": [str(item["controller_id"]) for item in ranked],
    }

    _write_json(output_dir / "controller_sweep_summary.json", summary_payload)
    _write_json(output_dir / "recommended_controller.json", recommended_payload)
    _write_csv(
        output_dir / "controller_sweep_episodes.csv",
        all_rows,
        fieldnames=[
            "scenario",
            "controller_id",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "teleop_mode",
            "insertion_success",
            "max_contact_force",
            "final_orientation_error",
            "axis_alignment_error",
            "target_orientation",
            "actual_ee_orientation",
            "orientation_error",
        ],
    )
    (output_dir / "controller_sweep_report.md").write_text(_render_report(summary_payload, all_rows), encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(f"output_dir: {output_dir}")
    if confirmation_command is not None:
        print(confirmation_command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
