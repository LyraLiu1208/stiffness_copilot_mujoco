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
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    get_robustness_preset,
    sample_robustness_perturbations,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    DEFAULT_GAIN_CONFIG,
    RolloutConfig,
    run_fixed_stiffness_episode,
)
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


def _render_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    aggregate = summary["aggregate"]
    lines: list[str] = []
    lines.append("# Track A Fixed Controller Observation")
    lines.append("")
    lines.append("## Configuration")
    lines.append(f"- scenario_id: {summary['scenario_id']}")
    lines.append(f"- scene: {summary['scene']}")
    lines.append(f"- controller_id: {summary['controller_id']}")
    lines.append(f"- controller_profile: {summary['controller_profile']}")
    lines.append(f"- episodes: {summary['episodes']}")
    lines.append(f"- seed: {summary['seed']}")
    lines.append(f"- profile_name: {summary['profile_name']}")
    lines.append(f"- contact_condition_name: {summary['contact_condition_name']}")
    lines.append(f"- teleop_mode: {summary.get('teleop_mode')}")
    lines.append(f"- teleop_proxy_version: {summary.get('teleop_proxy_version')}")
    lines.append(f"- perturbation_source: {summary['perturbation_source']}")
    lines.append(f"- perturbation_reference_scene: {summary['perturbation_reference_scene']}")
    lines.append(f"- output_dir: {summary['output_dir']}")
    lines.append("")
    lines.append("## Aggregate")
    lines.append(f"- num_episodes: {aggregate['num_episodes']}")
    lines.append(f"- success_count: {aggregate['success_count']}")
    lines.append(f"- success_rate: {aggregate['success_rate']:.3f}")
    lines.append(f"- mean_max_contact_force: {aggregate['mean_max_contact_force']:.6f}")
    lines.append(f"- median_max_contact_force: {aggregate['median_max_contact_force']:.6f}")
    lines.append(f"- max_max_contact_force: {aggregate['max_max_contact_force']:.6f}")
    lines.append("")
    lines.append("## Per-episode")
    lines.append(
        "| episode_id | teleop_mode | insertion_success | max_contact_force | final_depth | final_lateral_error | final_orientation_error | axis_alignment_error | target_orientation | actual_ee_orientation | orientation_error |"
    )
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for row in rows:
        lines.append(
            "| {episode_id} | {teleop_mode} | {insertion_success} | {max_contact_force:.6f} | {final_depth:.6f} | {final_lateral_error:.6f} | {final_orientation_error:.6f} | {axis_alignment_error:.6f} | {target_orientation} | {actual_ee_orientation} | {orientation_error} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a fixed Track A controller on one scenario.")
    parser.add_argument("--scenario", type=str, required=True, help="Track A scenario identifier, e.g. polygon or star.")
    parser.add_argument("--controller-id", type=str, default="track_a_c600", help="Fixed controller_id to evaluate.")
    parser.add_argument(
        "--allow-controller-override",
        action="store_true",
        help="Allow evaluating a controller_id different from the scenario's registered observation/main controller.",
    )
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=9903)
    parser.add_argument(
        "--teleop-mode",
        type=str,
        choices=("position_only", "position_orientation"),
        default=None,
        help="Override the scene teleop mode for this run.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "artifacts" / "track_a_fixed_controller_observation",
    )
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    args = parser.parse_args(argv)

    scenario = get_track_a_scenario(args.scenario, scenarios_yaml=args.scenarios_yaml)
    expected_controller_id = scenario.main_controller_id or scenario.observation_controller_id
    if expected_controller_id is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} does not define a controller_id to evaluate.")
    if args.controller_id != expected_controller_id and not args.allow_controller_override:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} expects controller_id {expected_controller_id!r}, "
            f"got {args.controller_id!r}."
        )
    if scenario.scene is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} does not define a scene.")

    scene_spec = get_scene_spec(scenario.scene)
    rollout_config = RolloutConfig(config_path=scene_spec.config_path, gain_config_path=args.gain_config)
    controller_entry, controller_profile, gains = load_track_a_controller_runtime(
        args.controller_id,
        controllers_yaml=args.controllers_yaml,
        gain_config=args.gain_config,
    )

    circle_preset = get_robustness_preset("circle")
    preset = replace(
        circle_preset,
        scene=str(scenario.scene),
        setting_id=f"{scenario.scene}_circle_pipeline_like",
    )
    perturbations = sample_robustness_perturbations(
        scene=scenario.scene,
        episodes=args.episodes,
        seed=args.seed,
        preset=preset,
    )
    profile_name = scenario.profile_name or preset.setting_id
    contact_condition_name = scenario.contact_condition_name
    perturbation_reference_scene = circle_preset.scene

    scenario_root = args.output_root / scenario.scenario_id / args.controller_id
    profile_suffix = profile_name or scenario.scenario_id
    if contact_condition_name:
        profile_suffix = f"{profile_suffix}_{contact_condition_name}"
    teleop_mode = args.teleop_mode or scenario.teleop_mode or "position_only"
    run_name = f"{profile_suffix}_{args.episodes}ep_seed{args.seed}_{TELEOP_PROXY_VERSION}"
    output_dir = _available_output_dir(scenario_root, run_name)

    rows: list[dict[str, Any]] = []
    for episode_id, perturbation in enumerate(perturbations):
        summary = run_fixed_stiffness_episode(
            baseline=args.controller_id,
            seed=args.seed + episode_id,
            xy_offset=np.zeros(2, dtype=float),
            config=rollout_config,
            episode_id=episode_id,
            gains=gains,
            profile=controller_profile,
            position_stiffness_matrix=controller_entry.position_stiffness_matrix,
            stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
            perturbation=perturbation,
            teleop_mode=teleop_mode,
        )
        rows.append(
            {
                "episode_id": int(episode_id),
                "seed": int(args.seed + episode_id),
                "teleop_mode": summary.teleop_mode,
                "insertion_success": bool(summary.depth_reached),
                "max_contact_force": float(summary.max_normal_force),
                "final_depth": float(summary.final_depth),
                "final_lateral_error": float(summary.final_lateral_error),
                "final_orientation_error": float(summary.final_orientation_error),
                "axis_alignment_error": float(summary.axis_alignment_error),
                "target_orientation": None if summary.target_rotation is None else summary.target_rotation.tolist(),
                "actual_ee_orientation": None if summary.actual_ee_rotation is None else summary.actual_ee_rotation.tolist(),
                "orientation_error": None
                if summary.orientation_error_vector is None
                else summary.orientation_error_vector.tolist(),
                "contact_detected": bool(summary.contact_detected),
                "hole_contact_detected": bool(summary.hole_contact_detected),
                "depth_reached": bool(summary.depth_reached),
                "low_force_success": bool(summary.low_force_success),
                "contact_onset_step": int(summary.contact_onset_step),
                "max_tangential_force": float(summary.max_tangential_force),
                "max_penetration_depth": float(summary.max_penetration_depth),
                "torque_saturation_count": int(summary.torque_saturation_count),
                "perturbation": summary.perturbation,
            }
        )
        print(
            f"scenario={scenario.scenario_id} episode={episode_id:03d} "
            f"insertion_success={rows[-1]['insertion_success']} "
            f"max_contact_force={rows[-1]['max_contact_force']:.6f}"
        )

    aggregate = _aggregate_rows(rows)
    summary_payload: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "scene": scenario.scene,
        "status": scenario.status,
        "controller_id": args.controller_id,
        "controller_profile": controller_profile,
        "teleop_mode": teleop_mode,
        "teleop_proxy_version": TELEOP_PROXY_VERSION,
        "scenario_main_controller_id": scenario.main_controller_id,
        "scenario_observation_controller_id": scenario.observation_controller_id,
        "profile_name": profile_name,
        "contact_condition_name": contact_condition_name,
        "perturbation_source": "circle_pipeline",
        "perturbation_reference_scene": perturbation_reference_scene,
        "episodes": int(args.episodes),
        "seed": int(args.seed),
        "aggregate": aggregate,
        "controller_matrix": controller_entry.position_stiffness_matrix.tolist(),
        "scenario_metadata": scenario.to_metadata(),
        "output_dir": str(output_dir),
        "scenario_root": str(scenario_root),
    }

    _write_json(output_dir / "summary.json", summary_payload)
    _write_json(output_dir / "run_config.json", summary_payload)
    _write_csv(
        output_dir / "episode_metrics.csv",
        rows,
        fieldnames=[
            "episode_id",
            "seed",
            "teleop_mode",
            "insertion_success",
            "max_contact_force",
            "final_depth",
            "final_lateral_error",
            "final_orientation_error",
            "axis_alignment_error",
            "target_orientation",
            "actual_ee_orientation",
            "orientation_error",
            "contact_detected",
            "hole_contact_detected",
            "depth_reached",
            "low_force_success",
            "contact_onset_step",
            "max_tangential_force",
            "max_penetration_depth",
            "torque_saturation_count",
            "perturbation",
        ],
    )
    (output_dir / "report.md").write_text(_render_report(summary_payload, rows), encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(f"output_dir: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
