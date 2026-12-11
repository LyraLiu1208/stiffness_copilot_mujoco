from __future__ import annotations

import argparse
import json
import numpy as np
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MJPYTHON = Path("/opt/anaconda3/bin/mjpython")
BUILD_PYTHON = Path("/opt/anaconda3/bin/python")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.controllers.track_a_controllers import load_track_a_controller_runtime  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import canonical_eye_in_hand_camera_pose, validate_canonical_eye_in_hand_camera_config  # noqa: E402

DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "track_a_controller_consistent"
DEFAULT_CONTROLLERS_YAML = ROOT / "configs" / "track_a_controllers.yaml"


def _run_command(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def _resolve_collection_raw_dataset(collection_output_root: Path, collection_run_name: str) -> Path:
    candidates = sorted(
        collection_output_root.glob(f"{collection_run_name}*/raw_collection.npz"),
        key=lambda path: path.stat().st_mtime if path.exists() else -1.0,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Could not locate raw_collection.npz under {collection_output_root} for run_name {collection_run_name!r}."
        )
    return candidates[0]


def _resolve_collection_dataset(collection_output_root: Path, collection_run_name: str) -> Path:
    candidates = sorted(
        collection_output_root.glob(f"{collection_run_name}*/eligible_residual_bc.npz"),
        key=lambda path: path.stat().st_mtime if path.exists() else -1.0,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Could not locate eligible_residual_bc.npz under {collection_output_root} for run_name {collection_run_name!r}."
        )
    return candidates[0]


def _resolve_collection_metadata(collection_dataset: Path) -> dict[str, Any]:
    with np.load(collection_dataset, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Track A Controller-Consistent Pipeline")
    lines.append("")
    lines.append("## Configuration")
    for key in (
        "controller_id",
        "scenario_id",
        "scenario_status",
        "scenario_main_controller_id",
        "scenario_observation_controller_id",
        "scenario_teleop_mode",
        "scenario_residual_dim",
        "scenario_residual_parameterization",
        "scenario_root",
        "controllers_yaml",
        "collection_dataset",
        "policy_path",
        "paired_output_root",
        "seed_collection",
        "seed_paired",
    ):
        lines.append(f"- {key}: {payload[key]}")
    lines.append("")
    lines.append("## Results")
    lines.append(f"- controller_policy_consistency_passed: {payload['controller_policy_consistency_passed']}")
    lines.append(f"- collection_controller_id: {payload['collection_metadata'].get('collection_controller_id')}")
    lines.append(f"- paired_baseline_controller_id: {payload['paired_summary']['baseline_controller_id']}")
    lines.append(f"- paired_reference_controller_id: {payload['paired_summary']['reference_controller_id']}")
    lines.append(f"- paired_baseline_success_rate: {payload['paired_summary']['baseline_success_rate']}")
    lines.append(f"- paired_residual_success_rate: {payload['paired_summary']['residual_success_rate']}")
    lines.append(f"- paired_baseline_mean_max_contact_force: {payload['paired_summary']['baseline_mean_max_contact_force']}")
    lines.append(f"- paired_residual_mean_max_contact_force: {payload['paired_summary']['residual_mean_max_contact_force']}")
    if payload.get("paired_summary_path"):
        lines.append(f"- paired_summary_path: {payload['paired_summary_path']}")
    if payload.get("policy_metadata_path"):
        lines.append(f"- policy_metadata_path: {payload['policy_metadata_path']}")
    if payload.get("collection_dataset_path"):
        lines.append(f"- collection_dataset_path: {payload['collection_dataset_path']}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("Track A controller-consistent pipeline completed with the same controller_id across collection, training, and paired screening.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Track A controller-consistent collection -> training -> paired pipeline.")
    parser.add_argument("--controller-id", required=True)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--scenario", type=str, default="circle")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--episodes-collection", type=int, default=80)
    parser.add_argument("--episodes-paired", type=int, default=20)
    parser.add_argument("--seed-collection", type=int, default=9903)
    parser.add_argument("--seed-paired", type=int, default=9400)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--sample-stride", type=int, default=50)
    parser.add_argument("--image-stride", type=int, default=50)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--contact-profile", type=str, default="circle_calibrated_v1_global_hole_fixed_contact")
    parser.add_argument("--contact-condition-name", type=str, default="light_clearance_m0p0003")
    parser.add_argument("--fixed-clearance-delta", type=float, default=-0.0003)
    parser.add_argument("--fixed-friction-scale", type=float, default=1.15)
    parser.add_argument("--fixed-peg-tilt-x", type=float, default=0.0087)
    parser.add_argument("--fixed-peg-tilt-y", type=float, default=-0.0087)
    parser.add_argument("--fixed-teleop-noise-cycles", type=float, default=1.0)
    parser.add_argument("--fixed-teleop-noise-phase-x", type=float, default=0.0)
    parser.add_argument("--fixed-teleop-noise-phase-y", type=float, default=1.5707963267948966)
    parser.add_argument("--fixed-teleop-noise-xy-amplitude", type=float, default=0.001)
    args = parser.parse_args(argv)

    scenario = get_track_a_scenario(args.scenario, scenarios_yaml=args.scenarios_yaml)
    # Polygon/star are still marked calibration_pending in the registry, but we
    # intentionally allow them here so the same controller-consistent pipeline
    # can run across all three scenes.
    if scenario.status not in {"completed", "observation_pending", "in_progress", "full_pipeline_running", "calibration_pending"}:
        raise ValueError(f"Track A scenario {scenario.scenario_id!r} has unsupported status {scenario.status!r}.")
    scenario_controller_id = scenario.main_controller_id or scenario.observation_controller_id
    if scenario_controller_id is None:
        raise ValueError(
            f"Track A scenario {scenario.scenario_id!r} must define main_controller_id or observation_controller_id."
        )
    if args.controller_id != scenario_controller_id:
        raise ValueError(
            f"Controller-consistent pipeline for scenario {scenario.scenario_id!r} requires controller_id={scenario_controller_id!r}, "
            f"got {args.controller_id!r}."
        )

    controller_id = args.controller_id
    controller_entry, _, _ = load_track_a_controller_runtime(
        controller_id,
        controllers_yaml=args.controllers_yaml,
    )
    scenario_output_root = args.output_root if scenario.scenario_id == "circle" else args.output_root / scenario.scenario_id
    output_root = scenario_output_root / controller_id
    dataset_root = output_root / "datasets"
    model_root = output_root / "models"
    paired_root = output_root / "evaluations" / f"{controller_id}_objective_{args.episodes_paired}ep"

    collection_output_root = dataset_root / controller_id
    scenario_profile_name = scenario.contact_profile or scenario.profile_name or args.contact_profile
    scenario_contact_condition_name = scenario.contact_condition_name or args.contact_condition_name
    scenario_teleop_mode = scenario.teleop_mode or "position_only"
    controlled_contact_profile = scenario.controlled_contact_profile
    scene_spec = get_scene_spec(scenario.scene)
    if scene_spec.config_path is None:
        raise ValueError(f"Scene spec for {scenario.scene!r} does not provide a config_path.")
    validate_canonical_eye_in_hand_camera_config(load_scene_config(scene_spec.config_path))
    collection_profile_suffix = f"{scenario_profile_name}_{scenario_contact_condition_name}" if scenario_contact_condition_name else str(scenario_profile_name)
    collection_run_name = f"{scenario.setting}_open_loop_{args.episodes_collection}ep_seed{args.seed_collection}_{collection_profile_suffix}"
    policy_path = model_root / f"{controller_id}_{args.episodes_collection}ep.npz"

    collection_cmd = [
        str(MJPYTHON),
        str(ROOT / "scripts" / "collect_randomized_open_loop_residual_bc_dataset.py"),
        "--episodes",
        str(args.episodes_collection),
        "--seed",
        str(args.seed_collection),
        "--output-root",
        str(collection_output_root),
        "--save-rgb",
        "--raw-only",
        "--camera-name",
        args.camera_name,
        "--image-width",
        str(args.image_width),
        "--image-height",
        str(args.image_height),
        "--image-stride",
        str(args.image_stride),
        "--sample-stride",
        str(args.sample_stride),
        "--renderer-mode",
        args.renderer_mode,
        "--controllers-yaml",
        str(args.controllers_yaml),
        "--scenario",
        scenario.scenario_id,
        "--controller-id",
        controller_id,
        "--teleop-mode",
        scenario_teleop_mode,
        "--contact-profile",
        str(scenario_profile_name),
        "--contact-condition-name",
        str(scenario_contact_condition_name if scenario_contact_condition_name is not None else args.contact_condition_name),
        "--fixed-clearance-delta",
        str(controlled_contact_profile.clearance_delta if controlled_contact_profile is not None else args.fixed_clearance_delta),
        "--fixed-friction-scale",
        str(controlled_contact_profile.friction_scale if controlled_contact_profile is not None else args.fixed_friction_scale),
        "--fixed-peg-tilt-x",
        str(controlled_contact_profile.peg_tilt_x if controlled_contact_profile is not None else args.fixed_peg_tilt_x),
        "--fixed-peg-tilt-y",
        str(controlled_contact_profile.peg_tilt_y if controlled_contact_profile is not None else args.fixed_peg_tilt_y),
        "--fixed-teleop-noise-cycles",
        str(controlled_contact_profile.teleop_noise_cycles if controlled_contact_profile is not None else args.fixed_teleop_noise_cycles),
        "--fixed-teleop-noise-phase-x",
        str(controlled_contact_profile.teleop_noise_phase_x if controlled_contact_profile is not None else args.fixed_teleop_noise_phase_x),
        "--fixed-teleop-noise-phase-y",
        str(controlled_contact_profile.teleop_noise_phase_y if controlled_contact_profile is not None else args.fixed_teleop_noise_phase_y),
        "--fixed-teleop-noise-xy-amplitude",
        str(controlled_contact_profile.teleop_noise_xy_amplitude if controlled_contact_profile is not None else args.fixed_teleop_noise_xy_amplitude),
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    _run_command(collection_cmd)
    raw_collection_dataset = _resolve_collection_raw_dataset(collection_output_root, collection_run_name)
    build_cmd = [
        str(BUILD_PYTHON),
        str(ROOT / "scripts" / "build_eligible_residual_bc_dataset.py"),
        str(raw_collection_dataset),
        "--output",
        str(raw_collection_dataset.parent / "eligible_residual_bc.npz"),
        "--label-k-min",
        "300",
        "--label-k-max",
        "600",
    ]
    _run_command(build_cmd)
    collection_dataset = _resolve_collection_dataset(collection_output_root, collection_run_name)
    collection_metadata = _resolve_collection_metadata(collection_dataset)
    collection_camera_pose = collection_metadata.get("eye_in_hand_camera_pose")
    if not isinstance(collection_camera_pose, dict):
        raise ValueError("Collection dataset metadata is missing canonical eye-in-hand camera pose provenance.")
    expected_camera_pose = canonical_eye_in_hand_camera_pose(args.camera_name)
    for key in ("camera_name", "attachment_parent", "mount_type"):
        if collection_camera_pose.get(key) != expected_camera_pose[key]:
            raise ValueError(
                f"Collection dataset eye_in_hand_camera_pose.{key} must be {expected_camera_pose[key]!r}, "
                f"observed {collection_camera_pose.get(key)!r}."
            )
    for key in ("pos", "forward", "up"):
        if not np.allclose(collection_camera_pose.get(key), expected_camera_pose[key], atol=1e-12, rtol=0.0):
            raise ValueError(
                f"Collection dataset eye_in_hand_camera_pose.{key} must be {expected_camera_pose[key]!r}, "
                f"observed {collection_camera_pose.get(key)!r}."
            )
    if not np.isclose(float(collection_camera_pose.get("fovy", 0.0)), float(expected_camera_pose["fovy"]), atol=1e-12, rtol=0.0):
        raise ValueError(
            f"Collection dataset eye_in_hand_camera_pose.fovy must be {expected_camera_pose['fovy']!r}, "
            f"observed {collection_camera_pose.get('fovy')!r}."
        )
    expected_collection_spec = BaseStiffnessSpec.from_matrix(
        controller_entry.position_stiffness_matrix,
        active_groups=scene_spec.active_groups,
        active_group_names=scene_spec.active_group_names,
        residual_bound=scene_spec.residual_bound,
    )
    observed_collection_spec = BaseStiffnessSpec.from_metadata(collection_metadata["base_stiffness_spec"])
    if (
        observed_collection_spec.active_groups != expected_collection_spec.active_groups
        or observed_collection_spec.active_group_names != expected_collection_spec.active_group_names
        or not np.allclose(
            observed_collection_spec.residual_bounds,
            expected_collection_spec.residual_bounds,
            atol=1e-12,
            rtol=0.0,
        )
    ):
        raise ValueError(
            "Collection dataset residual contract does not match the scenario scene contract. "
            f"Expected groups {expected_collection_spec.active_groups} / names {expected_collection_spec.active_group_names}, "
            f"observed groups {observed_collection_spec.active_groups} / names {observed_collection_spec.active_group_names}."
        )
    paired_episode_specs = collection_dataset.parent / "episode_specs.jsonl"
    paired_collection_episodes_csv = collection_dataset.parent / "episodes.csv"
    training_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_vision_residual_bc.py"),
        "--dataset",
        str(collection_dataset),
        "--output",
        str(policy_path),
        "--controller-id",
        controller_id,
        "--controllers-yaml",
        str(args.controllers_yaml),
        "--epochs",
        "10",
        "--validation-patience",
        "3",
        "--seed",
        "11",
        "--hidden-dim",
        "32",
        "--lr",
        "0.01",
    ]
    paired_cmd = [
        str(MJPYTHON),
        str(ROOT / "scripts" / "run_track_a_paired_screening_v2.py"),
        "--episode-specs",
        str(paired_episode_specs),
        "--collection-episodes-csv",
        str(paired_collection_episodes_csv),
        "--policy",
        str(policy_path),
        "--controllers-yaml",
        str(args.controllers_yaml),
        "--scenarios-yaml",
        str(args.scenarios_yaml),
        "--scenario",
        scenario.scenario_id,
        "--output-root",
        str(paired_root),
        "--episodes",
        str(args.episodes_paired),
        "--renderer-mode",
        args.renderer_mode,
        "--seed",
        str(args.seed_paired),
    ]
    _run_command(training_cmd)
    _run_command(paired_cmd)

    policy_meta_path = policy_path
    paired_summary_path = paired_root / "paired_v2_summary.json"
    paired_metadata_path = paired_root / "paired_v2_metadata.json"
    paired_summary = {}
    if paired_summary_path.exists():
        paired_summary = json.loads(paired_summary_path.read_text(encoding="utf-8"))
    paired_metadata = {}
    if paired_metadata_path.exists():
        paired_metadata = json.loads(paired_metadata_path.read_text(encoding="utf-8"))
    report_payload = {
        "controller_id": controller_id,
        "scenario_id": scenario.scenario_id,
        "scenario_status": scenario.status,
        "scenario_main_controller_id": scenario.main_controller_id,
        "scenario_observation_controller_id": scenario.observation_controller_id,
        "scenario_teleop_mode": scenario_teleop_mode,
        "scenario_residual_dim": scenario.residual_dim,
        "scenario_residual_parameterization": scenario.residual_parameterization,
        "scenario_root": str(scenario_output_root),
        "controllers_yaml": str(args.controllers_yaml),
        "scenarios_yaml": str(args.scenarios_yaml),
        "collection_dataset": str(collection_dataset),
        "collection_dataset_path": str(collection_dataset),
        "policy_path": str(policy_path),
        "policy_metadata_path": str(policy_meta_path),
        "paired_output_root": str(paired_root),
        "paired_summary_path": str(paired_summary_path),
        "paired_metadata_path": str(paired_metadata_path),
        "seed_collection": int(args.seed_collection),
        "seed_paired": int(args.seed_paired),
        "controller_policy_consistency_passed": bool(
            paired_metadata.get("controller_policy_consistency_passed", False)
        ),
        "collection_metadata": {
            "collection_controller_id": collection_metadata.get("collection_controller_id"),
            "collection_stiffness_matrix": collection_metadata.get("collection_stiffness_matrix"),
            "controllers_yaml": collection_metadata.get("controllers_yaml"),
            "scenario": collection_metadata.get("scenario"),
            "setting_id": collection_metadata.get("setting_id"),
        },
        "paired_summary": {
            "baseline_controller_id": paired_metadata.get("baseline_controller_id"),
            "reference_controller_id": paired_metadata.get("reference_controller_id"),
            "baseline_success_rate": paired_summary.get("baseline_success_rate"),
            "residual_success_rate": paired_summary.get("residual_success_rate"),
            "baseline_mean_max_contact_force": paired_summary.get("baseline_mean_max_contact_force"),
            "residual_mean_max_contact_force": paired_summary.get("residual_mean_max_contact_force"),
        },
    }
    _write_json(output_root / "track_a_controller_consistent_pipeline_report.json", report_payload)
    _write_report(output_root / "track_a_controller_consistent_pipeline_report.md", report_payload)
    print(json.dumps(report_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
