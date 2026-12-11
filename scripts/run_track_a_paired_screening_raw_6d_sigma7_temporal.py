from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIGMA7_ROOT = ROOT.parent / "sigma7_teleop"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from run_track_a_paired_screening_raw import (  # noqa: E402
    RAW_TRACE_SCHEMA_VERSION,
    _build_stiffness_smoothing_config,
    _collection_rows_by_episode_id,
    _episode_quick_summary,
    _extract_trace_rows,
    _select_episode_specs,
    _write_csv,
    _write_json,
    _write_jsonl,
)
from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    get_track_a_controller,
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds  # noqa: E402
from stiffness_copilot_mujoco.evaluation.track_a_episode_runner import (  # noqa: E402
    TRACK_A_RUNNER_VERSION,
    TrackATraceStats,
    _make_controller_spec,
    _shared_episode_metadata,
    run_track_a_fixed_controller_episode,
    summarize_policy_metadata,
)
from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import DEFAULT_GAIN_CONFIG, RolloutConfig  # noqa: E402
from stiffness_copilot_mujoco.rollouts.vision_residual_bc import run_image_only_residual_bc_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import validate_canonical_eye_in_hand_camera_config  # noqa: E402


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
DEFAULT_6D_ROOT = ROOT / "artifacts" / "v2_complete_v6_6d_full_axis_v1"
DEFAULT_6D_OUTPUT_ROOT_NAME = "paired_screening_raw"
DEFAULT_6D_SEEDS = {
    "circle": 9201,
    "polygon_circle_logic_v1": 9202,
    "star_circle_logic_v1": 9203,
}
EXPECTED_OUTPUT_DIM = 6
EXPECTED_RESIDUAL_PARAMETERIZATION = "full_spd_cholesky_delta_6d"


def _load_sigma7_policy_api() -> tuple[Any, Any]:
    scripts_dir = SIGMA7_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        from _sigma7_temporal_policy import (  # type: ignore
            load_sigma7_residual_policy_runtime,
            validate_sigma7_track_a_residual_policy_metadata,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ModuleNotFoundError(
                "Loading Sigma7 temporal policies requires `torch` in the active Python environment."
            ) from exc
        raise

    return load_sigma7_residual_policy_runtime, validate_sigma7_track_a_residual_policy_metadata


def _resolve_scene_root(collection_root: Path, scene: str) -> Path:
    scene_root = collection_root / scene
    if not scene_root.exists():
        raise FileNotFoundError(f"6D scene root does not exist: {scene_root}")
    return scene_root


def _resolve_episode_specs(scene_root: Path, *, prefer_frozen_paired: bool) -> Path:
    if prefer_frozen_paired:
        candidate = scene_root / "frozen_paired_episode_specs.jsonl"
        if candidate.exists():
            return candidate
    candidate = scene_root / "episode_specs.jsonl"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find episode specs under {scene_root}")


def _resolve_collection_csv(scene_root: Path) -> Path:
    candidate = scene_root / "episodes.csv"
    if not candidate.exists():
        raise FileNotFoundError(f"Could not find collection episode CSV under {scene_root}")
    return candidate


def _load_sigma7_policy_runtime(path: Path) -> Any:
    load_runtime, validate_metadata = _load_sigma7_policy_api()
    runtime = load_runtime(path)
    metadata = dict(runtime.metadata)
    hard_failures = validate_metadata(metadata)
    if hard_failures:
        raise ValueError("Policy metadata guard failed: " + "; ".join(hard_failures))
    if int(metadata.get("output_dim", 0) or 0) != EXPECTED_OUTPUT_DIM:
        raise ValueError(
            f"Policy {path} is not a 6D policy: expected output_dim={EXPECTED_OUTPUT_DIM}, "
            f"observed {metadata.get('output_dim')!r}."
        )
    if metadata.get("residual_parameterization") != EXPECTED_RESIDUAL_PARAMETERIZATION:
        raise ValueError(
            f"Policy {path} is not on the full-axis 6D contract: expected "
            f"{EXPECTED_RESIDUAL_PARAMETERIZATION!r}, observed {metadata.get('residual_parameterization')!r}."
        )
    return runtime


def _run_sigma7_residual_episode(
    *,
    episode_spec: Any,
    policy_runtime: Any,
    policy_path: Path,
    reference_controller_id: str,
    reference_stiffness_matrix: np.ndarray,
    controllers_yaml: Path,
    config: RolloutConfig,
    seed: int,
    camera_name: str = "eye_in_hand_rgb",
    image_width: int = 128,
    image_height: int = 128,
    renderer_mode: str = "native",
    residual_scale: float = 1.0,
    stiffness_smoothing: Any = None,
    include_full_trace: bool = False,
) -> dict[str, Any]:
    reference_controller = get_track_a_controller(reference_controller_id, controllers_yaml=controllers_yaml)
    reference_matrix = np.asarray(reference_stiffness_matrix, dtype=float)
    if reference_matrix.shape != (3, 3):
        raise ValueError(f"reference_stiffness_matrix must have shape (3, 3), got {reference_matrix.shape}.")
    if not np.allclose(reference_matrix, reference_controller.position_stiffness_matrix, atol=1e-9, rtol=0.0):
        raise ValueError(
            "reference_stiffness_matrix does not match the registry entry for "
            f"reference_controller_id {reference_controller_id!r}."
        )
    policy_runtime.reset()
    result = run_image_only_residual_bc_episode(
        policy=policy_runtime,
        policy_path=policy_path,
        seed=seed,
        xy_offset=np.zeros(2, dtype=float),
        config=config,
        episode_id=int(episode_spec.episode_id),
        reference_controller_id=reference_controller_id,
        reference_stiffness_matrix=reference_matrix,
        camera_name=camera_name,
        image_width=image_width,
        image_height=image_height,
        renderer_mode=renderer_mode,
        residual_scale=residual_scale,
        stiffness_smoothing=stiffness_smoothing,
        episode_spec=episode_spec,
    )
    rows = [dict(row) for row in result.full_trace]
    normal_forces = [float(row.get("normal_force", 0.0)) for row in rows]
    simulation_dt_seconds = float(load_scene_config(config.config_path).get("physics", {}).get("timestep", 0.002))
    controller_spec = _make_controller_spec(
        config.gain_config_path,
        requested_profile=reference_controller_id,
        controller_role="residual_policy",
        position_stiffness_matrix=reference_matrix,
        position_stiffness_matrix_source=str(controllers_yaml),
    )
    trace_stats = TrackATraceStats(
        max_position_error=float(max((float(row.get("position_error", 0.0)) for row in rows), default=0.0)),
        max_lateral_tracking_error=float(max((abs(float(row.get("lateral_error", 0.0))) for row in rows), default=0.0)),
        max_vertical_tracking_error=float(
            max((abs(float(row.get("target_z", 0.0)) - float(row.get("actual_z", 0.0))) for row in rows), default=0.0)
        ),
        final_position_error=float(rows[-1].get("position_error", 0.0)) if rows else 0.0,
        final_actual_x=float(rows[-1].get("actual_x", 0.0)) if rows else 0.0,
        final_actual_y=float(rows[-1].get("actual_y", 0.0)) if rows else 0.0,
        final_actual_z=float(rows[-1].get("actual_z", 0.0)) if rows else 0.0,
        final_target_x=float(rows[-1].get("target_x", 0.0)) if rows else 0.0,
        final_target_y=float(rows[-1].get("target_y", 0.0)) if rows else 0.0,
        final_target_z=float(rows[-1].get("target_z", 0.0)) if rows else 0.0,
        steps=int(result.steps),
    )
    payload = _shared_episode_metadata(
        controller_profile=reference_controller_id,
        controller_id=reference_controller_id,
        controller_stiffness_matrix=reference_matrix,
        controllers_yaml=controllers_yaml,
        episode_spec=episode_spec,
        simulation_dt_seconds=simulation_dt_seconds,
        controller_spec=controller_spec,
        policy_path=policy_path,
        policy_metadata=dict(policy_runtime.metadata),
        smoothing_config=stiffness_smoothing,
        summary=result,
        normal_forces=normal_forces,
        trace_rows=rows,
        trace_stats=trace_stats,
        runtime_mode="residual_policy_replay",
        full_trace=rows if include_full_trace else None,
    )
    payload["residual_scale"] = float(residual_scale)
    payload["policy_runtime_kind"] = getattr(policy_runtime, "policy_kind", "unknown")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the current 6D paired screening protocol with Sigma7 temporal residual policy metadata support."
    )
    parser.add_argument("--scene", choices=SCENE_ORDER, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--collection-root", type=Path, default=DEFAULT_6D_ROOT)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--episode-spec-id", type=str, default=None)
    parser.add_argument(
        "--episode-specs-source",
        choices=("frozen_paired", "full"),
        default="frozen_paired",
        help="Use frozen paired episode specs when available, or fall back to the full episode spec file.",
    )
    parser.add_argument("--output-root-name", type=str, default=DEFAULT_6D_OUTPUT_ROOT_NAME)
    parser.add_argument("--paired-seed", type=int, default=None)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--stiffness-update-period-steps", type=int, default=None)
    parser.add_argument("--stiffness-update-hz", type=float, default=None)
    parser.add_argument("--stiffness-smoothing-method", choices=("diagonal_ema", "log_spd_ema"), default=None)
    parser.add_argument("--stiffness-smoothing-alpha", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.renderer_mode != "native":
        raise ValueError("Track A paired screening raw export requires --renderer-mode native.")
    if args.episode_spec_id is not None and args.episodes != 1:
        raise ValueError("--episode-spec-id is debug-only and requires --episodes 1.")

    collection_root = args.collection_root.expanduser().resolve()
    scene_root = _resolve_scene_root(collection_root, args.scene)
    episode_specs_path = _resolve_episode_specs(scene_root, prefer_frozen_paired=args.episode_specs_source == "frozen_paired")
    collection_episodes_csv = _resolve_collection_csv(scene_root)
    controllers_yaml = args.controllers_yaml.expanduser().resolve()
    scenarios_yaml = args.scenarios_yaml.expanduser().resolve()
    policy_path = args.policy.expanduser().resolve()
    policy_runtime = _load_sigma7_policy_runtime(policy_path)
    policy_metadata = dict(policy_runtime.metadata)
    policy_metadata_summary = summarize_policy_metadata(policy_metadata)
    if "history_steps" in policy_metadata:
        policy_metadata_summary["history_steps"] = int(policy_metadata["history_steps"])
    policy_metadata_summary["policy_runtime_kind"] = getattr(policy_runtime, "policy_kind", "unknown")

    scenario = get_track_a_scenario(args.scene, scenarios_yaml=scenarios_yaml)
    if scenario.status not in {"completed", "observation_pending", "in_progress", "full_pipeline_running", "calibration_pending"}:
        raise ValueError(f"Track A scenario {scenario.scenario_id!r} is not in an active Track A state.")
    expected_controller_id = scenario.main_controller_id or scenario.observation_controller_id
    if expected_controller_id is None:
        raise ValueError(f"Track A scenario {scenario.scenario_id!r} must define a controller id.")
    reference_controller_id = str(policy_metadata["reference_controller_id"])
    if reference_controller_id != expected_controller_id:
        raise ValueError(
            f"Policy reference_controller_id {reference_controller_id!r} does not match scenario controller id "
            f"{expected_controller_id!r}."
        )
    reference_stiffness_matrix = np.asarray(policy_metadata["reference_stiffness_matrix"], dtype=float)

    episode_specs = load_episode_specs_jsonl(episode_specs_path)
    if not episode_specs:
        raise ValueError(f"No EpisodeSpec entries found in {episode_specs_path}")
    collection_rows_by_episode_id = _collection_rows_by_episode_id(collection_episodes_csv)
    selected_specs = _select_episode_specs(
        episode_specs,
        episodes=1 if args.episode_spec_id is not None else args.episodes,
        start_index=args.start_index,
        episode_spec_id=args.episode_spec_id,
    )
    for spec in selected_specs:
        if int(spec.episode_id) not in collection_rows_by_episode_id:
            raise KeyError(f"Collection CSV did not contain episode_id {spec.episode_id} for EpisodeSpec {spec.episode_spec_id!r}.")

    scene_spec = get_scene_spec(scenario.scene or args.scene)
    validate_canonical_eye_in_hand_camera_config(load_scene_config(scene_spec.config_path))
    rollout_config = RolloutConfig(
        config_path=scene_spec.config_path,
        gain_config_path=DEFAULT_GAIN_CONFIG,
        max_steps=None,
    )
    stiffness_smoothing = _build_stiffness_smoothing_config(args)
    paired_seed = int(args.paired_seed) if args.paired_seed is not None else int(DEFAULT_6D_SEEDS[args.scene])
    run_id = f"{scenario.setting}_paired_raw_{args.episodes}ep_seed{paired_seed}_{policy_path.stem}"
    run_root = scene_root / args.output_root_name / scenario.scenario_id / run_id
    episodes_root = run_root / "episodes"
    if args.dry_run:
        print(f"scene_root={scene_root}")
        print(f"episode_specs={episode_specs_path}")
        print(f"collection_episodes_csv={collection_episodes_csv}")
        print(f"policy={policy_path}")
        print(f"paired_seed={paired_seed}")
        print(f"output_root={run_root}")
        return 0
    run_root.mkdir(parents=True, exist_ok=True)

    episode_manifests: list[Path] = []
    index_rows: list[dict[str, Any]] = []
    thresholds = ForceMetricThresholds()

    for episode_order, spec in enumerate(selected_specs):
        print(
            f"episode {episode_order + 1}/{len(selected_specs)} start "
            f"spec={spec.episode_spec_id} trajectory_family={spec.trajectory_family}",
            flush=True,
        )
        baseline_row = run_track_a_fixed_controller_episode(
            episode_spec=spec,
            controller_profile=reference_controller_id,
            controller_role="baseline_controller",
            gain_config_path=DEFAULT_GAIN_CONFIG,
            config=rollout_config,
            seed=paired_seed,
            position_stiffness_matrix=reference_stiffness_matrix,
            position_stiffness_matrix_source=str(controllers_yaml),
            stiffness_smoothing=stiffness_smoothing,
            include_full_trace=True,
        )
        residual_row = _run_sigma7_residual_episode(
            episode_spec=spec,
            policy_runtime=policy_runtime,
            policy_path=policy_path,
            reference_controller_id=reference_controller_id,
            reference_stiffness_matrix=reference_stiffness_matrix,
            controllers_yaml=controllers_yaml,
            config=rollout_config,
            seed=paired_seed,
            renderer_mode=args.renderer_mode,
            residual_scale=float(args.residual_scale),
            stiffness_smoothing=stiffness_smoothing,
            include_full_trace=True,
        )

        episode_dir = episodes_root / f"{episode_order:06d}_{spec.episode_spec_id}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        baseline_trace_path = episode_dir / "baseline_trace.jsonl"
        residual_trace_path = episode_dir / "residual_trace.jsonl"
        baseline_summary_path = episode_dir / "baseline_summary.json"
        residual_summary_path = episode_dir / "residual_summary.json"
        episode_manifest_path = episode_dir / "episode_manifest.json"

        baseline_trace_rows = _extract_trace_rows(baseline_row)
        residual_trace_rows = _extract_trace_rows(residual_row)
        _write_jsonl(baseline_trace_path, baseline_trace_rows)
        _write_jsonl(residual_trace_path, residual_trace_rows)
        _write_json(baseline_summary_path, {key: value for key, value in baseline_row.items() if key != "full_trace"})
        _write_json(residual_summary_path, {key: value for key, value in residual_row.items() if key != "full_trace"})

        baseline_quick = _episode_quick_summary(
            stage_name="baseline",
            row=baseline_row,
            trace_rows=baseline_trace_rows,
            thresholds=thresholds,
            trace_path=baseline_trace_path,
        )
        residual_quick = _episode_quick_summary(
            stage_name="residual",
            row=residual_row,
            trace_rows=residual_trace_rows,
            thresholds=thresholds,
            trace_path=residual_trace_path,
        )
        episode_manifest = {
            "raw_trace_schema_version": RAW_TRACE_SCHEMA_VERSION,
            "runner_version": TRACK_A_RUNNER_VERSION,
            "scenario_id": scenario.scenario_id,
            "scenario_scene": scenario.scene,
            "scenario_setting": scenario.setting,
            "scenario_profile_name": scenario.profile_name,
            "scenario_contact_profile": scenario.contact_profile,
            "scenario_contact_condition_name": scenario.contact_condition_name,
            "controller_id": reference_controller_id,
            "reference_controller_id": reference_controller_id,
            "policy_path": str(policy_path),
            "policy_runtime_kind": getattr(policy_runtime, "policy_kind", "unknown"),
            "residual_scale": float(args.residual_scale),
            "controllers_yaml": str(controllers_yaml),
            "paired_seed": paired_seed,
            "episode_order": int(episode_order),
            "episode_id": int(spec.episode_id),
            "episode_spec_id": spec.episode_spec_id,
            "trajectory_family": spec.trajectory_family,
            "trajectory_family_id": int(spec.trajectory_family_id),
            "episode_dir": str(episode_dir),
            "files": [
                str(baseline_trace_path),
                str(residual_trace_path),
                str(baseline_summary_path),
                str(residual_summary_path),
            ],
            "baseline": baseline_quick,
            "residual": residual_quick,
            "episode_paths": {
                "baseline_trace": str(baseline_trace_path),
                "residual_trace": str(residual_trace_path),
                "baseline_summary": str(baseline_summary_path),
                "residual_summary": str(residual_summary_path),
            },
        }
        _write_json(episode_manifest_path, episode_manifest)
        episode_manifests.append(episode_manifest_path)

        index_row = {
            "episode_order": int(episode_order),
            "episode_id": int(spec.episode_id),
            "episode_spec_id": spec.episode_spec_id,
            "trajectory_family": spec.trajectory_family,
            "trajectory_family_id": int(spec.trajectory_family_id),
            "scenario_id": scenario.scenario_id,
            "controller_id": reference_controller_id,
            "baseline_seed": paired_seed,
            "residual_seed": paired_seed,
            "residual_scale": float(args.residual_scale),
            "baseline_success": bool(baseline_row["depth_reached"]),
            "residual_success": bool(residual_row["depth_reached"]),
            "baseline_low_force_success": bool(baseline_row["low_force_success"]),
            "residual_low_force_success": bool(residual_row["low_force_success"]),
            "baseline_termination_reason": baseline_row.get("termination_reason"),
            "residual_termination_reason": residual_row.get("termination_reason"),
            "baseline_raw_max_force": baseline_quick["raw_max_force"],
            "residual_raw_max_force": residual_quick["raw_max_force"],
            "baseline_raw_max_force_step": baseline_quick["raw_max_force_step"],
            "residual_raw_max_force_step": residual_quick["raw_max_force_step"],
            "baseline_raw_max_force_contact_state": baseline_quick["raw_max_force_contact_state"],
            "residual_raw_max_force_contact_state": residual_quick["raw_max_force_contact_state"],
            "baseline_trace_path": str(baseline_trace_path),
            "residual_trace_path": str(residual_trace_path),
            "episode_manifest_path": str(episode_manifest_path),
            "episode_dir": str(episode_dir),
            "episode_paths": [str(baseline_trace_path), str(residual_trace_path), str(episode_manifest_path)],
        }
        index_rows.append(index_row)

    _write_csv(
        run_root / "screening_index.csv",
        index_rows,
        fieldnames=[
            "episode_order",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "trajectory_family_id",
            "scenario_id",
            "controller_id",
            "baseline_seed",
            "residual_seed",
            "residual_scale",
            "baseline_success",
            "residual_success",
            "baseline_low_force_success",
            "residual_low_force_success",
            "baseline_termination_reason",
            "residual_termination_reason",
            "baseline_raw_max_force",
            "residual_raw_max_force",
            "baseline_raw_max_force_step",
            "residual_raw_max_force_step",
            "baseline_raw_max_force_contact_state",
            "residual_raw_max_force_contact_state",
            "baseline_trace_path",
            "residual_trace_path",
            "episode_manifest_path",
            "episode_dir",
            "episode_paths",
        ],
    )
    _write_json(run_root / "screening_index.json", {"rows": index_rows})
    _write_json(
        run_root / "run_manifest.json",
        {
            "raw_trace_schema_version": RAW_TRACE_SCHEMA_VERSION,
            "runner_version": TRACK_A_RUNNER_VERSION,
            "scenario_id": scenario.scenario_id,
            "scenario_scene": scenario.scene,
            "scenario_setting": scenario.setting,
            "scenario_profile_name": scenario.profile_name,
            "scenario_contact_profile": scenario.contact_profile,
            "scenario_contact_condition_name": scenario.contact_condition_name,
            "policy_path": str(policy_path),
            "policy_runtime_kind": getattr(policy_runtime, "policy_kind", "unknown"),
            "residual_scale": float(args.residual_scale),
            "policy_metadata_summary": policy_metadata_summary,
            "controllers_yaml": str(controllers_yaml),
            "episode_specs_path": str(episode_specs_path),
            "collection_episodes_csv": str(collection_episodes_csv),
            "paired_seed": paired_seed,
            "episodes_requested": int(args.episodes),
            "episodes_selected": int(len(index_rows)),
            "episode_manifests": [str(path) for path in episode_manifests],
            "output_root": str(run_root),
            "output_files": {
                "index_csv": str(run_root / "screening_index.csv"),
                "index_json": str(run_root / "screening_index.json"),
                "run_manifest": str(run_root / "run_manifest.json"),
            },
        },
    )
    print(f"wrote_run_manifest={run_root / 'run_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
