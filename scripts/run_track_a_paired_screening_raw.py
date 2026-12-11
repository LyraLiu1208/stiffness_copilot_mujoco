from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.stiffness_command_smoothing import StiffnessCommandSmoothingConfig  # noqa: E402
from stiffness_copilot_mujoco.controllers.track_a_controllers import DEFAULT_TRACK_A_CONTROLLERS_YAML, load_track_a_controller_runtime  # noqa: E402
from stiffness_copilot_mujoco.controllers.track_a_scenarios import DEFAULT_TRACK_A_SCENARIOS_YAML, get_track_a_scenario  # noqa: E402
from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds, compute_force_metrics  # noqa: E402
from stiffness_copilot_mujoco.evaluation.paired_screening_replay import load_collection_episode_rows  # noqa: E402
from stiffness_copilot_mujoco.evaluation.track_a_episode_runner import (  # noqa: E402
    TRACK_A_RUNNER_VERSION,
    run_track_a_fixed_controller_episode,
    run_track_a_residual_episode,
    summarize_policy_metadata,
    validate_track_a_v2_policy_metadata,
)
from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.learning.vision_residual_stiffness import load_image_only_residual_bc_policy  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import DEFAULT_GAIN_CONFIG, RolloutConfig  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import validate_canonical_eye_in_hand_camera_config  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "track_a_paired_screening_raw"
RAW_TRACE_SCHEMA_VERSION = "track_a_paired_screening_raw_v1"
DEFAULT_STIFFNESS_UPDATE_PERIOD_STEPS = 6
DEFAULT_STIFFNESS_UPDATE_HZ = 90.0
DEFAULT_STIFFNESS_SMOOTHING_METHOD = "log_spd_ema"
DEFAULT_STIFFNESS_SMOOTHING_ALPHA = 0.2


def _build_stiffness_smoothing_config(args: argparse.Namespace) -> StiffnessCommandSmoothingConfig:
    method = args.stiffness_smoothing_method or DEFAULT_STIFFNESS_SMOOTHING_METHOD
    alpha = DEFAULT_STIFFNESS_SMOOTHING_ALPHA if args.stiffness_smoothing_alpha is None else float(args.stiffness_smoothing_alpha)
    if args.stiffness_update_hz is not None and args.stiffness_update_period_steps is not None:
        print(
            "[warn] --stiffness-update-hz overrides --stiffness-update-period-steps for deployment scheduling.",
            file=sys.stderr,
            flush=True,
        )
    if (
        args.stiffness_update_hz is None
        and args.stiffness_update_period_steps is None
        and args.stiffness_smoothing_method is None
        and args.stiffness_smoothing_alpha is None
    ):
        effective_period_steps = DEFAULT_STIFFNESS_UPDATE_PERIOD_STEPS
        effective_update_hz = DEFAULT_STIFFNESS_UPDATE_HZ
        method = DEFAULT_STIFFNESS_SMOOTHING_METHOD
        alpha = DEFAULT_STIFFNESS_SMOOTHING_ALPHA
    else:
        effective_period_steps = (
            DEFAULT_STIFFNESS_UPDATE_PERIOD_STEPS if args.stiffness_update_period_steps is None else int(args.stiffness_update_period_steps)
        )
        effective_update_hz = None if args.stiffness_update_hz is None else float(args.stiffness_update_hz)
    return StiffnessCommandSmoothingConfig(
        enabled=True,
        method=str(method),
        alpha=float(alpha),
        policy_update_period_steps=int(effective_period_steps),
        update_rate_hz=effective_update_hz,
        hold_between_updates=True,
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_ready(row), sort_keys=True))
            handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_ready(value) for key, value in row.items()})


def _collection_rows_by_episode_id(path: Path) -> dict[int, dict[str, Any]]:
    rows = load_collection_episode_rows(path)
    return {int(row["episode_id"]): dict(row) for row in rows}


def _select_episode_specs(
    episode_specs: list[Any],
    *,
    episodes: int,
    start_index: int,
    episode_spec_id: str | None,
) -> list[Any]:
    if episode_spec_id is not None:
        selected = [spec for spec in episode_specs if spec.episode_spec_id == episode_spec_id]
        if not selected:
            raise KeyError(f"EpisodeSpec id {episode_spec_id!r} was not found.")
        if episodes != 1:
            raise ValueError("--episode-spec-id is debug-only and requires --episodes 1.")
        return selected
    if start_index < 0:
        raise ValueError("--start-index must be non-negative.")
    if episodes <= 0:
        raise ValueError("--episodes must be positive.")
    end_index = start_index + episodes
    if end_index > len(episode_specs):
        raise ValueError(
            f"Requested slice [{start_index}, {end_index}) exceeds available EpisodeSpec entries ({len(episode_specs)})."
        )
    return list(episode_specs[start_index:end_index])


def _trace_force_mask(rows: list[dict[str, Any]]) -> tuple[list[float], list[bool]]:
    forces = [float(row.get("normal_force", 0.0)) for row in rows]
    contact_mask = [bool(row.get("contact_state", row.get("in_contact", False))) for row in rows]
    return forces, contact_mask


def _episode_quick_summary(
    *,
    stage_name: str,
    row: dict[str, Any],
    trace_rows: list[dict[str, Any]],
    thresholds: ForceMetricThresholds,
    trace_path: Path,
) -> dict[str, Any]:
    forces, contact_mask = _trace_force_mask(trace_rows)
    force_metrics = compute_force_metrics(forces, contact_mask=contact_mask, thresholds=thresholds)
    raw_max_force = force_metrics["raw_max_force"]
    return {
        "stage": stage_name,
        "controller_id": row.get("controller_id"),
        "seed": row.get("seed"),
        "success": bool(row.get("depth_reached", False)),
        "low_force_success": bool(row.get("low_force_success", False)),
        "catastrophic": bool(raw_max_force is not None and float(raw_max_force) >= thresholds.catastrophic_force_threshold),
        "raw_max_force": None if raw_max_force is None else float(raw_max_force),
        "raw_max_force_step": force_metrics["raw_max_force_step"],
        "raw_max_force_contact_state": force_metrics["raw_max_force_contact_state"],
        "depth_reached": bool(row.get("depth_reached", False)),
        "final_depth": float(row.get("final_depth", 0.0)),
        "final_lateral_error": float(row.get("final_lateral_error", 0.0)),
        "termination_reason": row.get("termination_reason"),
        "trace_path": str(trace_path),
        "trace_row_count": int(len(trace_rows)),
    }


def _extract_trace_rows(episode_row: dict[str, Any]) -> list[dict[str, Any]]:
    trace = episode_row.get("full_trace")
    if not isinstance(trace, list):
        raise ValueError("paired raw export requires full_trace in the episode row.")
    return [dict(row) for row in trace]


def _resolved_path(path: Path | str | None) -> Path | None:
    if path is None:
        return None
    return Path(path).expanduser().resolve(strict=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A paired screening and export raw traces only.")
    parser.add_argument("--episode-specs", type=Path, required=True)
    parser.add_argument("--collection-episodes-csv", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--scenario", type=str, default="circle")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--episode-spec-id",
        type=str,
        default=None,
        help="Debug-only exact EpisodeSpec id override. Use only for one-spec inspection.",
    )
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to the residual policy output before bounds.",
    )
    parser.add_argument(
        "--stiffness-update-period-steps",
        type=int,
        default=None,
        help="Fixed stiffness refresh period in control steps. Use only for explicit debug / legacy fixed-period runs; the default deployment path is 90 Hz time-accumulator scheduling.",
    )
    parser.add_argument(
        "--stiffness-update-hz",
        type=float,
        default=None,
        help="Target stiffness refresh frequency in Hz. When set, the smoother uses a time-accumulator scheduler.",
    )
    parser.add_argument(
        "--stiffness-smoothing-method",
        choices=("diagonal_ema", "log_spd_ema"),
        default=None,
        help="Stiffness smoothing method used during deployment.",
    )
    parser.add_argument(
        "--stiffness-smoothing-alpha",
        type=float,
        default=None,
        help="Smoothing coefficient used by the deployment smoother.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Legacy alias for --paired-seed.")
    parser.add_argument("--paired-seed", type=int, default=None)
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.renderer_mode != "native":
        raise ValueError("Track A paired screening raw export requires --renderer-mode native.")
    if not np.isfinite(args.residual_scale) or args.residual_scale < 0.0:
        raise ValueError("--residual-scale must be a finite, non-negative scalar.")
    if args.episode_spec_id is not None and args.episodes != 1:
        raise ValueError("--episode-spec-id is debug-only and requires --episodes 1.")
    paired_seed = args.paired_seed if args.paired_seed is not None else (args.seed if args.seed is not None else 9400)
    stiffness_smoothing = _build_stiffness_smoothing_config(args)

    scenario = get_track_a_scenario(args.scenario, scenarios_yaml=args.scenarios_yaml)
    if scenario.status not in {"completed", "observation_pending", "in_progress", "full_pipeline_running", "calibration_pending"}:
        raise ValueError(f"Track A scenario {scenario.scenario_id!r} is not in an active Track A state.")
    if scenario.scene is None:
        raise ValueError(f"Track A scenario {scenario.scenario_id!r} is missing required scene metadata.")

    policy = load_image_only_residual_bc_policy(args.policy)
    policy_metadata = dict(policy.metadata)
    policy_hard_failures = validate_track_a_v2_policy_metadata(policy_metadata)
    if policy_hard_failures:
        raise ValueError("Policy metadata guard failed: " + "; ".join(policy_hard_failures))
    policy_metadata_summary = summarize_policy_metadata(policy_metadata)
    reference_controller_id = str(policy_metadata["reference_controller_id"])
    reference_stiffness_matrix = np.asarray(policy_metadata["reference_stiffness_matrix"], dtype=float)
    controllers_yaml = Path(args.controllers_yaml or policy_metadata["controllers_yaml"])
    policy_controllers_yaml = _resolved_path(policy_metadata.get("controllers_yaml"))
    selected_controllers_yaml = _resolved_path(controllers_yaml)
    expected_controller_id = scenario.main_controller_id or scenario.observation_controller_id
    if expected_controller_id is None:
        raise ValueError(
            f"Track A scenario {scenario.scenario_id!r} must define main_controller_id or observation_controller_id."
        )
    registry_entry, _, _ = load_track_a_controller_runtime(
        reference_controller_id,
        controllers_yaml=controllers_yaml,
        gain_config=DEFAULT_GAIN_CONFIG,
    )
    if not np.allclose(reference_stiffness_matrix, registry_entry.position_stiffness_matrix, atol=1e-9, rtol=0.0):
        raise ValueError(
            "Policy reference_stiffness_matrix does not match the controller registry entry "
            f"for {reference_controller_id!r}."
        )
    if policy_controllers_yaml is not None and selected_controllers_yaml is not None and policy_controllers_yaml != selected_controllers_yaml:
        raise ValueError(
            f"Policy controllers_yaml {policy_metadata['controllers_yaml']!r} does not match selected registry path {controllers_yaml!s}."
        )
    if reference_controller_id != expected_controller_id:
        raise ValueError(
            f"Policy reference_controller_id {reference_controller_id!r} does not match scenario controller id {expected_controller_id!r}."
        )

    episode_specs = load_episode_specs_jsonl(args.episode_specs)
    if not episode_specs:
        raise ValueError(f"No EpisodeSpec entries found in {args.episode_specs}")
    collection_rows_by_episode_id = _collection_rows_by_episode_id(args.collection_episodes_csv)
    if args.episode_spec_id is not None:
        selected_specs = _select_episode_specs(
            episode_specs,
            episodes=1,
            start_index=args.start_index,
            episode_spec_id=args.episode_spec_id,
        )
    else:
        selected_specs = _select_episode_specs(
            episode_specs,
            episodes=args.episodes,
            start_index=args.start_index,
            episode_spec_id=None,
        )
    for spec in selected_specs:
        if int(spec.episode_id) not in collection_rows_by_episode_id:
            raise KeyError(f"Collection CSV did not contain episode_id {spec.episode_id} for EpisodeSpec {spec.episode_spec_id!r}.")

    scene_spec = get_scene_spec(scenario.scene)
    if scene_spec.config_path is None:
        raise ValueError(f"Scene spec for {scenario.scene!r} does not provide a config_path.")
    validate_canonical_eye_in_hand_camera_config(load_scene_config(scene_spec.config_path))
    rollout_config = RolloutConfig(
        config_path=scene_spec.config_path,
        gain_config_path=DEFAULT_GAIN_CONFIG,
        max_steps=None,
    )

    run_id = f"{scenario.setting}_paired_raw_{args.episodes}ep_seed{paired_seed}_{args.policy.stem}"
    run_root = args.output_root / scenario.scenario_id / run_id
    episodes_root = run_root / "episodes"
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
        residual_row = run_track_a_residual_episode(
            episode_spec=spec,
            policy_path=args.policy,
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
            "policy_path": str(args.policy),
            "residual_scale": float(args.residual_scale),
            "controllers_yaml": str(controllers_yaml),
            "paired_seed": int(paired_seed),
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
            "baseline_seed": int(paired_seed),
            "residual_seed": int(paired_seed),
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
        print(
            f"episode {episode_order + 1}/{len(selected_specs)} done "
            f"baseline_success={index_row['baseline_success']} residual_success={index_row['residual_success']} "
            f"baseline_raw_max_force={index_row['baseline_raw_max_force']} residual_raw_max_force={index_row['residual_raw_max_force']}",
            flush=True,
        )

    run_summary = {
        "raw_trace_schema_version": RAW_TRACE_SCHEMA_VERSION,
        "runner_version": TRACK_A_RUNNER_VERSION,
        "scenario_id": scenario.scenario_id,
        "scenario_scene": scenario.scene,
        "scenario_setting": scenario.setting,
        "scenario_profile_name": scenario.profile_name,
        "scenario_contact_profile": scenario.contact_profile,
        "scenario_contact_condition_name": scenario.contact_condition_name,
        "policy_path": str(args.policy),
        "residual_scale": float(args.residual_scale),
        "policy_metadata_summary": policy_metadata_summary,
        "controllers_yaml": str(controllers_yaml),
        "episode_specs_path": str(args.episode_specs),
        "collection_episodes_csv": str(args.collection_episodes_csv),
        "paired_seed": int(paired_seed),
        "episodes_requested": int(args.episodes),
        "episodes_selected": int(len(index_rows)),
        "episode_manifests": [str(path) for path in episode_manifests],
        "output_root": str(run_root),
        "output_files": {
            "index_csv": str(run_root / "screening_index.csv"),
            "index_json": str(run_root / "screening_index.json"),
            "run_manifest": str(run_root / "run_manifest.json"),
        },
    }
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
    _write_json(run_root / "screening_index.json", {"rows": index_rows, "summary": run_summary})
    _write_json(run_root / "run_manifest.json", run_summary)
    print(json.dumps(run_summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
