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
from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    load_track_a_controller_runtime,
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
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
from stiffness_copilot_mujoco.rollouts.fixed_impedance import DEFAULT_GAIN_CONFIG, RolloutConfig  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import validate_canonical_eye_in_hand_camera_config  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_paired_screening_v2"
FIXED_SMOOTHING_CONFIG = StiffnessCommandSmoothingConfig(
    enabled=True,
    method="diagonal_ema",
    alpha=0.2,
    policy_update_period_steps=6,
    hold_between_updates=True,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_ready(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_ready(value) for key, value in row.items()})


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _collection_rows_by_episode_id(path: Path) -> dict[int, dict[str, Any]]:
    rows = load_collection_episode_rows(path)
    return {int(row["episode_id"]): dict(row) for row in rows}


def _select_episode_specs(episode_specs: list[Any], *, episodes: int, start_index: int, episode_spec_id: str | None) -> list[Any]:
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


def _objective_summary(
    rows: list[dict[str, Any]],
    *,
    success_only: bool = False,
    scanned_episode_count: int | None = None,
) -> dict[str, Any]:
    baseline_success = np.asarray([bool(row["baseline_insertion_success"]) for row in rows], dtype=bool)
    residual_success = np.asarray([bool(row["residual_insertion_success"]) for row in rows], dtype=bool)
    baseline_force = np.asarray([float(row["baseline_max_contact_force"]) for row in rows], dtype=float)
    residual_force = np.asarray([float(row["residual_max_contact_force"]) for row in rows], dtype=float)
    force_delta = residual_force - baseline_force
    summary = {
        "baseline_success_count": int(baseline_success.sum()),
        "residual_success_count": int(residual_success.sum()),
        "baseline_mean_max_contact_force": float(baseline_force.mean()) if baseline_force.size else 0.0,
        "residual_mean_max_contact_force": float(residual_force.mean()) if residual_force.size else 0.0,
        "baseline_median_max_contact_force": float(np.median(baseline_force)) if baseline_force.size else 0.0,
        "residual_median_max_contact_force": float(np.median(residual_force)) if residual_force.size else 0.0,
        "mean_force_delta_residual_minus_baseline": float(force_delta.mean()) if force_delta.size else 0.0,
        "median_force_delta_residual_minus_baseline": float(np.median(force_delta)) if force_delta.size else 0.0,
    }
    if success_only:
        summary["success_only_mode"] = True
        summary["records_kept"] = int(len(rows))
        summary["records_scanned"] = int(scanned_episode_count or 0)
        summary["records_skipped"] = int(max(int(scanned_episode_count or 0) - len(rows), 0))
    else:
        summary["num_episodes"] = int(len(rows))
        summary["baseline_success_rate"] = float(baseline_success.mean()) if baseline_success.size else 0.0
        summary["residual_success_rate"] = float(residual_success.mean()) if residual_success.size else 0.0
    return summary


def _render_report(
    metadata: dict[str, Any],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    success_only: bool = False,
) -> str:
    matrix = metadata["stiffness_matrix_baseline"]
    lines: list[str] = []
    lines.append("# Track A Paired Screening v2")
    lines.append("")
    lines.append("## Configuration")
    lines.append(f"- runner_version: {metadata['runner_version']}")
    lines.append(f"- replay_order: {metadata['replay_order']}")
    lines.append(f"- start_index: {metadata['start_index']}")
    lines.append(f"- episodes: {metadata['episodes']}")
    lines.append(f"- episode_specs_path: {metadata['episode_specs_path']}")
    lines.append(f"- collection_episodes_csv: {metadata['collection_episodes_csv']}")
    lines.append(f"- policy_path: {metadata['policy_path']}")
    lines.append(f"- reference_controller_id: {metadata['reference_controller_id']}")
    lines.append(f"- baseline_controller_id: {metadata['baseline_controller_id']}")
    lines.append(f"- residual_reference_controller_id: {metadata['residual_reference_controller_id']}")
    lines.append(f"- scenario_id: {metadata['scenario_id']}")
    lines.append(f"- scenario_status: {metadata['scenario_status']}")
    lines.append(f"- scenario_scene: {metadata['scenario_scene']}")
    lines.append(f"- scenario_setting: {metadata['scenario_setting']}")
    lines.append(f"- scenario_main_controller_id: {metadata['scenario_main_controller_id']}")
    lines.append(f"- scenario_observation_controller_id: {metadata['scenario_observation_controller_id']}")
    lines.append(f"- scenario_profile_name: {metadata['scenario_profile_name']}")
    lines.append(f"- scenario_contact_profile: {metadata['scenario_contact_profile']}")
    lines.append(f"- scenario_contact_condition_name: {metadata['scenario_contact_condition_name']}")
    lines.append(f"- controllers_yaml: {metadata['controllers_yaml']}")
    lines.append(f"- renderer_mode: {metadata['renderer_mode']}")
    lines.append(f"- seed: {metadata['seed']}")
    lines.append(f"- smoothing_enabled: {metadata['smoothing_enabled']}")
    lines.append(f"- smoothing_method: {metadata['smoothing_method']}")
    lines.append(f"- smoothing_alpha: {metadata['smoothing_alpha']}")
    lines.append(f"- policy_update_period_steps: {metadata['policy_update_period_steps']}")
    lines.append(f"- hold_between_updates: {metadata['hold_between_updates']}")
    lines.append(f"- stiffness_representation: {metadata['stiffness_representation']}")
    lines.append(f"- residual_parameterization: {metadata['residual_parameterization']}")
    lines.append(f"- residual_affects: {metadata['residual_affects']}")
    lines.append(f"- residual_unaffected: {metadata['residual_unaffected']}")
    lines.append(f"- smoothing_required: {metadata['smoothing_required']}")
    lines.append(f"- stiffness_matrix_baseline: {matrix}")
    if success_only:
        lines.append(f"- success_only_mode: {metadata['success_only_mode']}")
        lines.append(f"- success_only_target_records: {metadata['success_only_target_records']}")
        lines.append(f"- records_scanned: {metadata['records_scanned']}")
    lines.append("")
    lines.append("## Summary")
    for key, value in summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Per-episode")
    if success_only:
        lines.append("| order | episode_id | episode_spec_id | trajectory_family | baseline_max_contact_force | residual_max_contact_force | force_delta |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                "| {episode_order} | {episode_id} | {episode_spec_id} | {trajectory_family} | {baseline_max_contact_force:.6f} | {residual_max_contact_force:.6f} | {force_delta:.6f} |".format(
                    force_delta=float(row["residual_max_contact_force"]) - float(row["baseline_max_contact_force"]),
                    **row,
                )
            )
    else:
        lines.append("| order | episode_id | episode_spec_id | trajectory_family | baseline_insertion_success | residual_insertion_success | baseline_max_contact_force | residual_max_contact_force |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                "| {episode_order} | {episode_id} | {episode_spec_id} | {trajectory_family} | {baseline_insertion_success} | {residual_insertion_success} | {baseline_max_contact_force:.6f} | {residual_max_contact_force:.6f} |".format(
                    **row
                )
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A paired screening v2 using sequential EpisodeSpec replay.")
    parser.add_argument("--episode-specs", type=Path, required=True)
    parser.add_argument("--collection-episodes-csv", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--scenario", type=str, default="circle")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--episode-spec-id",
        type=str,
        default=None,
        help="Debug-only exact EpisodeSpec id override. Use only for one-spec inspection.",
    )
    parser.add_argument(
        "--success-only",
        action="store_true",
        help="Keep only episodes where both baseline and residual succeed; report force metrics only.",
    )
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--seed", type=int, default=None, help="Legacy alias for --paired-seed.")
    parser.add_argument("--paired-seed", type=int, default=None)
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.renderer_mode != "native":
        raise ValueError("Track A paired screening v2 requires --renderer-mode native.")
    if args.episode_spec_id is not None and args.episodes != 1:
        raise ValueError("--episode-spec-id is debug-only and requires --episodes 1.")
    paired_seed = args.paired_seed if args.paired_seed is not None else (args.seed if args.seed is not None else 9400)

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
    if str(policy_metadata["controllers_yaml"]) != str(controllers_yaml):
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
    if args.success_only:
        if args.episode_spec_id is not None:
            selected_specs = _select_episode_specs(
                episode_specs,
                episodes=1,
                start_index=args.start_index,
                episode_spec_id=args.episode_spec_id,
            )
        else:
            if args.start_index < 0:
                raise ValueError("--start-index must be non-negative.")
            selected_specs = list(episode_specs[args.start_index :])
    else:
        selected_specs = _select_episode_specs(
            episode_specs,
            episodes=args.episodes,
            start_index=args.start_index,
            episode_spec_id=args.episode_spec_id,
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

    rows: list[dict[str, Any]] = []
    scanned_episode_count = 0
    skipped_episode_count = 0
    for episode_order, spec in enumerate(selected_specs):
        scanned_episode_count += 1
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
            stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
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
            stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
        )
        row = {
            "episode_order": int(episode_order),
            "episode_id": int(spec.episode_id),
            "episode_spec_id": spec.episode_spec_id,
            "trajectory_family": spec.trajectory_family,
            "baseline_insertion_success": bool(baseline_row["depth_reached"]),
            "residual_insertion_success": bool(residual_row["depth_reached"]),
            "baseline_max_contact_force": float(baseline_row["max_normal_force"]),
            "residual_max_contact_force": float(residual_row["max_normal_force"]),
            "policy_path": str(args.policy),
            "reference_controller_id": reference_controller_id,
            "baseline_controller_id": reference_controller_id,
            "residual_reference_controller_id": reference_controller_id,
            "controllers_yaml": str(controllers_yaml),
            "controller_policy_consistency_passed": True,
            "smoothing_enabled": True,
            "smoothing_method": FIXED_SMOOTHING_CONFIG.method,
            "smoothing_alpha": float(FIXED_SMOOTHING_CONFIG.alpha),
            "policy_update_period_steps": int(FIXED_SMOOTHING_CONFIG.policy_update_period_steps),
            "hold_between_updates": bool(FIXED_SMOOTHING_CONFIG.hold_between_updates),
            "stiffness_matrix_baseline": reference_stiffness_matrix.tolist(),
            "stiffness_matrix_residual_base": reference_stiffness_matrix.tolist(),
            "runner_version": TRACK_A_RUNNER_VERSION,
            "policy_reference_controller_id": str(policy_metadata["reference_controller_id"]),
            "policy_reference_stiffness_matrix": policy_metadata["reference_stiffness_matrix"],
        }
        if args.success_only and not (row["baseline_insertion_success"] and row["residual_insertion_success"]):
            skipped_episode_count += 1
            print(
                f"episode {episode_order + 1}/{len(selected_specs)} skipped "
                f"baseline_insertion_success={row['baseline_insertion_success']} "
                f"residual_insertion_success={row['residual_insertion_success']}",
                flush=True,
            )
            continue
        row["episode_order"] = int(len(rows))
        rows.append(row)
        print(
            f"episode {episode_order + 1}/{len(selected_specs)} done "
            f"baseline_insertion_success={row['baseline_insertion_success']} "
            f"residual_insertion_success={row['residual_insertion_success']} "
            f"baseline_max_contact_force={row['baseline_max_contact_force']:.6f} "
            f"residual_max_contact_force={row['residual_max_contact_force']:.6f}",
            flush=True,
        )
        if args.success_only and len(rows) >= args.episodes:
            break

    if args.success_only and len(rows) < args.episodes:
        raise ValueError(
            f"success-only mode requested {args.episodes} successful records but only {len(rows)} were found "
            f"after scanning {scanned_episode_count} episodes."
        )

    summary_payload = _objective_summary(
        rows,
        success_only=args.success_only,
        scanned_episode_count=scanned_episode_count,
    )
    metadata_payload: dict[str, Any] = {
        "runner_version": TRACK_A_RUNNER_VERSION,
        "scenario_id": scenario.scenario_id,
        "scenario_status": scenario.status,
        "scenario_main_controller_id": scenario.main_controller_id,
        "scenario_observation_controller_id": scenario.observation_controller_id,
        "scenario_scene": scenario.scene,
        "scenario_setting": scenario.setting,
        "scenario_profile_name": scenario.profile_name,
        "scenario_contact_profile": scenario.contact_profile,
        "scenario_contact_condition_name": scenario.contact_condition_name,
        "replay_order": "collection_jsonl_order",
        "episode_specs_path": str(args.episode_specs),
        "collection_episodes_csv": str(args.collection_episodes_csv),
        "policy_path": str(args.policy),
        "reference_controller_id": reference_controller_id,
        "baseline_controller_id": reference_controller_id,
        "residual_reference_controller_id": reference_controller_id,
        "controllers_yaml": str(controllers_yaml),
        "renderer_mode": args.renderer_mode,
        "seed": int(paired_seed),
        "paired_seed": int(paired_seed),
        "episodes": int(args.episodes),
        "start_index": int(args.start_index),
        "success_only_mode": bool(args.success_only),
        "success_only_target_records": int(args.episodes) if args.success_only else None,
        "records_scanned": int(scanned_episode_count),
        "records_kept": int(len(rows)),
        "records_skipped": int(skipped_episode_count),
        "episode_order": [int(row["episode_order"]) for row in rows],
        "selected_episode_ids": [int(row["episode_id"]) for row in rows],
        "selected_episode_spec_ids": [str(row["episode_spec_id"]) for row in rows],
        "selected_trajectory_families": sorted({str(row["trajectory_family"]) for row in rows}),
        "policy_metadata_summary": policy_metadata_summary,
        "policy_guard_hard_failures": policy_hard_failures,
        "policy_guard_warnings": [],
        "stiffness_representation": policy_metadata["stiffness_representation"],
        "residual_parameterization": policy_metadata["residual_parameterization"],
        "residual_affects": list(policy_metadata["residual_affects"]),
        "residual_unaffected": list(policy_metadata["residual_unaffected"]),
        "smoothing_required": bool(policy_metadata["smoothing_required"]),
        "smoothing_enabled": True,
        "smoothing_method": FIXED_SMOOTHING_CONFIG.method,
        "smoothing_alpha": float(FIXED_SMOOTHING_CONFIG.alpha),
        "policy_update_period_steps": int(FIXED_SMOOTHING_CONFIG.policy_update_period_steps),
        "hold_between_updates": bool(FIXED_SMOOTHING_CONFIG.hold_between_updates),
        "stiffness_matrix_baseline": reference_stiffness_matrix.tolist(),
        "stiffness_matrix_residual_base": reference_stiffness_matrix.tolist(),
        "controller_policy_consistency_passed": True,
        "policy_reference_controller_id": str(policy_metadata["reference_controller_id"]),
        "policy_reference_stiffness_matrix": policy_metadata["reference_stiffness_matrix"],
        "scenario": scenario.to_metadata(),
    }
    report_text = _render_report(metadata_payload, summary_payload, rows, success_only=args.success_only)

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "paired_v2_summary.json", summary_payload)
    _write_json(output_root / "paired_v2_metadata.json", metadata_payload)
    fieldnames = [
        "episode_order",
        "episode_id",
        "episode_spec_id",
        "trajectory_family",
        "baseline_insertion_success",
        "residual_insertion_success",
        "baseline_max_contact_force",
        "residual_max_contact_force",
        "policy_path",
        "reference_controller_id",
        "baseline_controller_id",
        "residual_reference_controller_id",
        "controllers_yaml",
        "controller_policy_consistency_passed",
        "smoothing_enabled",
        "smoothing_method",
        "smoothing_alpha",
        "policy_update_period_steps",
        "hold_between_updates",
        "stiffness_matrix_baseline",
        "stiffness_matrix_residual_base",
        "runner_version",
        "policy_reference_controller_id",
        "policy_reference_stiffness_matrix",
    ]
    _write_csv(output_root / "paired_v2_episodes.csv", rows, fieldnames=fieldnames)
    _write_text(output_root / "paired_v2_report.md", report_text)

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
