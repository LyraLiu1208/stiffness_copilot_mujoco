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
    load_track_a_controllers_registry,
)
from stiffness_copilot_mujoco.evaluation.paired_screening_replay import load_collection_episode_rows  # noqa: E402
from stiffness_copilot_mujoco.evaluation.track_a_episode_runner import TRACK_A_RUNNER_VERSION  # noqa: E402
from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    DEFAULT_GAIN_CONFIG,
    RolloutConfig,
    run_fixed_stiffness_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402


FIXED_SMOOTHING_CONFIG = StiffnessCommandSmoothingConfig(
    enabled=True,
    method="diagonal_ema",
    alpha=0.2,
    policy_update_period_steps=6,
    hold_between_updates=True,
)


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


def _select_episode_specs(episode_specs: list[Any], *, episodes: int) -> list[Any]:
    if episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if episodes > len(episode_specs):
        raise ValueError(f"Requested {episodes} episodes, but only {len(episode_specs)} specs are available.")
    return list(episode_specs[:episodes])


def _aggregate_controller_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def _controller_selection_key(summary: dict[str, Any]) -> tuple[float, float, float, str]:
    return (
        -float(summary["success_rate"]),
        float(summary["mean_max_contact_force"]),
        float(summary["max_max_contact_force"]),
        str(summary["controller_id"]),
    )


def _render_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    stage1 = summary["stage1"]
    confirmation = summary["confirmation"]
    confirmation_episodes = int(confirmation.get("num_episodes", confirmation.get("episodes", 0)))
    lines: list[str] = []
    lines.append("# Track A Fixed Controller Sweep")
    lines.append("")
    lines.append("## Configuration")
    lines.append(f"- controllers_yaml: {summary['controllers_yaml']}")
    lines.append(f"- episode_specs_path: {summary['episode_specs_path']}")
    lines.append(f"- collection_episodes_csv: {summary['collection_episodes_csv']}")
    lines.append(f"- episodes_per_controller_stage1: {stage1['episodes']}")
    lines.append(f"- confirmation_episodes: {confirmation_episodes}")
    lines.append(f"- seed_stage1: {summary['seed_stage1']}")
    lines.append(f"- seed_confirmation: {summary['seed_confirmation']}")
    lines.append(f"- smoothing_enabled: {summary['smoothing_enabled']}")
    lines.append(f"- smoothing_method: {summary['smoothing_method']}")
    lines.append(f"- smoothing_alpha: {summary['smoothing_alpha']}")
    lines.append(f"- policy_update_period_steps: {summary['policy_update_period_steps']}")
    lines.append(f"- hold_between_updates: {summary['hold_between_updates']}")
    lines.append("")
    lines.append("## Stage 1 Controller Ranking")
    lines.append("| controller_id | num_episodes | success_count | success_rate | mean_max_contact_force | median_max_contact_force | max_max_contact_force |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in sorted(stage1["controller_metrics"], key=_controller_selection_key):
        lines.append(
            "| {controller_id} | {num_episodes} | {success_count} | {success_rate:.3f} | {mean_max_contact_force:.6f} | {median_max_contact_force:.6f} | {max_max_contact_force:.6f} |".format(
                **item
            )
        )
    lines.append("")
    lines.append("## Confirmation")
    lines.append(f"- recommended_controller_id: {summary['recommended_controller_id']}")
    lines.append(f"- high_success_controller_confirmed: {confirmation['high_success_controller_confirmed']}")
    lines.append(f"- confirmation_success_rate: {confirmation['success_rate']:.3f}")
    lines.append(f"- confirmation_mean_max_contact_force: {confirmation['mean_max_contact_force']:.6f}")
    lines.append(f"- confirmation_median_max_contact_force: {confirmation['median_max_contact_force']:.6f}")
    lines.append(f"- confirmation_max_max_contact_force: {confirmation['max_max_contact_force']:.6f}")
    lines.append("")
    lines.append("## Per-episode")
    lines.append("| stage | controller_id | episode_id | episode_spec_id | trajectory_family | insertion_success | max_contact_force |")
    lines.append("| --- | --- | ---: | --- | --- | --- | ---: |")
    for row in rows:
        lines.append(
            "| {stage} | {controller_id} | {episode_id} | {episode_spec_id} | {trajectory_family} | {insertion_success} | {max_contact_force:.6f} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep Track A fixed controllers for objective-only success.")
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument(
        "--controller-ids",
        nargs="+",
        default=[
            "track_a_c400",
            "track_a_c450",
            "track_a_c500",
            "track_a_c550",
            "track_a_c600",
            "track_a_c650",
            "track_a_c700",
        ],
    )
    parser.add_argument("--episode-specs", type=Path, required=True)
    parser.add_argument("--collection-episodes-csv", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--confirmation-episodes", type=int, default=50)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--seed", type=int, default=9400)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    registry = load_track_a_controllers_registry(args.controllers_yaml)
    missing = [controller_id for controller_id in args.controller_ids if controller_id not in registry]
    if missing:
        raise KeyError(f"Unknown controller ids in sweep: {missing}")

    episode_specs = load_episode_specs_jsonl(args.episode_specs)
    collection_rows_by_episode_id = {int(row["episode_id"]): dict(row) for row in load_collection_episode_rows(args.collection_episodes_csv)}
    selected_specs = _select_episode_specs(episode_specs, episodes=args.episodes)
    for spec in selected_specs:
        if int(spec.episode_id) not in collection_rows_by_episode_id:
            raise KeyError(f"Collection CSV did not contain episode_id {spec.episode_id} for EpisodeSpec {spec.episode_spec_id!r}.")

    scene_spec = get_scene_spec("circle")
    rollout_config = RolloutConfig(config_path=scene_spec.config_path, gain_config_path=DEFAULT_GAIN_CONFIG, max_steps=None)

    all_rows: list[dict[str, Any]] = []
    stage1_controller_metrics: list[dict[str, Any]] = []
    for controller_id in args.controller_ids:
        entry, _, gains = load_track_a_controller_runtime(
            controller_id,
            controllers_yaml=args.controllers_yaml,
            gain_config=DEFAULT_GAIN_CONFIG,
        )
        controller_rows: list[dict[str, Any]] = []
        print(f"controller={controller_id} start stage1", flush=True)
        for episode_order, spec in enumerate(selected_specs):
            summary = run_fixed_stiffness_episode(
                baseline=controller_id,
                seed=args.seed,
                xy_offset=np.zeros(2, dtype=float),
                config=rollout_config,
                episode_id=int(spec.episode_id),
                gains=gains,
                profile=controller_id,
                position_stiffness_matrix=entry.position_stiffness_matrix,
                stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
                perturbation=None,
                episode_spec=spec,
            )
            row = {
                "stage": "stage1",
                "controller_id": controller_id,
                "episode_id": int(spec.episode_id),
                "episode_spec_id": spec.episode_spec_id,
                "trajectory_family": spec.trajectory_family,
                "insertion_success": bool(summary.depth_reached),
                "max_contact_force": float(summary.max_normal_force),
            }
            controller_rows.append(row)
            all_rows.append(row)
        controller_summary = _aggregate_controller_rows(controller_rows)
        controller_summary["controller_id"] = controller_id
        controller_summary["position_stiffness_matrix"] = entry.position_stiffness_matrix.tolist()
        controller_summary["description"] = entry.description
        controller_summary["intended_role"] = entry.intended_role
        stage1_controller_metrics.append(controller_summary)
        print(
            f"controller={controller_id} stage1 success_rate={controller_summary['success_rate']:.3f} "
            f"mean_force={controller_summary['mean_max_contact_force']:.6f}",
            flush=True,
        )

    recommended_stage1 = sorted(stage1_controller_metrics, key=_controller_selection_key)[0]
    recommended_controller_id = str(recommended_stage1["controller_id"])
    confirmation_entry, _, confirmation_gains = load_track_a_controller_runtime(
        recommended_controller_id,
        controllers_yaml=args.controllers_yaml,
        gain_config=DEFAULT_GAIN_CONFIG,
    )
    confirmation_specs = _select_episode_specs(episode_specs, episodes=args.confirmation_episodes)
    confirmation_rows: list[dict[str, Any]] = []
    print(f"controller={recommended_controller_id} start confirmation", flush=True)
    for spec in confirmation_specs:
        summary = run_fixed_stiffness_episode(
            baseline=recommended_controller_id,
            seed=args.seed + 1,
            xy_offset=np.zeros(2, dtype=float),
            config=rollout_config,
            episode_id=int(spec.episode_id),
            gains=confirmation_gains,
            profile=recommended_controller_id,
            position_stiffness_matrix=confirmation_entry.position_stiffness_matrix,
            stiffness_smoothing=FIXED_SMOOTHING_CONFIG,
            perturbation=None,
            episode_spec=spec,
        )
        row = {
            "stage": "confirmation",
            "controller_id": recommended_controller_id,
            "episode_id": int(spec.episode_id),
            "episode_spec_id": spec.episode_spec_id,
            "trajectory_family": spec.trajectory_family,
            "insertion_success": bool(summary.depth_reached),
            "max_contact_force": float(summary.max_normal_force),
        }
        confirmation_rows.append(row)
        all_rows.append(row)
    confirmation_summary = _aggregate_controller_rows(confirmation_rows)
    confirmation_summary["controller_id"] = recommended_controller_id
    confirmation_summary["position_stiffness_matrix"] = confirmation_entry.position_stiffness_matrix.tolist()
    confirmation_summary["high_success_controller_confirmed"] = bool(confirmation_summary["success_rate"] >= 0.95)
    if not confirmation_summary["high_success_controller_confirmed"]:
        confirmation_summary["note"] = "No controller met the high-success baseline requirement yet."

    summary_payload: dict[str, Any] = {
        "registry_version": "track_a_controller_registry_v1",
        "controllers_yaml": str(args.controllers_yaml),
        "episode_specs_path": str(args.episode_specs),
        "collection_episodes_csv": str(args.collection_episodes_csv),
        "seed_stage1": int(args.seed),
        "seed_confirmation": int(args.seed + 1),
        "smoothing_enabled": True,
        "smoothing_method": FIXED_SMOOTHING_CONFIG.method,
        "smoothing_alpha": float(FIXED_SMOOTHING_CONFIG.alpha),
        "policy_update_period_steps": int(FIXED_SMOOTHING_CONFIG.policy_update_period_steps),
        "hold_between_updates": bool(FIXED_SMOOTHING_CONFIG.hold_between_updates),
        "stage1": {
            "episodes": int(args.episodes),
            "controller_metrics": stage1_controller_metrics,
        },
        "recommended_controller_id": recommended_controller_id,
        "confirmation": confirmation_summary,
        "high_success_controller_confirmed": bool(confirmation_summary["high_success_controller_confirmed"]),
    }
    recommended_payload = {
        "recommended_controller_id": recommended_controller_id,
        "stage1_recommended": recommended_stage1,
        "confirmation": confirmation_summary,
        "high_success_controller_confirmed": bool(confirmation_summary["high_success_controller_confirmed"]),
        "controllers_yaml": str(args.controllers_yaml),
    }

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "controller_sweep_summary.json", summary_payload)
    _write_json(output_root / "recommended_controller.json", recommended_payload)
    _write_csv(
        output_root / "controller_sweep_episodes.csv",
        all_rows,
        fieldnames=[
            "stage",
            "controller_id",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "insertion_success",
            "max_contact_force",
        ],
    )
    _write_json(output_root / "controller_sweep_summary_stage1.json", {"controller_metrics": stage1_controller_metrics})
    _write_json(output_root / "controller_sweep_summary_confirmation.json", confirmation_summary)
    (output_root / "controller_sweep_report.md").write_text(_render_report(summary_payload, all_rows), encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
