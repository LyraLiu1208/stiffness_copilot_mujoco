from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import DEFAULT_GAIN_CONFIG  # noqa: E402


DEFAULT_WORKING_CONFIG = ROOT / "configs" / "track_a_working_config.json"
DEFAULT_CALIBRATION_SUMMARY = (
    ROOT
    / "artifacts"
    / "evaluations"
    / "track_a_controller_condition_calibration"
    / "condition_sweep_20ep"
    / "circle_circle_calibrated_v1_full_9300_20ep"
    / "controller_condition_calibration_summary.json"
)
DEFAULT_CALIBRATION_REPORT = DEFAULT_CALIBRATION_SUMMARY.with_name("controller_condition_calibration_report.md")
DEFAULT_COLLECTION_ROOT = (
    ROOT
    / "artifacts"
    / "datasets"
    / "track_a_depth_semantics_working_v1"
    / "collection_80ep"
    / "circle_calibrated_v1_open_loop_80ep_seed9700_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
)
DEFAULT_PAIRED_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_paired_screening_v2"
DEFAULT_OUTPUT_ROOT = DEFAULT_PAIRED_ROOT / "provenance_audit"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _approx_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
    return a == b


def _snapshot_fixed_contact(values: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "clearance_delta",
        "friction_scale",
        "peg_tilt_x",
        "peg_tilt_y",
        "teleop_noise_xy_amplitude",
        "teleop_noise_cycles",
        "teleop_noise_phase_x",
        "teleop_noise_phase_y",
        "fixed_hole_yaw_offset",
    )
    return {key: values.get(key) for key in keys if key in values}


def _spec_snapshot(spec) -> dict[str, Any]:
    payload = spec.to_dict()
    return {
        "episode_spec_id": payload["episode_spec_id"],
        "episode_id": payload["episode_id"],
        "scene": payload["scene"],
        "setting_id": payload["setting_id"],
        "profile_name": payload["profile_name"],
        "contact_condition_name": payload["contact_condition_name"],
        "hole_xy_offset_semantics": payload["hole_xy_offset_semantics"],
        "hole_xy_offset_distribution": payload["hole_xy_offset_distribution"],
        "trajectory_follows_randomized_hole": payload["trajectory_follows_randomized_hole"],
        "contact_generation_parameters_fixed": payload["contact_generation_parameters_fixed"],
        "trajectory_source": payload["trajectory_source"],
        "trajectory_family": payload["trajectory_family"],
        "trajectory_family_id": payload["trajectory_family_id"],
        "actual_hole_xy": payload["actual_hole_xy"],
        "fixed_contact_condition": _snapshot_fixed_contact(payload["fixed_contact_condition"]),
    }


def _load_collection_provenance(collection_root: Path) -> dict[str, Any]:
    summary_path = collection_root / "collection_summary.json"
    episodes_csv_path = collection_root / "episodes.csv"
    episode_specs_path = collection_root / "episode_specs.jsonl"
    trajectory_family_summary_path = collection_root / "trajectory_family_summary.json"

    summary = _load_json(summary_path)
    with episodes_csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    specs = load_episode_specs_jsonl(episode_specs_path)
    if not specs:
        raise ValueError(f"No EpisodeSpec entries found in {episode_specs_path}")

    unique = lambda attr: sorted({getattr(spec, attr) for spec in specs})  # noqa: E731
    unique_payload = lambda key: sorted({spec.to_dict()[key] for spec in specs})  # noqa: E731
    first_spec = specs[0]
    representative_specs = [_spec_snapshot(spec) for spec in specs[:3]]
    common_fields = {
        "scene": unique("scene"),
        "setting_id": unique("setting_id"),
        "profile_name": unique("profile_name"),
        "contact_condition_name": unique("contact_condition_name"),
        "hole_xy_offset_semantics": unique("hole_xy_offset_semantics"),
        "hole_xy_offset_distribution": unique("hole_xy_offset_distribution"),
        "trajectory_follows_randomized_hole": unique("trajectory_follows_randomized_hole"),
        "contact_generation_parameters_fixed": unique("contact_generation_parameters_fixed"),
        "trajectory_source": unique("trajectory_source"),
        "episode_spec_schema_version": unique_payload("episode_spec_schema_version"),
    }
    fixed_contact_keys = (
        "clearance_delta",
        "friction_scale",
        "peg_tilt_x",
        "peg_tilt_y",
        "teleop_noise_xy_amplitude",
        "teleop_noise_cycles",
        "teleop_noise_phase_x",
        "teleop_noise_phase_y",
        "fixed_hole_yaw_offset",
    )
    fixed_contact_unique: dict[str, list[Any]] = {}
    for key in fixed_contact_keys:
        values = sorted({float(spec.fixed_contact_condition[key]) for spec in specs})
        fixed_contact_unique[key] = values
    trajectory_families = sorted({spec.trajectory_family for spec in specs})
    episode_spec_ids = [spec.episode_spec_id for spec in specs]
    episode_ids = [int(spec.episode_id) for spec in specs]
    row_trajectory_sources = sorted({row["trajectory_source"] for row in csv_rows})
    row_trajectory_families = sorted({row["trajectory_family"] for row in csv_rows})
    trajectory_family_summary = _load_json(trajectory_family_summary_path)

    return {
        "summary_path": str(summary_path),
        "episodes_csv_path": str(episodes_csv_path),
        "episode_specs_path": str(episode_specs_path),
        "trajectory_family_summary_path": str(trajectory_family_summary_path),
        "summary": summary,
        "episode_count": len(specs),
        "episode_ids": episode_ids,
        "episode_spec_ids": episode_spec_ids,
        "first_episode_spec": _spec_snapshot(first_spec),
        "representative_episode_specs": representative_specs,
        "common_fields": common_fields,
        "fixed_contact_unique": fixed_contact_unique,
        "trajectory_families": trajectory_families,
        "csv_trajectory_sources": row_trajectory_sources,
        "csv_trajectory_families": row_trajectory_families,
        "trajectory_family_summary": trajectory_family_summary,
    }


def _load_paired_v2(paired_root: Path) -> dict[str, Any]:
    summary_path = paired_root / "paired_v2_summary.json"
    metadata_path = paired_root / "paired_v2_metadata.json"
    report_path = paired_root / "paired_v2_report.md"
    summary = _load_json(summary_path)
    metadata = _load_json(metadata_path)
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    return {
        "output_dir": str(paired_root),
        "summary_path": str(summary_path),
        "metadata_path": str(metadata_path),
        "report_path": str(report_path),
        "summary": summary,
        "metadata": metadata,
        "report_contains_insertion_success": "insertion_success" in report_text,
        "report_contains_max_contact_force": "max_contact_force" in report_text,
        "report_contains_old_decision_labels": any(term in report_text for term in ("baseline_win", "residual_win", "tie")),
        "report_contains_old_selector_terms": any(term in report_text for term in ("selector", "candidate_pool", "rejected_count", "hard_contact")),
        "report_contains_old_completion_terms": any(term in report_text for term in ("completion_like", "low_force_success", "depth_reached")),
    }


def _calibration_overview(calibration_summary_path: Path, calibration_report_path: Path) -> dict[str, Any]:
    summary = _load_json(calibration_summary_path)
    report_text = calibration_report_path.read_text(encoding="utf-8") if calibration_report_path.exists() else ""
    report_is_placeholder = "runtime results are pending manual execution" in report_text.lower()
    report_uses_completion_like = "completion_like" in report_text
    return {
        "overview": {
            "summary_path": str(calibration_summary_path),
            "report_path": str(calibration_report_path),
            "report_is_placeholder": report_is_placeholder,
            "report_uses_completion_like": report_uses_completion_like,
        },
        "summary_path": str(calibration_summary_path),
        "report_path": str(calibration_report_path),
        "summary": summary,
        "report_is_placeholder": report_is_placeholder,
        "report_uses_completion_like": report_uses_completion_like,
    }


def _compare_working_config_to_calibration(working_config: dict[str, Any], calibration: dict[str, Any]) -> list[dict[str, Any]]:
    summary = calibration["summary"]
    expected = {
        "recommended_collection_controller.candidate_name": "C400",
        "recommended_baseline_controller.candidate_name": "B325",
        "recommended_contact_condition.condition_name": working_config["contact_condition_name"],
        "recommended_contact_condition.clearance_delta": working_config["controlled_contact_profile"]["clearance_delta"],
        "recommended_contact_condition.friction_scale": working_config["controlled_contact_profile"]["friction_scale"],
        "recommended_contact_condition.peg_tilt_x": working_config["controlled_contact_profile"]["peg_tilt_x"],
        "recommended_contact_condition.peg_tilt_y": working_config["controlled_contact_profile"]["peg_tilt_y"],
        "recommended_contact_condition.teleop_noise_xy_amplitude": working_config["controlled_contact_profile"][
            "teleop_noise_xy_amplitude"
        ],
        "recommended_contact_condition.teleop_noise_cycles": working_config["controlled_contact_profile"][
            "teleop_noise_cycles"
        ],
        "recommended_contact_condition.teleop_noise_phase_x": working_config["controlled_contact_profile"][
            "teleop_noise_phase_x"
        ],
        "recommended_contact_condition.teleop_noise_phase_y": working_config["controlled_contact_profile"][
            "teleop_noise_phase_y"
        ],
        "recommended_contact_condition.hole_yaw_offset": working_config["controlled_contact_profile"]["hole_yaw_offset"],
    }
    observed = {
        "recommended_collection_controller.candidate_name": summary["recommended_collection_controller"]["candidate_name"],
        "recommended_baseline_controller.candidate_name": summary["recommended_baseline_controller"]["candidate_name"],
        "recommended_contact_condition.condition_name": summary["recommended_contact_condition"]["condition_name"],
        "recommended_contact_condition.clearance_delta": summary["recommended_contact_condition"]["clearance_delta"],
        "recommended_contact_condition.friction_scale": summary["recommended_contact_condition"]["friction_scale"],
        "recommended_contact_condition.peg_tilt_x": summary["recommended_contact_condition"]["peg_tilt_x"],
        "recommended_contact_condition.peg_tilt_y": summary["recommended_contact_condition"]["peg_tilt_y"],
        "recommended_contact_condition.teleop_noise_xy_amplitude": summary["recommended_contact_condition"][
            "teleop_noise_xy_amplitude"
        ],
        "recommended_contact_condition.teleop_noise_cycles": summary["recommended_contact_condition"][
            "teleop_noise_cycles"
        ],
        "recommended_contact_condition.teleop_noise_phase_x": summary["recommended_contact_condition"][
            "teleop_noise_phase_x"
        ],
        "recommended_contact_condition.teleop_noise_phase_y": summary["recommended_contact_condition"][
            "teleop_noise_phase_y"
        ],
        "recommended_contact_condition.hole_yaw_offset": summary["recommended_contact_condition"]["hole_yaw_offset"],
    }
    mismatches: list[dict[str, Any]] = []
    for key, expected_value in expected.items():
        observed_value = observed[key]
        if not _approx_equal(expected_value, observed_value):
            mismatches.append(
                {
                    "path": key,
                    "expected": expected_value,
                    "observed": observed_value,
                    "severity": "hard",
                }
            )
    return mismatches


def _compare_working_config_to_collection(working_config: dict[str, Any], collection: dict[str, Any]) -> list[dict[str, Any]]:
    spec = collection["first_episode_spec"]
    fixed = spec["fixed_contact_condition"]
    expected = {
        "scene": working_config["scene"],
        "setting": working_config["setting"],
        "profile_name": working_config["profile_name"],
        "contact_condition_name": working_config["contact_condition_name"],
        "hole_xy_offset_semantics": "global_object_placement",
        "hole_xy_offset_distribution": "uniform_disk(radius=0.02)",
        "trajectory_follows_randomized_hole": True,
        "contact_generation_parameters_fixed": True,
        "trajectory_source": "open_loop_family_episode_spec",
        "fixed_contact_condition.clearance_delta": working_config["controlled_contact_profile"]["clearance_delta"],
        "fixed_contact_condition.friction_scale": working_config["controlled_contact_profile"]["friction_scale"],
        "fixed_contact_condition.peg_tilt_x": working_config["controlled_contact_profile"]["peg_tilt_x"],
        "fixed_contact_condition.peg_tilt_y": working_config["controlled_contact_profile"]["peg_tilt_y"],
        "fixed_contact_condition.teleop_noise_xy_amplitude": working_config["controlled_contact_profile"][
            "teleop_noise_xy_amplitude"
        ],
        "fixed_contact_condition.teleop_noise_cycles": working_config["controlled_contact_profile"][
            "teleop_noise_cycles"
        ],
        "fixed_contact_condition.teleop_noise_phase_x": working_config["controlled_contact_profile"][
            "teleop_noise_phase_x"
        ],
        "fixed_contact_condition.teleop_noise_phase_y": working_config["controlled_contact_profile"][
            "teleop_noise_phase_y"
        ],
        "fixed_contact_condition.fixed_hole_yaw_offset": working_config["controlled_contact_profile"]["hole_yaw_offset"],
    }
    observed = {
        "scene": spec["scene"],
        "setting": spec["setting_id"],
        "profile_name": spec["profile_name"],
        "contact_condition_name": spec["contact_condition_name"],
        "hole_xy_offset_semantics": spec["hole_xy_offset_semantics"],
        "hole_xy_offset_distribution": spec["hole_xy_offset_distribution"],
        "trajectory_follows_randomized_hole": spec["trajectory_follows_randomized_hole"],
        "contact_generation_parameters_fixed": spec["contact_generation_parameters_fixed"],
        "trajectory_source": spec["trajectory_source"],
        "fixed_contact_condition.clearance_delta": fixed["clearance_delta"],
        "fixed_contact_condition.friction_scale": fixed["friction_scale"],
        "fixed_contact_condition.peg_tilt_x": fixed["peg_tilt_x"],
        "fixed_contact_condition.peg_tilt_y": fixed["peg_tilt_y"],
        "fixed_contact_condition.teleop_noise_xy_amplitude": fixed["teleop_noise_xy_amplitude"],
        "fixed_contact_condition.teleop_noise_cycles": fixed["teleop_noise_cycles"],
        "fixed_contact_condition.teleop_noise_phase_x": fixed["teleop_noise_phase_x"],
        "fixed_contact_condition.teleop_noise_phase_y": fixed["teleop_noise_phase_y"],
        "fixed_contact_condition.fixed_hole_yaw_offset": fixed["fixed_hole_yaw_offset"],
    }
    mismatches: list[dict[str, Any]] = []
    for key, expected_value in expected.items():
        observed_value = observed[key]
        if not _approx_equal(expected_value, observed_value):
            mismatches.append(
                {
                    "path": key,
                    "expected": expected_value,
                    "observed": observed_value,
                    "severity": "hard",
                }
            )
    return mismatches


def _compare_v2_paired_to_collection(paired: dict[str, Any], collection: dict[str, Any], working_config: dict[str, Any]) -> list[dict[str, Any]]:
    summary = paired["summary"]
    metadata = paired["metadata"]
    mismatches: list[dict[str, Any]] = []
    selected_episode_ids = list(metadata.get("selected_episode_ids") or [])
    selected_episode_spec_ids = list(metadata.get("selected_episode_spec_ids") or [])
    episode_order = list(metadata.get("episode_order") or [])
    debug_episode_spec_id = metadata.get("debug_episode_spec_id")
    if debug_episode_spec_id:
        debug_episode_spec_id = str(debug_episode_spec_id)
        if debug_episode_spec_id not in collection["episode_spec_ids"]:
            mismatches.append(
                {
                    "path": "paired_v2.debug_episode_spec_id",
                    "expected": "EpisodeSpec id present in collection provenance",
                    "observed": debug_episode_spec_id,
                    "severity": "hard",
                }
            )
            expected_episode_spec_ids = [debug_episode_spec_id]
            expected_episode_ids = []
        else:
            expected_episode_spec_ids = [debug_episode_spec_id]
            expected_episode_ids = [
                int(collection["episode_ids"][collection["episode_spec_ids"].index(debug_episode_spec_id)])
            ]
    else:
        expected_episode_ids = list(collection["episode_ids"][metadata.get("start_index", 0) : metadata.get("start_index", 0) + len(selected_episode_ids)])
        expected_episode_spec_ids = list(collection["episode_spec_ids"][metadata.get("start_index", 0) : metadata.get("start_index", 0) + len(selected_episode_spec_ids)])

    base_profile = str(summary.get("base_profile") or metadata.get("base_profile") or "")
    if not base_profile:
        mismatches.append(
            {
                "path": "paired_v2.base_profile",
                "expected": "non-empty fixed impedance profile name",
                "observed": base_profile,
                "severity": "hard",
            }
        )
    else:
        try:
            load_task_space_impedance_gains(DEFAULT_GAIN_CONFIG, base_profile)
        except Exception as exc:  # pragma: no cover - defensive provenance guard
            mismatches.append(
                {
                    "path": "paired_v2.base_profile",
                    "expected": "profile present in fixed_impedance.yaml",
                    "observed": f"{base_profile!r} ({exc})",
                    "severity": "hard",
                }
            )
    if metadata.get("replay_order") != "collection_jsonl_order":
        mismatches.append(
            {
                "path": "paired_v2.replay_order",
                "expected": "collection_jsonl_order",
                "observed": metadata.get("replay_order"),
                "severity": "hard",
            }
        )
    if metadata.get("episode_specs_path") != collection["episode_specs_path"]:
        mismatches.append(
            {
                "path": "paired_v2.episode_specs_path",
                "expected": collection["episode_specs_path"],
                "observed": metadata.get("episode_specs_path"),
                "severity": "hard",
            }
        )
    if metadata.get("collection_episodes_csv") != collection["episodes_csv_path"]:
        mismatches.append(
            {
                "path": "paired_v2.collection_episodes_csv",
                "expected": collection["episodes_csv_path"],
                "observed": metadata.get("collection_episodes_csv"),
                "severity": "hard",
            }
        )
    if selected_episode_ids != expected_episode_ids:
        mismatches.append(
            {
                "path": "paired_v2.selected_episode_ids",
                "expected": expected_episode_ids,
                "observed": selected_episode_ids,
                "severity": "hard",
            }
        )
    if selected_episode_spec_ids != expected_episode_spec_ids:
        mismatches.append(
            {
                "path": "paired_v2.selected_episode_spec_ids",
                "expected": expected_episode_spec_ids,
                "observed": selected_episode_spec_ids,
                "severity": "hard",
            }
        )
    if episode_order != list(range(len(selected_episode_ids))):
        mismatches.append(
            {
                "path": "paired_v2.episode_order",
                "expected": list(range(len(selected_episode_ids))),
                "observed": episode_order,
                "severity": "hard",
            }
        )
    if summary.get("num_episodes") != len(selected_episode_ids):
        mismatches.append(
            {
                "path": "paired_v2.num_episodes",
                "expected": len(selected_episode_ids),
                "observed": summary.get("num_episodes"),
                "severity": "hard",
            }
        )
    required_summary_keys = {
        "num_episodes",
        "baseline_success_count",
        "residual_success_count",
        "baseline_success_rate",
        "residual_success_rate",
        "baseline_mean_max_contact_force",
        "residual_mean_max_contact_force",
        "baseline_median_max_contact_force",
        "residual_median_max_contact_force",
        "mean_force_delta_residual_minus_baseline",
        "median_force_delta_residual_minus_baseline",
    }
    missing_summary = sorted(required_summary_keys.difference(summary.keys()))
    if missing_summary:
        mismatches.append(
            {
                "path": "paired_v2.summary_schema",
                "expected": sorted(required_summary_keys),
                "observed": missing_summary,
                "severity": "hard",
            }
        )
    if summary.get("policy_guard_hard_failures"):
        for item in summary["policy_guard_hard_failures"]:
            mismatches.append(
                {
                    "path": "paired_v2.policy_guard",
                    "expected": "no hard policy metadata failures",
                    "observed": item,
                    "severity": "hard",
                }
            )
    for key in (
        "stiffness_representation",
        "residual_parameterization",
        "residual_affects",
        "residual_unaffected",
        "smoothing_required",
        "smoothing_enabled",
        "smoothing_method",
        "smoothing_alpha",
        "policy_update_period_steps",
        "hold_between_updates",
    ):
        if key not in metadata:
            mismatches.append(
                {
                    "path": f"paired_v2.metadata.{key}",
                    "expected": "present",
                    "observed": None,
                    "severity": "hard",
                }
            )
    if metadata.get("smoothing_enabled") is not True:
        mismatches.append(
            {
                "path": "paired_v2.smoothing_enabled",
                "expected": True,
                "observed": metadata.get("smoothing_enabled"),
                "severity": "hard",
            }
        )
    if not paired["report_contains_insertion_success"] or not paired["report_contains_max_contact_force"]:
        mismatches.append(
            {
                "path": "paired_v2.report_schema",
                "expected": "report must mention insertion_success and max_contact_force",
                "observed": {
                    "insertion_success": paired["report_contains_insertion_success"],
                    "max_contact_force": paired["report_contains_max_contact_force"],
                },
                "severity": "hard",
            }
        )
    if paired["report_contains_old_decision_labels"] or paired["report_contains_old_selector_terms"] or paired["report_contains_old_completion_terms"]:
        mismatches.append(
            {
                "path": "paired_v2.report_schema",
                "expected": "report must not mention old selector / decision / completion terms",
                "observed": {
                    "old_decision_labels": paired["report_contains_old_decision_labels"],
                    "old_selector_terms": paired["report_contains_old_selector_terms"],
                    "old_completion_terms": paired["report_contains_old_completion_terms"],
                },
                "severity": "hard",
            }
        )

    return mismatches


def _is_placeholder_report(report_text: str) -> bool:
    lowered = report_text.lower()
    return "pending manual execution" in lowered or "implementation is implemented but runtime results are pending" in lowered


def _render_markdown(audit: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Track A Paired Screening Provenance Audit")
    lines.append("")
    lines.append(f"- safe_to_run_paired_eval: {str(audit['safe_to_run_paired_eval']).lower()}")
    lines.append(f"- reason: {audit['reason']}")
    lines.append(f"- required_fix_before_paired_eval: {audit['required_fix_before_paired_eval']}")
    lines.append("")
    lines.append("## Canonical expectation")
    for key, value in audit["canonical_expectation"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Calibration")
    for key, value in audit["calibration"]["overview"].items():
        if key == "summary":
            continue
        lines.append(f"- {key}: {value}")
    lines.append(f"- recommended_collection_controller: {audit['calibration']['summary']['recommended_collection_controller']['candidate_name']}")
    lines.append(f"- recommended_baseline_controller: {audit['calibration']['summary']['recommended_baseline_controller']['candidate_name']}")
    lines.append(f"- recommended_contact_condition: {audit['calibration']['summary']['recommended_contact_condition']['condition_name']}")
    lines.append("")
    lines.append("## Collection")
    lines.append(f"- episode_count: {audit['collection']['episode_count']}")
    lines.append(f"- trajectory_sources: {audit['collection']['csv_trajectory_sources']}")
    lines.append(f"- trajectory_families: {audit['collection']['trajectory_families']}")
    lines.append(f"- first_episode_spec_id: {audit['collection']['first_episode_spec']['episode_spec_id']}")
    lines.append(f"- first_actual_hole_xy: {audit['collection']['first_episode_spec']['actual_hole_xy']}")
    lines.append("")
    lines.append("## Paired screening v2")
    paired = audit["paired_screening_v2"]
    lines.append(f"- output_dir: {paired['output_dir']}")
    lines.append(f"- summary_path: {paired['summary_path']}")
    lines.append(f"- metadata_path: {paired['metadata_path']}")
    lines.append(f"- report_path: {paired['report_path']}")
    lines.append(f"- runner_version: {paired['summary'].get('runner_version')}")
    lines.append(f"- num_episodes: {paired['summary'].get('num_episodes')}")
    lines.append(f"- base_profile: {paired['metadata'].get('base_profile')}")
    lines.append(f"- replay_order: {paired['metadata'].get('replay_order')}")
    lines.append(f"- selected_episode_ids: {paired['metadata'].get('selected_episode_ids')}")
    lines.append(f"- selected_episode_spec_ids: {paired['metadata'].get('selected_episode_spec_ids')}")
    lines.append(f"- episode_order: {paired['metadata'].get('episode_order')}")
    lines.append(f"- episode_specs_path: {paired['metadata'].get('episode_specs_path')}")
    lines.append(f"- collection_episodes_csv: {paired['metadata'].get('collection_episodes_csv')}")
    lines.append(f"- stiffness_representation: {paired['metadata'].get('stiffness_representation')}")
    lines.append(f"- residual_parameterization: {paired['metadata'].get('residual_parameterization')}")
    lines.append(f"- residual_affects: {paired['metadata'].get('residual_affects')}")
    lines.append(f"- residual_unaffected: {paired['metadata'].get('residual_unaffected')}")
    lines.append(f"- smoothing_enabled: {paired['metadata'].get('smoothing_enabled')}")
    lines.append(f"- smoothing_method: {paired['metadata'].get('smoothing_method')}")
    lines.append(f"- smoothing_alpha: {paired['metadata'].get('smoothing_alpha')}")
    lines.append("")
    lines.append("## Mismatches")
    if audit["mismatches"]:
        for mismatch in audit["mismatches"]:
            lines.append(
                f"- [{mismatch['severity']}] {mismatch['path']}: expected {mismatch['expected']!r}, observed {mismatch['observed']!r}"
            )
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Notes")
    lines.append("- The paired screening v2 artifact is only considered valid when it replays the collection EpisodeSpecs sequentially and uses the new minimal objective schema.")
    lines.append("- Old selector, hard-contact, completion-like, low_force_success, and win-loss semantics are not part of the main protocol.")
    lines.append("- The paired baseline profile may be any valid fixed impedance profile defined in configs/controllers/fixed_impedance.yaml.")
    return "\n".join(lines) + "\n"


def _dedupe_mismatches(mismatches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for mismatch in mismatches:
        key = (str(mismatch["path"]), json.dumps(mismatch["expected"], sort_keys=True, default=str), json.dumps(mismatch["observed"], sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(mismatch)
    return deduped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Track A paired screening provenance against the working config.")
    parser.add_argument("--working-config", type=Path, default=DEFAULT_WORKING_CONFIG)
    parser.add_argument("--calibration-summary", type=Path, default=DEFAULT_CALIBRATION_SUMMARY)
    parser.add_argument("--calibration-report", type=Path, default=DEFAULT_CALIBRATION_REPORT)
    parser.add_argument("--collection-root", type=Path, default=DEFAULT_COLLECTION_ROOT)
    parser.add_argument("--paired-root", type=Path, default=DEFAULT_PAIRED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    working_config = _load_json(args.working_config)
    calibration = _calibration_overview(args.calibration_summary, args.calibration_report)
    collection = _load_collection_provenance(args.collection_root)
    paired = _load_paired_v2(args.paired_root)

    mismatches = []
    mismatches.extend(_compare_working_config_to_calibration(working_config, calibration))
    mismatches.extend(_compare_working_config_to_collection(working_config, collection))
    mismatches.extend(_compare_v2_paired_to_collection(paired, collection, working_config))
    mismatches = _dedupe_mismatches(mismatches)

    hard_mismatches = [item for item in mismatches if item["severity"] == "hard"]
    safe_to_run_paired_eval = not hard_mismatches
    if safe_to_run_paired_eval:
        reason = "Calibration, collection, and v2 paired screening provenance are aligned."
        required_fix_before_paired_eval = []
    else:
        reason = "v2 paired screening does not yet satisfy the collection EpisodeSpec provenance contract."
        required_fix_before_paired_eval = [
            "Ensure the v2 runner replays the selected EpisodeSpecs sequentially with the minimal objective schema.",
            "Provide a policy artifact whose metadata satisfies the new v2 stiffness schema.",
            "Keep episode_specs_path and collection_episodes_csv non-null in the v2 metadata.",
        ]

    audit_payload: dict[str, Any] = {
        "status": "passed",
        "safe_to_run_paired_eval": safe_to_run_paired_eval,
        "reason": reason,
        "required_fix_before_paired_eval": required_fix_before_paired_eval,
        "canonical_expectation": {
            "scene": working_config["scene"],
            "setting": working_config["setting"],
            "profile_name": working_config["profile_name"],
            "collection_controller_profile": working_config["collection_controller_profile"],
            "baseline_controller_profile": working_config["baseline_controller_profile"],
            "contact_condition_name": working_config["contact_condition_name"],
            "hole_xy_offset_semantics": "global_object_placement",
            "hole_xy_offset_distribution": "uniform_disk(radius=0.02)",
            "trajectory_follows_randomized_hole": True,
            "contact_generation_parameters_fixed": True,
            "controlled_contact_profile": working_config["controlled_contact_profile"],
        },
        "calibration": calibration,
        "collection": collection,
        "paired_screening_v2": paired,
        "mismatches": mismatches,
    }

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "paired_screening_provenance_audit.json", audit_payload)
    _write_text(output_root / "paired_screening_provenance_audit.md", _render_markdown(audit_payload))
    print(json.dumps(audit_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
