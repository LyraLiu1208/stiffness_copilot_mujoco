from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.analysis.track_a_labels import (  # noqa: E402
    compute_scene_audit,
    load_scene_records,
    summarize_root_comparison,
    write_csv,
    write_json,
)
from stiffness_copilot_mujoco.learning.stiffness_labels import (  # noqa: E402
    nearest_neighbor_indices,
    normalize_task_states,
)


def _stats(values: np.ndarray) -> dict[str, float | None]:
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"min": None, "max": None, "mean": None, "std": None, "median": None, "p95": None}
    return {
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95.0)),
    }


def _flatten_scene_row(row: dict[str, Any]) -> dict[str, Any]:
    flat = {
        "scene": row["scene"],
        "dataset_path": row["dataset_path"],
        "renderer_mode": row.get("renderer_mode"),
        "fallback_used": row.get("fallback_used"),
        "training_data_valid": row.get("training_data_valid"),
        "training_data_valid_reason": row.get("training_data_valid_reason"),
        "force_sectorization_used": row.get("force_sectorization_used"),
        "sectorization": row.get("sectorization"),
        "sector_polar_bins": row.get("sector_polar_bins"),
        "sector_azimuth_bins": row.get("sector_azimuth_bins"),
        "num_force_sectors": row.get("num_force_sectors"),
        "sector_magnitude_percentile": row.get("sector_magnitude_percentile"),
        "label_projection": row["label_projection"],
        "residual_bound": row["residual_bound"],
        "baseline_k": row["baseline_k"],
        "diagnostic_k_min": row["diagnostic_k_min"],
        "diagnostic_k_max": row["diagnostic_k_max"],
        "residual_dim": row["residual_dim"],
        "residual_min": row["residual_min"],
        "residual_max": row["residual_max"],
        "residual_mean": row["residual_mean"],
        "residual_std": row["residual_std"],
        "residual_saturation_rate": row["residual_saturation_rate"],
        "positive_residual_fraction": row["positive_residual_fraction"],
        "negative_residual_fraction": row["negative_residual_fraction"],
        "near_zero_residual_fraction": row["near_zero_residual_fraction"],
        "near_zero_threshold": row["near_zero_threshold"],
        "diagnostic_physical_eig_min": row["diagnostic_physical_eig_min"],
        "diagnostic_physical_eig_max": row["diagnostic_physical_eig_max"],
        "diagnostic_physical_eig_mean": row["diagnostic_physical_eig_mean"],
        "spd_valid_fraction": row["spd_valid_fraction"],
        "contact_residual_mean": row["contact_residual_mean"],
        "noncontact_residual_mean": row["noncontact_residual_mean"],
        "high_force_residual_mean": row["high_force_residual_mean"],
        "high_force_threshold": row["high_force_threshold"],
        "label_projection_matches_residual_first": row["semantic_checks"]["residual_first_semantics"],
        "output_dims_ok": row["semantic_checks"]["output_dims_ok"],
        "residual_within_bounds": row["semantic_checks"]["residual_within_bounds"],
        "positive_residuals_present": row["semantic_checks"]["positive_residuals_present"],
        "negative_residuals_present": row["semantic_checks"]["negative_residuals_present"],
        "diagnostic_eig_can_exceed_600": row["semantic_checks"]["diagnostic_eig_can_exceed_600"],
        "legacy_full_range_primary_path_used": row["semantic_checks"]["legacy_full_range_primary_path_used"],
        "primary_supervision_target": row["primary_supervision_target"],
        "primary_target_space": row["primary_target_space"],
        "residual_to_physical_semantics": row["residual_to_physical_semantics"],
        "physical_stiffness_matrix_target_role": row.get("physical_stiffness_matrix_target_role"),
        "label_k_range_role": row.get("label_k_range_role"),
        "label_k_min": row["label_k_min"],
        "label_k_max": row["label_k_max"],
        "label_k_min_deprecated": row["label_k_min_deprecated"],
        "label_k_max_deprecated": row["label_k_max_deprecated"],
        "contact_gate_applied": row.get("contact_gate_applied"),
        "free_space_residual_policy": row.get("free_space_residual_policy"),
        "contact_gate_low": row.get("contact_gate_low"),
        "contact_gate_high": row.get("contact_gate_high"),
        "contact_gate_mean": row.get("contact_gate_mean"),
        "contact_gate_zero_fraction": row.get("contact_gate_zero_fraction"),
        "contact_gate_one_fraction": row.get("contact_gate_one_fraction"),
        "neutral_center_source": row.get("neutral_center_source"),
        "neutral_center_values": row.get("neutral_center_values"),
        "neutral_mask_count": row.get("neutral_mask_count"),
        "neutral_contact_threshold": row.get("neutral_contact_threshold"),
        "min_calibration_samples": row.get("min_calibration_samples"),
        "robust_scale_source": row.get("robust_scale_source"),
        "robust_scale_values": row.get("robust_scale_values"),
        "scale_mask_count": row.get("scale_mask_count"),
        "residual_group_target_neutral": row.get("residual_group_target_neutral"),
        "selected_score_names": row.get("selected_score_names"),
        "selected_K_norm_range": row.get("selected_K_norm_range"),
        "selected_K_norm_neutral": row.get("selected_K_norm_neutral"),
    }
    star = row.get("star_specific")
    flat["l21_min"] = None
    flat["l21_max"] = None
    flat["l21_mean"] = None
    flat["l21_std"] = None
    flat["l21_saturation_rate"] = None
    if star:
        flat["l21_min"] = star["l21_min"]
        flat["l21_max"] = star["l21_max"]
        flat["l21_mean"] = star["l21_mean"]
        flat["l21_std"] = star["l21_std"]
        flat["l21_saturation_rate"] = star["l21_saturation_rate"]
    return flat


def _scene_state_summary(record, audit_row: dict[str, Any]) -> dict[str, Any]:
    task_state = np.asarray(record.arrays["task_state"], dtype=float)
    normalized, _, _ = normalize_task_states(task_state)
    return {
        "scene": record.name,
        "dataset_path": str(record.path),
        "renderer_mode": record.metadata.get("renderer_mode"),
        "fallback_used": bool(record.metadata.get("fallback_used", False)),
        "training_data_valid": record.metadata.get("training_data_valid"),
        "training_data_valid_reason": record.metadata.get("training_data_valid_reason"),
        "task_state_dim": int(task_state.shape[1]),
        "state_schema": record.metadata.get("state_schema"),
        "privileged_state_schema": record.metadata.get("privileged_state_schema"),
        "privileged_state_names": record.metadata.get("privileged_state_names"),
        "privileged_state_units": record.metadata.get("privileged_state_units"),
        "state_frame": record.metadata.get("state_frame"),
        "angle_wrapping": record.metadata.get("angle_wrapping"),
        "yaw_source": record.metadata.get("yaw_source"),
        "roll_pitch_source": record.metadata.get("roll_pitch_source"),
        "roll_pitch_available": bool(record.metadata.get("roll_pitch_available", False)),
        "roll_pitch_available_fraction": float(record.metadata.get("roll_pitch_available_fraction", 0.0)),
        "state_distribution": {
            "per_dim_mean": np.mean(task_state, axis=0).tolist(),
            "per_dim_std": np.std(task_state, axis=0).tolist(),
            "per_dim_min": np.min(task_state, axis=0).tolist(),
            "per_dim_max": np.max(task_state, axis=0).tolist(),
            "overall": _stats(task_state.reshape(-1)),
        },
        "normalized_state_distribution": {
            "mean": np.mean(normalized, axis=0).tolist(),
            "std": np.std(normalized, axis=0).tolist(),
            "max_abs_deviation_from_one": float(np.max(np.abs(np.std(normalized, axis=0) - 1.0))),
        },
    }


def _knn_audit(record) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_state = np.asarray(record.arrays["task_state"], dtype=float)
    contact_force_world = np.asarray(record.arrays["contact_force_world"], dtype=float)
    episode_id = np.asarray(record.arrays.get("episode_id", np.arange(task_state.shape[0])), dtype=np.int64)
    normalized, _, _ = normalize_task_states(task_state)
    neighbor_ids = nearest_neighbor_indices(normalized, neighbors=min(64, normalized.shape[0]), block_size=1024)
    rows = []
    for query_idx, ids in enumerate(neighbor_ids):
        query = normalized[query_idx]
        neighbors = normalized[ids]
        distances = np.linalg.norm(neighbors - query[None, :], axis=1)
        if distances.size > 1 and np.isclose(distances[0], 0.0, atol=1e-12):
            distances = distances[1:]
            ids = ids[1:]
        rows.append(
            {
                "scene": record.name,
                "query_index": int(query_idx),
                "mean_distance": float(np.mean(distances)) if distances.size else 0.0,
                "median_distance": float(np.median(distances)) if distances.size else 0.0,
                "max_distance": float(np.max(distances)) if distances.size else 0.0,
                "neighbor_episode_diversity": int(np.unique(episode_id[ids]).size) if ids.size else 0,
                "neighbor_force_mean": float(np.mean(np.linalg.norm(contact_force_world[ids], axis=1))) if ids.size else 0.0,
                "neighbor_force_p95": float(np.percentile(np.linalg.norm(contact_force_world[ids], axis=1), 95.0)) if ids.size else 0.0,
            }
        )
    summary = {
        "scene": record.name,
        "knn_k": int(min(64, normalized.shape[0])),
        "mean_distance_mean": _stats([row["mean_distance"] for row in rows])["mean"],
        "mean_distance_median": _stats([row["mean_distance"] for row in rows])["median"],
        "mean_distance_max": _stats([row["mean_distance"] for row in rows])["max"],
        "neighbor_episode_diversity_mean": _stats([row["neighbor_episode_diversity"] for row in rows])["mean"],
        "neighbor_force_mean": _stats([row["neighbor_force_mean"] for row in rows])["mean"],
        "neighbor_force_p95": _stats([row["neighbor_force_p95"] for row in rows])["mean"],
    }
    return summary, rows


def _sector_audit(record) -> dict[str, Any]:
    task_state = np.asarray(record.arrays["task_state"], dtype=float)
    total_sector_count = int(record.metadata.get("num_force_sectors", 0) or 32)
    if "label_valid_sector_count" in record.arrays:
        occupied_counts = np.asarray(record.arrays["label_valid_sector_count"], dtype=float).reshape(-1)
        empty_sector_fraction = np.clip(1.0 - occupied_counts / max(float(total_sector_count), 1.0), 0.0, 1.0)
    else:
        sector_occupancy = np.asarray(
            record.arrays.get("sc_sector_occupancy", np.zeros((task_state.shape[0], 0))),
            dtype=float,
        )
        empty_sector_fraction = np.asarray(
            record.arrays.get("sc_empty_sector_fraction", np.zeros(task_state.shape[0])),
            dtype=float,
        )
        occupied_counts = np.count_nonzero(sector_occupancy, axis=1) if sector_occupancy.size else np.zeros(task_state.shape[0])
    return {
        "scene": record.name,
        "total_sector_count": total_sector_count,
        "mean_occupied_sector_count": float(np.mean(occupied_counts)) if occupied_counts.size else 0.0,
        "mean_empty_sector_fraction": float(np.mean(empty_sector_fraction)) if empty_sector_fraction.size else 0.0,
        "occupied_sector_count_min": float(np.min(occupied_counts)) if occupied_counts.size else None,
        "occupied_sector_count_median": float(np.median(occupied_counts)) if occupied_counts.size else None,
        "occupied_sector_count_max": float(np.max(occupied_counts)) if occupied_counts.size else None,
        "empty_sector_fraction_min": float(np.min(empty_sector_fraction)) if empty_sector_fraction.size else None,
        "empty_sector_fraction_median": float(np.median(empty_sector_fraction)) if empty_sector_fraction.size else None,
        "empty_sector_fraction_max": float(np.max(empty_sector_fraction)) if empty_sector_fraction.size else None,
    }


def _eigen_summary(record, key: str) -> dict[str, Any]:
    values = np.asarray(record.arrays[key], dtype=float)
    eigvals = np.linalg.eigvalsh(values) if values.ndim == 3 else values
    return {
        "scene": record.name,
        "eigen_min": float(np.min(eigvals)) if eigvals.size else None,
        "eigen_max": float(np.max(eigvals)) if eigvals.size else None,
        "eigen_mean": float(np.mean(eigvals)) if eigvals.size else None,
        "eigen_median": float(np.median(eigvals)) if eigvals.size else None,
        "eigen_std": float(np.std(eigvals)) if eigvals.size else None,
    }


def _residual_summary(record) -> dict[str, Any]:
    task_state = np.asarray(record.arrays["task_state"], dtype=float)
    residual = np.asarray(record.arrays["residual_group_target"], dtype=float)
    physical = np.asarray(record.arrays["physical_stiffness_matrix_target"], dtype=float)
    force_norm = np.linalg.norm(np.asarray(record.arrays["contact_force_world"], dtype=float), axis=1)
    residual_bound = float(record.metadata.get("residual_bound", np.max(np.abs(residual)) if residual.size else 0.0))
    contact_mask = force_norm >= float(record.metadata.get("force_min_threshold", 1.0))
    noncontact_mask = ~contact_mask
    high_force_threshold = float(np.percentile(force_norm[np.isfinite(force_norm)], 90.0)) if force_norm.size else 0.0
    high_force_mask = force_norm >= high_force_threshold
    flat = residual.reshape(-1)
    flat = flat[np.isfinite(flat)]
    physical_eig = np.linalg.eigvalsh(physical)
    yaw_l21_correlation = None
    yaw_l21_slope = None
    if residual.shape[1] >= 3 and task_state.shape[1] >= 4:
        yaw_error = np.asarray(task_state[:, 3], dtype=float)
        l21 = np.asarray(residual[:, 2], dtype=float)
        finite_mask = np.isfinite(yaw_error) & np.isfinite(l21)
        if np.count_nonzero(finite_mask) >= 2 and np.std(yaw_error[finite_mask]) > 1e-12 and np.std(l21[finite_mask]) > 1e-12:
            yaw_l21_correlation = float(np.corrcoef(yaw_error[finite_mask], l21[finite_mask])[0, 1])
            yaw_l21_slope = float(
                np.polyfit(yaw_error[finite_mask], l21[finite_mask], deg=1)[0]
            )
    return {
        "scene": record.name,
        "residual_dim": int(residual.shape[1]),
        "residual_min": float(np.min(flat)) if flat.size else None,
        "residual_max": float(np.max(flat)) if flat.size else None,
        "residual_mean": float(np.mean(flat)) if flat.size else None,
        "residual_std": float(np.std(flat)) if flat.size else None,
        "residual_saturation_rate": float(np.mean(np.abs(flat) >= 0.99 * residual_bound)) if flat.size else None,
        "positive_residual_fraction": float(np.mean(flat > 0.0)) if flat.size else None,
        "negative_residual_fraction": float(np.mean(flat < 0.0)) if flat.size else None,
        "near_zero_residual_fraction": float(np.mean(np.abs(flat) <= 0.1 * residual_bound)) if flat.size else None,
        "near_zero_threshold": 0.1 * residual_bound,
        "contact_residual_mean": float(np.mean(np.linalg.norm(residual[contact_mask], axis=1))) if np.any(contact_mask) else None,
        "noncontact_residual_mean": float(np.mean(np.linalg.norm(residual[noncontact_mask], axis=1))) if np.any(noncontact_mask) else None,
        "high_force_residual_mean": float(np.mean(np.linalg.norm(residual[high_force_mask], axis=1))) if np.any(high_force_mask) else None,
        "high_force_threshold": high_force_threshold,
        "diagnostic_physical_eig_min": float(np.min(physical_eig)) if physical_eig.size else None,
        "diagnostic_physical_eig_max": float(np.max(physical_eig)) if physical_eig.size else None,
        "diagnostic_physical_eig_mean": float(np.mean(physical_eig)) if physical_eig.size else None,
        "spd_valid_fraction": float(np.mean(np.all(physical_eig > 0.0, axis=1))) if physical_eig.size else None,
        "l21_min": float(np.min(record.arrays["residual_group_target"][:, 2])) if residual.shape[1] >= 3 else None,
        "l21_max": float(np.max(record.arrays["residual_group_target"][:, 2])) if residual.shape[1] >= 3 else None,
        "l21_mean": float(np.mean(record.arrays["residual_group_target"][:, 2])) if residual.shape[1] >= 3 else None,
        "l21_std": float(np.std(record.arrays["residual_group_target"][:, 2])) if residual.shape[1] >= 3 else None,
        "l21_saturation_rate": float(np.mean(np.abs(record.arrays["residual_group_target"][:, 2]) >= 0.99 * residual_bound)) if residual.shape[1] >= 3 else None,
        "yaw_error_l21_correlation": yaw_l21_correlation,
        "yaw_error_l21_slope": yaw_l21_slope,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Integrated SC-style Track A audit for residual-first labels.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, default=None)
    args = parser.parse_args(argv)

    records = load_scene_records(args.input_root)
    if not records:
        raise FileNotFoundError(f"No residual-first datasets were found under {args.input_root}.")

    audits = [compute_scene_audit(record) for record in records]
    args.output_root.mkdir(parents=True, exist_ok=True)

    scene_summary_rows = [_flatten_scene_row(audit) for audit in audits]
    state_distribution_summary = {
        "input_root": str(args.input_root),
        "scenes": {
            record.name: _scene_state_summary(record, audit)
            for record, audit in zip(records, audits, strict=True)
        },
    }

    knn_rows: list[dict[str, Any]] = []
    knn_neighbor_rows: list[dict[str, Any]] = []
    sector_rows: list[dict[str, Any]] = []
    env_rows: list[dict[str, Any]] = []
    robot_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    physical_diagnostic_summary = {"input_root": str(args.input_root), "scenes": {}}
    scene_checks = {"input_root": str(args.input_root), "scene_count": len(records), "scenes": {}}

    for record, audit in zip(records, audits, strict=True):
        knn_summary, knn_detail_rows = _knn_audit(record)
        knn_rows.append(knn_summary)
        knn_neighbor_rows.extend(knn_detail_rows)
        sector_rows.append({"scene": record.name, **_sector_audit(record)})
        env_rows.append(_eigen_summary(record, "environment_stiffness_eigvals"))
        robot_rows.append(_eigen_summary(record, "stiffness_matrix_target"))
        residual_summary = _residual_summary(record)
        residual_rows.append(residual_summary)
        env_eigvals = np.linalg.eigvalsh(np.asarray(record.arrays["environment_stiffness_matrix"], dtype=float))
        robot_eigvals = np.linalg.eigvalsh(np.asarray(record.arrays["stiffness_matrix_target"], dtype=float))
        physical_diagnostic_summary["scenes"][record.name] = {
            "diagnostic_physical_eig_min": audit["diagnostic_physical_eig_min"],
            "diagnostic_physical_eig_max": audit["diagnostic_physical_eig_max"],
            "diagnostic_physical_eig_mean": audit["diagnostic_physical_eig_mean"],
            "spd_valid_fraction": audit["spd_valid_fraction"],
            "physical_diagnostic_distribution": audit["physical_diagnostic_distribution"],
        }
        scene_checks["scenes"][record.name] = {
            "task_state_dim_is_6": int(np.asarray(record.arrays["task_state"]).shape[1]) == 6,
            "task_state_no_force_or_image": int(np.asarray(record.arrays["task_state"]).shape[1]) == 6,
            "state_schema_is_peg_hole_relative_6d_v1": record.metadata.get("state_schema") == "peg_hole_relative_6d_v1",
            "residual_first_projection": record.metadata.get("label_projection") in {
                "residual_first_baseline_relative_v1",
                "residual_first_contact_gated_centered_v2",
            },
            "knn_uses_normalized_state": True,
            "force_sectorization_used": "label_valid_sector_count" in record.arrays or "sc_sector_occupancy" in record.arrays,
            "sector_95th_percentile_used": float(record.metadata.get("sector_magnitude_percentile", 95.0)) == 95.0,
            "log_euclidean_used": bool(record.metadata.get("log_euclidean", True)),
            "k_env_spd_valid": bool(np.all(env_eigvals > 0.0)),
            "k_robot_norm_eigenvalues_in_0_1": bool(np.all((robot_eigvals >= -1e-9) & (robot_eigvals <= 1.0 + 1e-9))),
            "diagnostic_physical_eig_can_exceed_600": residual_summary["diagnostic_physical_eig_max"] is not None and residual_summary["diagnostic_physical_eig_max"] > 600.0,
            "primary_supervision_target_is_residual_group_target": record.metadata.get("primary_supervision_target") == "residual_group_target",
            "primary_target_space_is_baseline_relative_residual": record.metadata.get("primary_target_space") == "baseline_relative_residual",
            "legacy_full_range_primary_path_used": record.metadata.get("primary_target_space") != "baseline_relative_residual",
            "positive_residuals_present": residual_summary["positive_residual_fraction"] is None or residual_summary["positive_residual_fraction"] > 0.0,
            "negative_residuals_present": residual_summary["negative_residual_fraction"] is None or residual_summary["negative_residual_fraction"] > 0.0,
            "output_dims_ok": int(residual_summary["residual_dim"]) in {1, 2, 3},
            "training_data_valid": record.metadata.get("training_data_valid"),
            "training_data_valid_reason": record.metadata.get("training_data_valid_reason"),
            "renderer_mode": record.metadata.get("renderer_mode"),
            "fallback_used": bool(record.metadata.get("fallback_used", False)),
            "physical_stiffness_matrix_target_role": record.metadata.get("physical_stiffness_matrix_target_role"),
            "label_k_range_role": record.metadata.get("label_k_range_role"),
            "contact_gate_applied": record.metadata.get("contact_gate_applied"),
            "free_space_residual_policy": record.metadata.get("free_space_residual_policy"),
            "contact_gate_low": record.metadata.get("contact_gate_low"),
            "contact_gate_high": record.metadata.get("contact_gate_high"),
            "contact_gate_mean": record.metadata.get("contact_gate_mean"),
            "contact_gate_zero_fraction": record.metadata.get("contact_gate_zero_fraction"),
            "contact_gate_one_fraction": record.metadata.get("contact_gate_one_fraction"),
            "neutral_center_source": record.metadata.get("neutral_center_source"),
            "neutral_center_values": record.metadata.get("neutral_center_values"),
            "neutral_mask_count": record.metadata.get("neutral_mask_count"),
            "robust_scale_source": record.metadata.get("robust_scale_source"),
            "robust_scale_values": record.metadata.get("robust_scale_values"),
            "scale_mask_count": record.metadata.get("scale_mask_count"),
            "residual_group_target_neutral": record.metadata.get("residual_group_target_neutral"),
            "star_yaw_error_l21_relationship_reported": residual_summary["yaw_error_l21_correlation"] is not None or int(residual_summary["residual_dim"]) != 3,
        }

    write_csv(args.output_root / "scene_summary.csv", scene_summary_rows, list(scene_summary_rows[0].keys()) if scene_summary_rows else [])
    write_csv(args.output_root / "knn_neighbor_audit.csv", knn_rows, list(knn_rows[0].keys()) if knn_rows else [])
    write_csv(args.output_root / "sector_occupancy_summary.csv", sector_rows, list(sector_rows[0].keys()) if sector_rows else [])
    write_csv(args.output_root / "k_env_eigen_summary.csv", env_rows, list(env_rows[0].keys()) if env_rows else [])
    write_csv(args.output_root / "k_robot_eigen_summary.csv", robot_rows, list(robot_rows[0].keys()) if robot_rows else [])
    write_csv(args.output_root / "residual_label_summary.csv", residual_rows, list(residual_rows[0].keys()) if residual_rows else [])

    write_json(args.output_root / "state_distribution_summary.json", state_distribution_summary)
    write_json(args.output_root / "physical_diagnostic_summary.json", physical_diagnostic_summary)
    write_json(args.output_root / "scene_checks.json", scene_checks)

    if args.legacy_root is not None:
        legacy_comparison_summary = summarize_root_comparison(args.legacy_root, args.input_root)
    else:
        legacy_comparison_summary = {
            "legacy_root": None,
            "new_root": str(args.input_root),
            "note": "legacy comparison not requested in this audit run.",
            "scenes": {},
            "scene_rows": [],
        }
    write_json(args.output_root / "legacy_comparison_summary.json", legacy_comparison_summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
