from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.dataset_schema import validate_learning_dataset


MODE_NAMES = {
    0: "success_insertion",
    1: "rim_probe",
    2: "spiral_search",
    3: "yaw_probe",
    4: "jam_recovery",
    5: "perturbed_insertion",
}


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
    }


def _percentiles(values: np.ndarray, points: tuple[float, ...] = (0.0, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 100.0)) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {f"p{point:g}": 0.0 for point in points}
    percentile_values = np.percentile(values, points)
    return {f"p{point:g}": float(value) for point, value in zip(points, percentile_values, strict=True)}


def _mode_report(
    *,
    mask: np.ndarray,
    contact: np.ndarray,
    contact_force_norm: np.ndarray,
    valid_sector_count: np.ndarray,
    stiffness_eigvals: np.ndarray,
) -> dict:
    in_contact = contact[:, 0] > 0.5
    stiffness_values = stiffness_eigvals[mask].reshape(-1)
    contact_values = stiffness_eigvals[mask & in_contact].reshape(-1)
    return {
        "num_samples": int(np.sum(mask)),
        "contact_ratio": float(np.mean(in_contact[mask])) if np.any(mask) else 0.0,
        "contact_force_world_norm_percentiles": _percentiles(contact_force_norm[mask]),
        "label_valid_sector_count_percentiles": _percentiles(valid_sector_count[mask]),
        "stiffness_eigenvalue_percentiles": _percentiles(stiffness_values),
        "stiffness_eigenvalue_percentiles_contact_only": _percentiles(contact_values),
    }


def _gate_summary(report: dict) -> dict:
    valid_sector = report["label_valid_sector_count"]
    valid_sector_percentiles = report["label_valid_sector_count_percentiles"]
    stiffness_p25 = report["stiffness_eigenvalue_percentiles"]["p25"]
    contact_stiffness_p25 = report["stiffness_eigenvalue_percentiles_contact_only"]["p25"]
    by_mode = report.get("by_mode", {})
    success_ratio = report.get("episode_success_ratio_by_mode", {})
    rim = by_mode.get("rim_probe", {})
    checks = {
        "global_contact_ratio_ge_0_50": report["contact_ratio"] >= 0.50,
        "global_valid_sector_max_ge_4": valid_sector["max"] >= 4.0,
        "success_insertion_success_ratio_ge_0_80": success_ratio.get("success_insertion", 0.0) >= 0.80,
        "rim_probe_contact_ratio_ge_0_60": bool(rim) and rim["contact_ratio"] >= 0.60,
        "rim_probe_valid_sector_p75_ge_2": bool(rim)
        and rim["label_valid_sector_count_percentiles"]["p75"] >= 2.0,
        "stiffness_p25_not_saturated": stiffness_p25 < 0.95 or contact_stiffness_p25 < 0.95,
    }
    feature2_checks = {}
    if "spiral_search" in by_mode:
        feature2_checks = {
            "feature2_global_valid_sector_p75_ge_3": valid_sector_percentiles["p75"] >= 3.0,
            "feature2_global_valid_sector_max_ge_5": valid_sector["max"] >= 5.0,
            "feature2_spiral_contact_ratio_ge_0_60": by_mode["spiral_search"]["contact_ratio"] >= 0.60,
        }
    feature3_checks = {}
    if "yaw_probe" in by_mode:
        yaw = by_mode["yaw_probe"]
        yaw_contact_eigs = yaw["stiffness_eigenvalue_percentiles_contact_only"]
        feature3_checks = {
            "feature3_yaw_contact_ratio_ge_0_60": yaw["contact_ratio"] >= 0.60,
            "feature3_yaw_valid_sector_p75_ge_3": yaw["label_valid_sector_count_percentiles"]["p75"] >= 3.0,
            "feature3_contact_stiffness_p25_lt_0_01": yaw_contact_eigs["p25"] < 0.01,
            "feature3_contact_stiffness_p50_lt_0_9999": yaw_contact_eigs["p50"] < 0.9999,
        }
    feature4_checks = {}
    if "jam_recovery" in by_mode:
        jam = by_mode["jam_recovery"]
        feature4_checks = {
            "feature4_global_contact_ratio_ge_0_75": report["contact_ratio"] >= 0.75,
            "feature4_global_valid_sector_p75_ge_3": valid_sector_percentiles["p75"] >= 3.0,
            "feature4_global_valid_sector_max_ge_8": valid_sector["max"] >= 8.0,
            "feature4_jam_contact_ratio_ge_0_80": jam["contact_ratio"] >= 0.80,
            "feature4_jam_valid_sector_p75_ge_3": jam["label_valid_sector_count_percentiles"]["p75"] >= 3.0,
        }
    balanced_checks = {}
    if "success_insertion" in by_mode and any(
        mode_name in by_mode for mode_name in ("spiral_search", "yaw_probe", "jam_recovery")
    ):
        success_depth = report.get("episode_final_depth_mean_by_mode", {}).get("success_insertion", 0.0)
        success_lateral = report.get("episode_final_lateral_mean_by_mode", {}).get("success_insertion", 1.0)
        balanced_checks = {
            "balanced_success_ratio_ge_0_80": success_ratio.get("success_insertion", 0.0) >= 0.80,
            "balanced_success_depth_mean_ge_0_025": success_depth >= 0.025,
            "balanced_success_lateral_mean_le_0_001": success_lateral <= 0.001,
            "balanced_global_contact_ratio_ge_0_50": report["contact_ratio"] >= 0.50,
            "balanced_global_valid_sector_p75_ge_3": valid_sector_percentiles["p75"] >= 3.0,
            "balanced_global_valid_sector_max_ge_8": valid_sector["max"] >= 8.0,
            "balanced_stiffness_p25_not_saturated": stiffness_p25 < 0.95 or contact_stiffness_p25 < 0.95,
        }
        if "spiral_search" in by_mode:
            balanced_checks.update(
                {
                    "balanced_spiral_contact_ratio_ge_0_60": by_mode["spiral_search"]["contact_ratio"] >= 0.60,
                    "balanced_spiral_valid_sector_p75_ge_3": by_mode["spiral_search"][
                        "label_valid_sector_count_percentiles"
                    ]["p75"]
                    >= 3.0,
                }
            )
        if "yaw_probe" in by_mode:
            balanced_checks.update(
                {
                    "balanced_yaw_contact_ratio_ge_0_60": by_mode["yaw_probe"]["contact_ratio"] >= 0.60,
                    "balanced_yaw_valid_sector_p75_ge_3": by_mode["yaw_probe"][
                        "label_valid_sector_count_percentiles"
                    ]["p75"]
                    >= 3.0,
                }
            )
        if "jam_recovery" in by_mode:
            balanced_checks.update(
                {
                    "balanced_jam_contact_ratio_ge_0_80": by_mode["jam_recovery"]["contact_ratio"] >= 0.80,
                    "balanced_jam_valid_sector_p75_ge_3": by_mode["jam_recovery"][
                        "label_valid_sector_count_percentiles"
                    ]["p75"]
                    >= 3.0,
                }
            )
    balanced_stage_passed = bool(balanced_checks) and bool(all(balanced_checks.values()))
    return {
        "passed": bool(all(checks.values())) or balanced_stage_passed,
        "checks": checks,
        "feature2_passed": bool(feature2_checks) and bool(all(feature2_checks.values())),
        "feature2_checks": feature2_checks,
        "feature3_passed": bool(feature3_checks) and bool(all(feature3_checks.values())),
        "feature3_checks": feature3_checks,
        "feature4_passed": bool(feature4_checks) and bool(all(feature4_checks.values())),
        "feature4_checks": feature4_checks,
        "balanced_stage_passed": balanced_stage_passed,
        "balanced_stage_checks": balanced_checks,
    }


def inspect_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    validate_learning_dataset(arrays, metadata)

    contact = arrays["contact_state"]
    in_contact = contact[:, 0] > 0.5
    normal_force = contact[:, 1]
    tangential_force = contact[:, 2]
    normal_norm = np.linalg.norm(contact[:, 6:9], axis=1)
    penetration = contact[:, 9]
    contact_velocity = contact[:, 10]
    episode_ids, episode_counts = np.unique(arrays["episode_id"], return_counts=True)
    stiffness_eigvals = np.linalg.eigvalsh(arrays["stiffness_matrix_target"])
    stiffness_eigvals_contact = stiffness_eigvals[in_contact].reshape(-1)
    stiffness_eigvals_free = stiffness_eigvals[~in_contact].reshape(-1)
    task_state = arrays["task_state"]
    contact_force_norm = np.linalg.norm(arrays["contact_force_world"], axis=1)
    label_contact_ratio = arrays["label_neighbor_contact_ratio"]
    valid_sector_count = arrays["label_valid_sector_count"]
    environment_eigvals = arrays["environment_stiffness_eigvals"].reshape(-1)
    raw_robot_eigvals = arrays["raw_robot_stiffness_eigvals"].reshape(-1)
    normalization_mask = arrays["label_normalization_mask"] > 0.5
    hole_clearance_delta = arrays.get("hole_clearance_delta")
    mode_id = arrays.get("mode_id")

    report = {
        "path": str(path),
        "num_episodes": int(len(episode_ids)),
        "num_samples": int(arrays["state"].shape[0]),
        "state_dim": int(arrays["state"].shape[1]),
        "action_dim": int(arrays["action"].shape[1]),
        "contact_dim": int(contact.shape[1]),
        "contact_ratio": float(np.mean(in_contact)),
        "normal_force": _stats(normal_force),
        "normal_force_contact_only": _stats(normal_force[in_contact]),
        "tangential_force": _stats(tangential_force),
        "penetration_depth": _stats(penetration),
        "contact_velocity": _stats(contact_velocity),
        "contact_normal_norm_contact_only": _stats(normal_norm[in_contact]),
        "reward_proxy": _stats(arrays["reward_proxy"]),
        "episode_length": _stats(episode_counts),
        "task_state_dim": int(task_state.shape[1]),
        "task_state_abs": _stats(np.abs(task_state)),
        "contact_force_world_norm": _stats(contact_force_norm),
        "contact_force_world_norm_percentiles": _percentiles(contact_force_norm),
        "stiffness_eigenvalues": _stats(stiffness_eigvals),
        "stiffness_eigenvalue_percentiles": _percentiles(stiffness_eigvals.reshape(-1)),
        "stiffness_eigenvalue_percentiles_contact_only": _percentiles(stiffness_eigvals_contact),
        "stiffness_eigenvalue_percentiles_free_only": _percentiles(stiffness_eigvals_free),
        "stiffness_cholesky_dim": int(arrays["stiffness_cholesky_target"].shape[1]),
        "label_neighbor_contact_ratio": _stats(label_contact_ratio),
        "label_neighbor_contact_ratio_percentiles": _percentiles(label_contact_ratio),
        "label_valid_sector_count": _stats(valid_sector_count),
        "label_valid_sector_count_percentiles": _percentiles(valid_sector_count),
        "label_normalization_sample_ratio": float(np.mean(normalization_mask)),
        "environment_stiffness_eigvalue_percentiles": _percentiles(environment_eigvals),
        "raw_robot_stiffness_eigvalue_percentiles": _percentiles(raw_robot_eigvals),
        "episode_mode_counts": metadata.get("episode_mode_counts", {}),
        "episode_success_counts": metadata.get("episode_success_counts", {}),
        "episode_success_ratio_by_mode": metadata.get("episode_success_ratio_by_mode", {}),
        "episode_final_depth_mean_by_mode": metadata.get("episode_final_depth_mean_by_mode", {}),
        "episode_final_lateral_mean_by_mode": metadata.get("episode_final_lateral_mean_by_mode", {}),
    }
    if hole_clearance_delta is not None:
        report["hole_clearance_delta"] = _stats(hole_clearance_delta)
        report["hole_clearance_delta_percentiles"] = _percentiles(hole_clearance_delta)
    if mode_id is not None:
        by_mode = {}
        for value in np.unique(mode_id):
            int_value = int(value)
            name = MODE_NAMES.get(int_value, f"mode_{int_value}")
            by_mode[name] = _mode_report(
                mask=mode_id == value,
                contact=contact,
                contact_force_norm=contact_force_norm,
                valid_sector_count=valid_sector_count,
                stiffness_eigvals=stiffness_eigvals,
            )
        report["by_mode"] = by_mode
        report["gate_summary"] = _gate_summary(report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if np.any(in_contact) and np.max(np.abs(normal_norm[in_contact] - 1.0)) > 1e-5:
        raise RuntimeError("Contact normal norm is not approximately 1 for contact samples.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect learning dataset statistics.")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)
    inspect_dataset(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
