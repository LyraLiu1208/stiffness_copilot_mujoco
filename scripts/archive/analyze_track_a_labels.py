from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.bad_case_registry import classify_bad_case  # noqa: E402
from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds, compute_force_metrics  # noqa: E402
from stiffness_copilot_mujoco.evaluation.shared_protocol_adapter import resolve_depth_reached  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_dataset import validate_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.stiffness_labels import cholesky_params_to_matrix  # noqa: E402


DEFAULT_DATASETS = (
    ROOT / "artifacts" / "datasets" / "residual_bc" / "circle_medium_200ep_seed0_residual_bc.npz",
    ROOT / "artifacts" / "datasets" / "residual_bc" / "polygon_medium_200ep_seed0_residual_bc.npz",
    ROOT / "artifacts" / "datasets" / "residual_bc" / "star_medium_200ep_seed0_residual_bc.npz",
)
DEFAULT_EVALUATION_DIRS = (
    ROOT / "artifacts" / "evaluations" / "residual_bc_pareto" / "circle_medium_200ep_pareto",
    ROOT / "artifacts" / "evaluations" / "residual_bc_pareto" / "polygon_medium_200ep_pareto",
    ROOT / "artifacts" / "evaluations" / "residual_bc_pareto" / "star_medium_200ep_pareto",
)
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "evaluations" / "track_a_label_validation"
DEFAULT_NOTES_INVENTORY = ROOT.parent / "Notes" / "thesis" / "track_a_label_validation_inventory.json"

TASK_STATE_FIELDS = (
    "tip_rel_x",
    "tip_rel_y",
    "tip_rel_z",
    "tilt_x",
    "tilt_y",
    "peg_yaw",
    "insertion_depth",
    "hole_clearance_delta",
)
PHASE_NAMES = {
    0: "approach_hold",
    1: "descend",
    2: "insert",
    3: "final_hold",
}
PERCENTILES = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Mapping[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stats(values: Iterable[float] | np.ndarray) -> dict[str, float | int | None]:
    array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    result: dict[str, float | int | None] = {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "nonfinite_count": int(array.size - finite.size),
    }
    if finite.size == 0:
        result.update({"min": None, "mean": None, "std": None, "median": None, "p95": None, "p99": None, "max": None})
        return result
    result.update(
        {
            "min": float(np.min(finite)),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
            "median": float(np.median(finite)),
            "p95": float(np.percentile(finite, 95.0)),
            "p99": float(np.percentile(finite, 99.0)),
            "max": float(np.max(finite)),
        }
    )
    for percentile in PERCENTILES:
        result[f"p{percentile:g}"] = float(np.percentile(finite, percentile))
    return result


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return None
    x = x[mask]
    y = y[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, values.size + 1, dtype=float)
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    _ = unique
    for group in np.flatnonzero(counts > 1):
        mask = inverse == group
        ranks[mask] = float(np.mean(ranks[mask]))
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return None
    return _pearson(_rankdata(x[mask]), _rankdata(y[mask]))


def _safe_eigvalsh(matrices: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=float)
    return np.linalg.eigvalsh(0.5 * (matrices + np.swapaxes(matrices, -1, -2)))


def _load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    validate_residual_dataset(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    return arrays, metadata


def _finite_report(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    total_nonfinite = 0
    for key, value in arrays.items():
        array = np.asarray(value)
        item: dict[str, Any] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        if np.issubdtype(array.dtype, np.number):
            finite = np.isfinite(array)
            item["finite"] = bool(np.all(finite))
            item["nonfinite_count"] = int(array.size - int(np.sum(finite)))
            total_nonfinite += int(item["nonfinite_count"])
        else:
            item["finite"] = None
            item["nonfinite_count"] = None
        rows[key] = item
    return {"total_nonfinite_count": total_nonfinite, "arrays": rows}


def _distribution_row(dataset: str, scene: str, quantity: str, component: str, values: np.ndarray) -> dict[str, Any]:
    stats = _stats(values)
    return {
        "dataset": dataset,
        "scene": scene,
        "quantity": quantity,
        "component": component,
        **stats,
    }


def _write_distribution_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "scene",
        "quantity",
        "component",
        "count",
        "finite_count",
        "nonfinite_count",
        "min",
        "mean",
        "std",
        "median",
        "p1",
        "p5",
        "p25",
        "p50",
        "p75",
        "p95",
        "p99",
        "max",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _component_rows(dataset_name: str, scene: str, quantity: str, values: np.ndarray) -> list[dict[str, Any]]:
    array = np.asarray(values, dtype=float)
    rows: list[dict[str, Any]] = []
    if array.ndim == 1:
        rows.append(_distribution_row(dataset_name, scene, quantity, "value", array))
    elif array.ndim == 2:
        for idx in range(array.shape[1]):
            rows.append(_distribution_row(dataset_name, scene, quantity, f"dim_{idx}", array[:, idx]))
        rows.append(_distribution_row(dataset_name, scene, quantity, "norm", np.linalg.norm(array, axis=1)))
    else:
        rows.append(_distribution_row(dataset_name, scene, quantity, "all_values", array.reshape(-1)))
    return rows


def _reconstruction_error(matrices: np.ndarray, params: np.ndarray) -> dict[str, Any]:
    if matrices.shape[0] == 0:
        return _stats(np.zeros(0))
    reconstructed = np.stack([cholesky_params_to_matrix(row) for row in np.asarray(params, dtype=float)], axis=0)
    return _stats(np.linalg.norm(np.asarray(matrices, dtype=float) - reconstructed, axis=(1, 2)))


def _dataset_inventory_row(path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> dict[str, Any]:
    base_spec = metadata.get("base_stiffness_spec", {})
    return {
        "path": str(path),
        "exists": path.exists(),
        "schema_version": metadata.get("schema_version"),
        "scene": metadata.get("scene"),
        "setting_id": metadata.get("setting_id") or metadata.get("difficulty"),
        "seed": metadata.get("seed"),
        "num_episodes": metadata.get("num_episodes"),
        "num_samples": metadata.get("num_samples"),
        "sample_stride": metadata.get("sample_stride"),
        "task_state_dim": metadata.get("task_state_dim"),
        "residual_dim": metadata.get("residual_dim"),
        "target": metadata.get("target"),
        "label_k_min": metadata.get("label_k_min"),
        "label_k_max": metadata.get("label_k_max"),
        "label_neighbors": metadata.get("label_neighbors"),
        "knn_block_size": metadata.get("knn_block_size"),
        "base_profile": metadata.get("base_profile"),
        "active_group_names": base_spec.get("active_group_names"),
        "residual_bounds": base_spec.get("residual_bounds"),
        "base_matrix": base_spec.get("base_matrix"),
        "keys": sorted(arrays.keys()),
        "shapes": {key: list(np.asarray(value).shape) for key, value in arrays.items()},
        "finite_report": _finite_report(arrays),
    }


def _phase_ids(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    action = np.asarray(arrays["action"], dtype=float)
    if action.ndim != 2 or action.shape[1] == 0:
        return np.full(action.shape[0], -1, dtype=int)
    return np.rint(action[:, -1]).astype(int)


def _contact_mask(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    contact_state = np.asarray(arrays["contact_state"], dtype=float)
    return contact_state[:, 0] > 0.5


def _normal_force(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    contact_state = np.asarray(arrays["contact_state"], dtype=float)
    if contact_state.ndim == 2 and contact_state.shape[1] >= 2:
        return np.asarray(contact_state[:, 1], dtype=float)
    return np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)


def _episode_indices(arrays: Mapping[str, np.ndarray]) -> dict[int, np.ndarray]:
    episode_id = np.asarray(arrays["episode_id"], dtype=int)
    timestamp = np.asarray(arrays["timestamp"], dtype=float)
    result: dict[int, np.ndarray] = {}
    for episode in sorted(np.unique(episode_id)):
        idx = np.flatnonzero(episode_id == int(episode))
        order = np.argsort(timestamp[idx], kind="mergesort")
        result[int(episode)] = idx[order]
    return result


def analyze_distributions(
    dataset_name: str,
    path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scene = str(metadata.get("scene", dataset_name))
    rows: list[dict[str, Any]] = []
    force_world = np.asarray(arrays["contact_force_world"], dtype=float)
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    residual_theta = np.asarray(arrays["residual_theta_target"], dtype=float)
    physical_eig = _safe_eigvalsh(np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float))
    normalized_eig = _safe_eigvalsh(np.asarray(arrays["stiffness_matrix_target"], dtype=float))
    env_eig = np.asarray(arrays["environment_stiffness_eigvals"], dtype=float)
    raw_robot_eig = np.asarray(arrays["raw_robot_stiffness_eigvals"], dtype=float)
    contact = _contact_mask(arrays)
    force_norm = np.linalg.norm(force_world, axis=1)

    rows.extend(_component_rows(dataset_name, scene, "contact_force_world", force_world))
    rows.append(_distribution_row(dataset_name, scene, "contact_force_norm", "norm", force_norm))
    rows.extend(_component_rows(dataset_name, scene, "environment_stiffness_eigvals", env_eig))
    rows.extend(_component_rows(dataset_name, scene, "raw_complementary_robot_stiffness_eigvals", raw_robot_eig))
    rows.extend(_component_rows(dataset_name, scene, "normalized_robot_stiffness_eigvals", normalized_eig))
    rows.extend(_component_rows(dataset_name, scene, "physical_robot_stiffness_eigvals", physical_eig))
    rows.extend(_component_rows(dataset_name, scene, "residual_group_target", residual))
    rows.extend(_component_rows(dataset_name, scene, "residual_theta_target", residual_theta))
    rows.append(
        _distribution_row(
            dataset_name,
            scene,
            "label_neighbor_contact_ratio",
            "value",
            np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float),
        )
    )
    rows.append(
        _distribution_row(
            dataset_name,
            scene,
            "label_valid_sector_count",
            "value",
            np.asarray(arrays["label_valid_sector_count"], dtype=float),
        )
    )
    rows.append(
        _distribution_row(
            dataset_name,
            scene,
            "label_normalization_mask",
            "value",
            np.asarray(arrays["label_normalization_mask"], dtype=float),
        )
    )

    base_spec = metadata.get("base_stiffness_spec", {})
    bounds = np.asarray(base_spec.get("residual_bounds", []), dtype=float)
    if bounds.size == residual.shape[1]:
        saturation = np.abs(residual) >= (0.99 * bounds[None, :])
        bound_violation = np.abs(residual) > (bounds[None, :] + 1e-9)
        saturation_rate = np.mean(saturation, axis=0)
        violation_count = np.sum(bound_violation, axis=0)
    else:
        saturation_rate = np.zeros(residual.shape[1], dtype=float)
        violation_count = np.full(residual.shape[1], -1, dtype=int)

    env_anisotropy = env_eig[:, -1] / np.maximum(env_eig[:, 0], 1e-12)
    physical_anisotropy = physical_eig[:, -1] / np.maximum(physical_eig[:, 0], 1e-12)
    residual_abs = np.abs(residual)
    label_k_min = float(metadata.get("label_k_min", np.nan))
    label_k_max = float(metadata.get("label_k_max", np.nan))
    lower_tol = 1e-5
    upper_tol = 1e-5
    physical_lower_hit = physical_eig <= label_k_min + lower_tol if np.isfinite(label_k_min) else np.zeros_like(physical_eig, dtype=bool)
    physical_upper_hit = physical_eig >= label_k_max - upper_tol if np.isfinite(label_k_max) else np.zeros_like(physical_eig, dtype=bool)
    residual_directionality: dict[str, Any] = {}
    if residual.shape[1] >= 2:
        residual_directionality = {
            "mean_abs_dim_difference": float(np.mean(np.abs(residual_abs[:, 0] - residual_abs[:, 1]))),
            "p95_abs_dim_difference": float(np.percentile(np.abs(residual_abs[:, 0] - residual_abs[:, 1]), 95.0)),
            "signed_dim_correlation": _pearson(residual[:, 0], residual[:, 1]),
            "mean_x_minus_y": float(np.mean(residual[:, 0] - residual[:, 1])),
        }
    elif residual.shape[1] == 1:
        residual_directionality = {"shared_lateral_residual": True}

    summary = {
        "dataset": str(path),
        "scene": scene,
        "sample_count": int(residual.shape[0]),
        "episode_count": int(len(np.unique(arrays["episode_id"]))),
        "contact_sample_count": int(np.sum(contact)),
        "contact_sample_fraction": float(np.mean(contact)),
        "finite_report": _finite_report(arrays),
        "force_norm": _stats(force_norm),
        "environment_eigvals": {
            "per_value": _stats(env_eig.reshape(-1)),
            "min_eig": _stats(env_eig[:, 0]),
            "mid_eig": _stats(env_eig[:, 1]),
            "max_eig": _stats(env_eig[:, 2]),
            "anisotropy_ratio": _stats(env_anisotropy),
        },
        "raw_complementary_robot_eigvals": {
            "per_value": _stats(raw_robot_eig.reshape(-1)),
            "min_eig": _stats(raw_robot_eig[:, 0]),
            "max_eig": _stats(raw_robot_eig[:, 2]),
        },
        "normalized_robot_eigvals": {
            "per_value": _stats(normalized_eig.reshape(-1)),
            "min_eig": _stats(normalized_eig[:, 0]),
            "max_eig": _stats(normalized_eig[:, 2]),
            "anisotropy_ratio": _stats(normalized_eig[:, -1] / np.maximum(normalized_eig[:, 0], 1e-12)),
        },
        "physical_robot_eigvals": {
            "per_value": _stats(physical_eig.reshape(-1)),
            "min_eig": _stats(physical_eig[:, 0]),
            "max_eig": _stats(physical_eig[:, 2]),
            "anisotropy_ratio": _stats(physical_anisotropy),
            "label_k_min": label_k_min,
            "label_k_max": label_k_max,
            "lower_bound_hit_rate_per_value": float(np.mean(physical_lower_hit)),
            "upper_bound_hit_rate_per_value": float(np.mean(physical_upper_hit)),
            "sample_any_lower_bound_hit_rate": float(np.mean(np.any(physical_lower_hit, axis=1))),
            "sample_any_upper_bound_hit_rate": float(np.mean(np.any(physical_upper_hit, axis=1))),
        },
        "residual_group_target": {
            "norm": _stats(np.linalg.norm(residual, axis=1)),
            "per_dim": {f"dim_{idx}": _stats(residual[:, idx]) for idx in range(residual.shape[1])},
            "abs_per_dim": {f"dim_{idx}": _stats(np.abs(residual[:, idx])) for idx in range(residual.shape[1])},
            "bounds": bounds.tolist(),
            "saturation_rate_99pct_bound": saturation_rate.tolist(),
            "bound_violation_count": violation_count.tolist(),
            "directionality": residual_directionality,
        },
        "residual_theta_target": {
            "norm": _stats(np.linalg.norm(residual_theta, axis=1)),
            "per_dim": {f"theta_{idx}": _stats(residual_theta[:, idx]) for idx in range(residual_theta.shape[1])},
        },
        "label_diagnostics": {
            "neighbor_contact_ratio": _stats(np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float)),
            "valid_sector_count": _stats(np.asarray(arrays["label_valid_sector_count"], dtype=float)),
            "normalization_mask_rate": float(np.mean(np.asarray(arrays["label_normalization_mask"], dtype=float) > 0.5)),
        },
        "reconstruction_error": {
            "normalized_matrix_from_cholesky": _reconstruction_error(
                np.asarray(arrays["stiffness_matrix_target"], dtype=float),
                np.asarray(arrays["stiffness_cholesky_target"], dtype=float),
            ),
            "physical_matrix_from_cholesky": _reconstruction_error(
                np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float),
                np.asarray(arrays["physical_stiffness_cholesky_target"], dtype=float),
            ),
        },
    }
    return rows, summary


def analyze_outliers(
    dataset_name: str,
    path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    env_eig = np.asarray(arrays["environment_stiffness_eigvals"], dtype=float)
    physical_eig = _safe_eigvalsh(np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float))
    normalized_eig = _safe_eigvalsh(np.asarray(arrays["stiffness_matrix_target"], dtype=float))
    base_spec = metadata.get("base_stiffness_spec", {})
    bounds = np.asarray(base_spec.get("residual_bounds", []), dtype=float)
    if bounds.size == residual.shape[1]:
        residual_bound_violation = np.abs(residual) > (bounds[None, :] + 1e-9)
        saturation = np.abs(residual) >= (0.99 * bounds[None, :])
    else:
        residual_bound_violation = np.zeros_like(residual, dtype=bool)
        saturation = np.zeros_like(residual, dtype=bool)

    q1, q3 = np.percentile(force_norm, (25.0, 75.0))
    iqr_threshold = q3 + 10.0 * max(q3 - q1, 1e-12)
    top_force_indices = np.argsort(force_norm)[-10:][::-1]
    episode_id = np.asarray(arrays["episode_id"], dtype=int)
    timestamp = np.asarray(arrays["timestamp"], dtype=float)
    return {
        "dataset": str(path),
        "scene": metadata.get("scene"),
        "finite_report": _finite_report(arrays),
        "residual_bound_violation_total": int(np.sum(residual_bound_violation)),
        "residual_bound_violation_by_dim": np.sum(residual_bound_violation, axis=0).tolist(),
        "residual_saturation_total_99pct_bound": int(np.sum(saturation)),
        "residual_saturation_rate_by_dim_99pct_bound": np.mean(saturation, axis=0).tolist(),
        "normalized_eig_nonpositive_count": int(np.sum(normalized_eig <= 0.0)),
        "physical_eig_nonpositive_count": int(np.sum(physical_eig <= 0.0)),
        "physical_eig_below_label_k_min_count": int(np.sum(physical_eig < float(metadata.get("label_k_min", 0.0)) - 1e-6)),
        "physical_eig_above_label_k_max_count": int(np.sum(physical_eig > float(metadata.get("label_k_max", np.inf)) + 1e-6)),
        "environment_eig_nonpositive_count": int(np.sum(env_eig <= 0.0)),
        "force_outlier_threshold_iqr10": float(iqr_threshold),
        "force_outlier_count_iqr10": int(np.sum(force_norm > iqr_threshold)),
        "force_spike_count_gt_1000n": int(np.sum(force_norm >= 1000.0)),
        "top_force_samples": [
            {
                "sample_index": int(idx),
                "episode_id": int(episode_id[idx]),
                "timestamp": float(timestamp[idx]),
                "force_norm": float(force_norm[idx]),
                "residual_norm": float(np.linalg.norm(residual[idx])),
                "contact": bool(_contact_mask(arrays)[idx]),
            }
            for idx in top_force_indices
        ],
        "environment_eig_max": float(np.max(env_eig)),
        "physical_eig_min": float(np.min(physical_eig)),
        "physical_eig_max": float(np.max(physical_eig)),
    }


def analyze_smoothness(
    dataset_name: str,
    path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    env_eig = np.asarray(arrays["environment_stiffness_eigvals"], dtype=float)
    physical_eig = _safe_eigvalsh(np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float))
    contact = _contact_mask(arrays)
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    timestamp = np.asarray(arrays["timestamp"], dtype=float)

    residual_jumps: list[float] = []
    residual_rates: list[float] = []
    env_jumps: list[float] = []
    physical_jumps: list[float] = []
    force_jumps: list[float] = []
    top_jump_rows: list[dict[str, Any]] = []
    onset_rows: list[dict[str, Any]] = []

    for episode, idx in _episode_indices(arrays).items():
        if idx.size < 2:
            continue
        dt = np.diff(timestamp[idx])
        dt_safe = np.where(dt <= 1e-12, 1.0, dt)
        res_diff = np.linalg.norm(np.diff(residual[idx], axis=0), axis=1)
        env_diff = np.linalg.norm(np.diff(env_eig[idx], axis=0), axis=1)
        physical_diff = np.linalg.norm(np.diff(physical_eig[idx], axis=0), axis=1)
        force_diff = np.abs(np.diff(force_norm[idx]))
        residual_jumps.extend(float(v) for v in res_diff)
        residual_rates.extend(float(v) for v in res_diff / dt_safe)
        env_jumps.extend(float(v) for v in env_diff)
        physical_jumps.extend(float(v) for v in physical_diff)
        force_jumps.extend(float(v) for v in force_diff)
        for local in np.argsort(res_diff)[-3:][::-1]:
            absolute_idx = int(idx[local + 1])
            top_jump_rows.append(
                {
                    "dataset": dataset_name,
                    "episode_id": int(episode),
                    "sample_index": absolute_idx,
                    "timestamp": float(timestamp[absolute_idx]),
                    "residual_jump_norm": float(res_diff[local]),
                    "residual_rate_norm": float(res_diff[local] / dt_safe[local]),
                    "force_jump_norm": float(force_diff[local]),
                    "contact_before": bool(contact[idx[local]]),
                    "contact_after": bool(contact[idx[local + 1]]),
                }
            )

        local_contact = np.flatnonzero(contact[idx])
        if local_contact.size:
            onset = int(local_contact[0])
            pre = np.arange(max(0, onset - 3), onset)
            post = np.arange(onset, min(idx.size, onset + 3))
            if pre.size and post.size:
                pre_res = residual[idx[pre]]
                post_res = residual[idx[post]]
                onset_rows.append(
                    {
                        "episode_id": int(episode),
                        "onset_sample_index": int(idx[onset]),
                        "onset_timestamp": float(timestamp[idx[onset]]),
                        "pre_residual_norm_mean": float(np.mean(np.linalg.norm(pre_res, axis=1))),
                        "post_residual_norm_mean": float(np.mean(np.linalg.norm(post_res, axis=1))),
                        "post_minus_pre_residual_norm": float(
                            np.mean(np.linalg.norm(post_res, axis=1)) - np.mean(np.linalg.norm(pre_res, axis=1))
                        ),
                        "onset_jump_norm": float(np.linalg.norm(residual[idx[onset]] - residual[idx[onset - 1]]))
                        if onset > 0
                        else None,
                        "onset_force": float(force_norm[idx[onset]]),
                    }
                )

    onset_delta = np.array([row["post_minus_pre_residual_norm"] for row in onset_rows], dtype=float) if onset_rows else np.zeros(0)
    onset_jump = np.array([row["onset_jump_norm"] for row in onset_rows if row["onset_jump_norm"] is not None], dtype=float)
    return {
        "dataset": str(path),
        "scene": metadata.get("scene"),
        "sample_stride": metadata.get("sample_stride"),
        "residual_jump_norm": _stats(np.asarray(residual_jumps, dtype=float)),
        "residual_rate_norm_per_second": _stats(np.asarray(residual_rates, dtype=float)),
        "environment_eig_jump_norm": _stats(np.asarray(env_jumps, dtype=float)),
        "physical_eig_jump_norm": _stats(np.asarray(physical_jumps, dtype=float)),
        "force_jump_norm": _stats(np.asarray(force_jumps, dtype=float)),
        "contact_onset_episode_count": int(len(onset_rows)),
        "contact_onset_post_minus_pre_residual_norm": _stats(onset_delta),
        "contact_onset_single_step_jump_norm": _stats(onset_jump),
        "top_residual_jump_samples": sorted(top_jump_rows, key=lambda row: float(row["residual_jump_norm"]), reverse=True)[:20],
        "contact_onset_rows": onset_rows[:50],
    }


def _group_summary(values: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(values)[mask]
    if selected.ndim == 2:
        result = {"norm": _stats(np.linalg.norm(selected, axis=1))}
        for idx in range(selected.shape[1]):
            result[f"dim_{idx}"] = _stats(selected[:, idx])
        return result
    return {"value": _stats(selected)}


def analyze_contact_phases(
    dataset_name: str,
    path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    env_eig = np.asarray(arrays["environment_stiffness_eigvals"], dtype=float)
    physical_eig = _safe_eigvalsh(np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float))
    contact = _contact_mask(arrays)
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    task_state = np.asarray(arrays["task_state"], dtype=float)
    phase_id = _phase_ids(arrays)
    n = residual.shape[0]
    pre_onset = np.zeros(n, dtype=bool)
    onset_window = np.zeros(n, dtype=bool)

    for idx in _episode_indices(arrays).values():
        local_contact = np.flatnonzero(contact[idx])
        if local_contact.size == 0:
            continue
        onset = int(local_contact[0])
        pre_onset[idx[max(0, onset - 3) : onset]] = True
        onset_window[idx[onset : min(idx.size, onset + 3)]] = True

    masks: dict[str, np.ndarray] = {
        "all": np.ones(n, dtype=bool),
        "non_contact": ~contact,
        "contact": contact,
        "pre_contact_window": pre_onset,
        "contact_onset_window": onset_window,
        "insert_phase": phase_id == 2,
        "final_hold_phase": phase_id == 3,
        "deep_insertion_ge_15mm": task_state[:, 6] >= 0.015,
        "contact_deep_insertion_ge_15mm": contact & (task_state[:, 6] >= 0.015),
    }
    for phase_value, phase_name in PHASE_NAMES.items():
        masks[f"phase_{phase_name}"] = phase_id == phase_value

    result: dict[str, Any] = {
        "dataset": str(path),
        "scene": metadata.get("scene"),
        "phase_group_count": {},
        "groups": {},
    }
    for name, mask in masks.items():
        result["phase_group_count"][name] = int(np.sum(mask))
        result["groups"][name] = {
            "sample_count": int(np.sum(mask)),
            "sample_fraction": float(np.mean(mask)),
            "residual_group_target": _group_summary(residual, mask),
            "residual_norm": _stats(np.linalg.norm(residual[mask], axis=1)) if np.any(mask) else _stats(np.zeros(0)),
            "environment_eigvals": _group_summary(env_eig, mask),
            "physical_robot_eigvals": _group_summary(physical_eig, mask),
            "force_norm": _stats(force_norm[mask]) if np.any(mask) else _stats(np.zeros(0)),
            "label_neighbor_contact_ratio": _stats(np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float)[mask])
            if np.any(mask)
            else _stats(np.zeros(0)),
            "label_valid_sector_count": _stats(np.asarray(arrays["label_valid_sector_count"], dtype=float)[mask])
            if np.any(mask)
            else _stats(np.zeros(0)),
        }

    if residual.shape[1] >= 2:
        result["directionality_by_phase"] = {
            name: {
                "mean_abs_x_minus_y": float(np.mean(np.abs(residual[mask, 0] - residual[mask, 1]))) if np.any(mask) else None,
                "mean_x_minus_y": float(np.mean(residual[mask, 0] - residual[mask, 1])) if np.any(mask) else None,
                "sample_count": int(np.sum(mask)),
            }
            for name, mask in masks.items()
        }
    return result


def _episode_dataset_rows(arrays: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    contact = _contact_mask(arrays)
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    task_state = np.asarray(arrays["task_state"], dtype=float)
    physical_eig = _safe_eigvalsh(np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float))
    rows: list[dict[str, Any]] = []
    for episode, idx in _episode_indices(arrays).items():
        final_idx = int(idx[-1])
        lateral = float(np.linalg.norm(task_state[final_idx, :2]))
        final_depth = float(task_state[final_idx, 6])
        residual_norm = np.linalg.norm(residual[idx], axis=1)
        contact_idx = idx[contact[idx]]
        if contact_idx.size:
            contact_residual_norm = np.linalg.norm(residual[contact_idx], axis=1)
            onset_residual_norm = float(contact_residual_norm[0])
        else:
            contact_residual_norm = np.zeros(0, dtype=float)
            onset_residual_norm = None
        rows.append(
            {
                "episode_id": int(episode),
                "sample_count": int(idx.size),
                "final_depth": final_depth,
                "final_lateral_error_proxy": lateral,
                "proxy_success": bool(final_depth >= 0.0285 and lateral <= 0.0015),
                "max_force_norm": float(np.max(force_norm[idx])),
                "p95_force_norm": float(np.percentile(force_norm[idx], 95.0)),
                "contact_fraction": float(np.mean(contact[idx])),
                "mean_residual_norm": float(np.mean(residual_norm)),
                "max_residual_norm": float(np.max(residual_norm)),
                "mean_contact_residual_norm": float(np.mean(contact_residual_norm)) if contact_residual_norm.size else None,
                "onset_residual_norm": onset_residual_norm,
                "mean_physical_eig_min": float(np.mean(physical_eig[idx, 0])),
                "mean_physical_eig_max": float(np.mean(physical_eig[idx, 2])),
            }
        )
    return rows


def _summarize_groups(rows: list[Mapping[str, Any]], group_key: str, numeric_keys: tuple[str, ...]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key))].append(row)
    result: dict[str, Any] = {}
    for group, selected in groups.items():
        result[group] = {"count": len(selected)}
        for key in numeric_keys:
            values = [row.get(key) for row in selected if row.get(key) is not None]
            result[group][key] = _stats(np.asarray(values, dtype=float)) if values else _stats(np.zeros(0))
    return result


def analyze_dataset_outcome_proxy(
    dataset_name: str,
    path: Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    rows = _episode_dataset_rows(arrays)
    numeric_keys = (
        "final_depth",
        "final_lateral_error_proxy",
        "max_force_norm",
        "p95_force_norm",
        "contact_fraction",
        "mean_residual_norm",
        "max_residual_norm",
        "mean_contact_residual_norm",
        "onset_residual_norm",
        "mean_physical_eig_min",
        "mean_physical_eig_max",
    )
    values = {key: np.asarray([row[key] if row[key] is not None else np.nan for row in rows], dtype=float) for key in numeric_keys}
    proxy_success = np.asarray([row["proxy_success"] for row in rows], dtype=float)
    correlations = {
        key: {
            "pearson_with_final_depth": _pearson(values[key], values["final_depth"]),
            "spearman_with_final_depth": _spearman(values[key], values["final_depth"]),
            "pearson_with_max_force": _pearson(values[key], values["max_force_norm"]),
            "spearman_with_max_force": _spearman(values[key], values["max_force_norm"]),
            "pearson_with_proxy_success": _pearson(values[key], proxy_success),
        }
        for key in numeric_keys
    }
    return {
        "dataset": str(path),
        "scene": metadata.get("scene"),
        "evidence_type": "dataset_proxy_only",
        "proxy_success_rule": "final_depth >= 0.0285 and final_lateral_error_proxy <= 0.0015",
        "episode_count": len(rows),
        "proxy_success_count": int(np.sum(proxy_success > 0.5)),
        "proxy_failure_count": int(np.sum(proxy_success <= 0.5)),
        "groups_by_proxy_success": _summarize_groups(rows, "proxy_success", numeric_keys),
        "correlations": correlations,
        "top_force_episodes": sorted(rows, key=lambda row: float(row["max_force_norm"]), reverse=True)[:10],
        "episode_rows": rows,
    }


def _load_eval_rows(evaluation_dir: Path) -> list[dict[str, Any]]:
    path = evaluation_dir / "summary.jsonl"
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("baseline") == "residual_bc":
                rows.append(row)
    return rows


def _trace_action_stats(row: Mapping[str, Any]) -> dict[str, Any]:
    trace = row.get("full_trace") or []
    if not isinstance(trace, list) or not trace:
        return {
            "trace_sample_count": 0,
            "mean_deployed_residual_norm": None,
            "max_deployed_residual_norm": None,
            "p95_deployed_residual_jump": None,
            "max_deployed_residual_jump": None,
            "mean_deployed_residual_x_minus_y": None,
        }
    groups = []
    forces = []
    contacts = []
    depths = []
    for item in trace:
        if not isinstance(item, Mapping):
            continue
        group_delta = item.get("group_delta")
        if group_delta is not None:
            groups.append(np.asarray(group_delta, dtype=float).reshape(-1))
        forces.append(float(item.get("normal_force", 0.0)))
        contacts.append(bool(item.get("contact", False)))
        depths.append(float(item.get("depth", np.nan)))
    if not groups:
        group_array = np.zeros((0, 0), dtype=float)
        norms = np.zeros(0, dtype=float)
        jumps = np.zeros(0, dtype=float)
    else:
        width = max(group.size for group in groups)
        group_array = np.zeros((len(groups), width), dtype=float)
        for idx, group in enumerate(groups):
            group_array[idx, : group.size] = group
        norms = np.linalg.norm(group_array, axis=1)
        jumps = np.linalg.norm(np.diff(group_array, axis=0), axis=1) if group_array.shape[0] > 1 else np.zeros(0, dtype=float)

    force_metrics = compute_force_metrics(forces, contact_mask=contacts, dt=0.002, thresholds=ForceMetricThresholds())
    peak_step = force_metrics.get("raw_max_force_step")
    if peak_step is not None and group_array.size:
        peak_idx = min(max(int(peak_step), 0), group_array.shape[0] - 1)
        lo = max(0, peak_idx - 10)
        hi = min(group_array.shape[0], peak_idx + 11)
        around_peak_norm = float(np.mean(norms[lo:hi]))
    else:
        around_peak_norm = None

    depth_reached = resolve_depth_reached(row)
    depth_reached = bool(depth_reached) if depth_reached is not None else False
    raw_max = float(force_metrics.get("raw_max_force") or 0.0)
    high_steps = int(force_metrics.get("high_force_duration_steps") or 0)
    raw_to_p99 = force_metrics.get("raw_to_p99_ratio")
    raw_to_filtered = force_metrics.get("raw_to_filtered_ratio")
    spike_like = (
        raw_to_p99 is not None
        and raw_to_filtered is not None
        and float(raw_to_p99) >= 10.0
        and float(raw_to_filtered) >= 4.0
    )
    context = {
        "depth_reached": depth_reached,
        "low_force_success": depth_reached and raw_max <= ForceMetricThresholds().low_force_success_threshold,
        "final_depth": row.get("final_depth"),
        "depth_progress_around_peak": None,
        "contact_duration_steps": force_metrics.get("contact_sample_count"),
    }
    suspicious = (not depth_reached) or raw_max >= ForceMetricThresholds().catastrophic_force_threshold or high_steps > 0 or spike_like
    automatic_classification = classify_bad_case(force_metrics, context) if suspicious else "not_suspicious"
    return {
        "trace_sample_count": len(trace),
        "mean_deployed_residual_norm": float(np.mean(norms)) if norms.size else None,
        "max_deployed_residual_norm": float(np.max(norms)) if norms.size else None,
        "p95_deployed_residual_jump": float(np.percentile(jumps, 95.0)) if jumps.size else 0.0,
        "max_deployed_residual_jump": float(np.max(jumps)) if jumps.size else 0.0,
        "mean_deployed_residual_x_minus_y": float(np.mean(group_array[:, 0] - group_array[:, 1]))
        if group_array.shape[1] >= 2
        else None,
        "mean_deployed_residual_norm_around_peak": around_peak_norm,
        "force_metrics": force_metrics,
        "automatic_bad_case_classification": automatic_classification,
    }


def analyze_evaluation_outcomes(evaluation_dirs: tuple[Path, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "evidence_type": "deployed_policy_action_traces_not_ground_truth_labels",
        "note": (
            "Evaluation traces contain residual BC policy actions, not the original supervised labels. "
            "They are used only as outcome-linked supporting evidence."
        ),
        "runs": {},
    }
    all_episode_rows: list[dict[str, Any]] = []
    numeric_keys = (
        "raw_max_force",
        "contact_only_p95_force",
        "contact_only_p99_force",
        "filtered_max_force_short_window",
        "mean_deployed_residual_norm",
        "max_deployed_residual_norm",
        "p95_deployed_residual_jump",
        "max_deployed_residual_jump",
        "mean_deployed_residual_norm_around_peak",
    )
    for evaluation_dir in evaluation_dirs:
        rows = _load_eval_rows(evaluation_dir)
        run_rows: list[dict[str, Any]] = []
        for row in rows:
            action_stats = _trace_action_stats(row)
            metrics = action_stats.pop("force_metrics")
            resolved_depth_reached = resolve_depth_reached(row)
            depth_reached = bool(resolved_depth_reached) if resolved_depth_reached is not None else False
            episode_row = {
                "evaluation_dir": str(evaluation_dir),
                "scene": evaluation_dir.name.split("_")[0],
                "episode_id": int(row.get("episode_id", -1)),
                "depth_reached": depth_reached,
                "low_force_success": depth_reached and (metrics.get("raw_max_force") or 0.0) <= ForceMetricThresholds().low_force_success_threshold,
                "final_depth": row.get("final_depth"),
                "final_lateral_error": row.get("final_lateral_error"),
                "max_normal_force_summary": row.get("max_normal_force"),
                **{key: metrics.get(key) for key in metrics},
                **action_stats,
            }
            run_rows.append(episode_row)
            all_episode_rows.append(episode_row)
        scene_success = np.asarray([row["depth_reached"] for row in run_rows], dtype=bool)
        result["runs"][str(evaluation_dir)] = {
            "residual_bc_episode_count": len(run_rows),
            "depth_reached_count": int(np.sum(scene_success)),
            "failure_count": int(np.sum(~scene_success)),
            "low_force_success_count": int(np.sum([row["low_force_success"] for row in run_rows])),
            "group_summaries": {
                "depth_reached": _summarize_groups(run_rows, "depth_reached", numeric_keys),
                "low_force_success": _summarize_groups(run_rows, "low_force_success", numeric_keys),
                "bad_case_classification": _summarize_groups(run_rows, "automatic_bad_case_classification", numeric_keys),
            },
            "bad_case_classification_counts": {
                key: int(sum(1 for row in run_rows if row.get("automatic_bad_case_classification") == key))
                for key in sorted({str(row.get("automatic_bad_case_classification")) for row in run_rows})
            },
            "top_force_episodes": sorted(run_rows, key=lambda row: float(row.get("raw_max_force") or 0.0), reverse=True)[:10],
        }
    if all_episode_rows:
        values = {
            key: np.asarray([row.get(key) if row.get(key) is not None else np.nan for row in all_episode_rows], dtype=float)
            for key in numeric_keys
        }
        depth_reached = np.asarray([row["depth_reached"] for row in all_episode_rows], dtype=float)
        raw_force = np.asarray([row.get("raw_max_force") if row.get("raw_max_force") is not None else np.nan for row in all_episode_rows], dtype=float)
        result["all_runs_correlation"] = {
            key: {
                "pearson_with_depth_reached": _pearson(values[key], depth_reached),
                "pearson_with_raw_max_force": _pearson(values[key], raw_force),
                "spearman_with_raw_max_force": _spearman(values[key], raw_force),
            }
            for key in numeric_keys
        }
    result["episode_rows"] = all_episode_rows
    return result


def _write_episode_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys() if key not in {"force_metrics"}})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _json_ready(row.get(field)) for field in fields})


def _write_plots(output_dir: Path, dataset_payloads: Mapping[str, tuple[Mapping[str, np.ndarray], Mapping[str, Any]]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / "matplotlib-cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output_dir / "matplotlib-cache"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for name, (arrays, _metadata) in dataset_payloads.items():
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        ax.hist(np.linalg.norm(residual, axis=1), bins=40, alpha=0.45, label=name, density=True)
    ax.set_xlabel("Residual group target norm")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "residual_norm_histograms.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for name, (arrays, _metadata) in dataset_payloads.items():
        jumps: list[float] = []
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        for idx in _episode_indices(arrays).values():
            if idx.size > 1:
                jumps.extend(np.linalg.norm(np.diff(residual[idx], axis=0), axis=1).tolist())
        ax.hist(jumps, bins=50, alpha=0.45, label=name, density=True)
    ax.set_xlabel("Adjacent-sample residual jump norm")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "residual_derivative_histograms.png", dpi=180)
    plt.close(fig)

    phase_labels = ("non_contact", "pre_contact_window", "contact_onset_window", "contact", "deep_insertion_ge_15mm")
    for name, (arrays, _metadata) in dataset_payloads.items():
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        contact = _contact_mask(arrays)
        task_state = np.asarray(arrays["task_state"], dtype=float)
        pre = np.zeros(residual.shape[0], dtype=bool)
        onset = np.zeros(residual.shape[0], dtype=bool)
        for idx in _episode_indices(arrays).values():
            local_contact = np.flatnonzero(contact[idx])
            if local_contact.size:
                first = int(local_contact[0])
                pre[idx[max(0, first - 3) : first]] = True
                onset[idx[first : min(idx.size, first + 3)]] = True
        masks = {
            "non_contact": ~contact,
            "pre_contact_window": pre,
            "contact_onset_window": onset,
            "contact": contact,
            "deep_insertion_ge_15mm": task_state[:, 6] >= 0.015,
        }
        values = [float(np.mean(np.linalg.norm(residual[mask], axis=1))) if np.any(mask) else 0.0 for mask in masks.values()]
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        ax.bar(range(len(phase_labels)), values)
        ax.set_xticks(range(len(phase_labels)), phase_labels, rotation=25, ha="right")
        ax.set_ylabel("Mean residual target norm")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{name}_contact_phase_residual_norm.png", dpi=180)
        plt.close(fig)

    circle = dataset_payloads.get("circle")
    if circle is not None:
        arrays, _metadata = circle
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
        contact = _contact_mask(arrays)
        timestamp = np.asarray(arrays["timestamp"], dtype=float)
        episode_scores = []
        for episode, idx in _episode_indices(arrays).items():
            episode_scores.append((float(np.max(force_norm[idx])), episode, idx))
        for _score, episode, idx in sorted(episode_scores, reverse=True)[:2]:
            fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.0), sharex=True)
            t = timestamp[idx] - timestamp[idx][0]
            axes[0].plot(t, np.linalg.norm(residual[idx], axis=1))
            axes[0].set_ylabel("Residual norm")
            axes[1].plot(t, force_norm[idx])
            axes[1].set_ylabel("Force norm")
            axes[2].plot(t, contact[idx].astype(float))
            axes[2].set_ylabel("Contact")
            axes[2].set_xlabel("Episode time (s)")
            for axis in axes:
                axis.grid(True, alpha=0.25)
            fig.suptitle(f"circle dataset episode {episode}")
            fig.tight_layout()
            fig.savefig(plot_dir / f"circle_label_timeseries_episode_{episode}.png", dpi=180)
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for name in ("polygon", "star"):
        payload = dataset_payloads.get(name)
        if payload is None:
            continue
        arrays, _metadata = payload
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        if residual.shape[1] >= 2:
            ax.scatter(residual[:, 0], residual[:, 1], s=4, alpha=0.2, label=name)
    ax.set_xlabel("Residual dim 0")
    ax.set_ylabel("Residual dim 1")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "polygon_star_xy_residual_scatter.png", dpi=180)
    plt.close(fig)


def run_analysis(
    *,
    datasets: tuple[Path, ...],
    evaluation_dirs: tuple[Path, ...],
    output_dir: Path,
    notes_inventory: Path | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_payloads: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    inventory_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    distribution_summary: dict[str, Any] = {"datasets": {}}
    outlier_summary: dict[str, Any] = {"datasets": {}}
    smoothness_summary: dict[str, Any] = {"datasets": {}}
    contact_phase_summary: dict[str, Any] = {"datasets": {}}
    dataset_proxy_summary: dict[str, Any] = {"datasets": {}}

    for path in datasets:
        arrays, metadata = _load_npz(path)
        scene = str(metadata.get("scene", path.stem))
        dataset_payloads[scene] = (arrays, metadata)
        inventory_rows.append(_dataset_inventory_row(path, arrays, metadata))
        rows, summary = analyze_distributions(scene, path, arrays, metadata)
        distribution_rows.extend(rows)
        distribution_summary["datasets"][scene] = summary
        outlier_summary["datasets"][scene] = analyze_outliers(scene, path, arrays, metadata)
        smoothness_summary["datasets"][scene] = analyze_smoothness(scene, path, arrays, metadata)
        contact_phase_summary["datasets"][scene] = analyze_contact_phases(scene, path, arrays, metadata)
        dataset_proxy_summary["datasets"][scene] = analyze_dataset_outcome_proxy(scene, path, arrays, metadata)

    evaluation_summary = analyze_evaluation_outcomes(evaluation_dirs)
    outcome_summary = {
        "dataset_proxy": dataset_proxy_summary,
        "evaluation_deployed_policy_action_traces": evaluation_summary,
        "evidence_limitations": [
            "Residual BC datasets do not store true rollout success labels for the label-generation rollouts.",
            "Dataset proxy success is inferred from final task_state depth and lateral error.",
            "Pareto evaluation traces contain deployed policy actions, not ground-truth supervised labels.",
            "No new rollout was run for this validation.",
        ],
    }

    inventory = {
        "generated_by": str(Path(__file__).relative_to(ROOT)),
        "output_dir": str(output_dir),
        "datasets": inventory_rows,
        "evaluation_dirs": [
            {"path": str(path), "exists": path.exists(), "summary_jsonl_exists": (path / "summary.jsonl").exists()}
            for path in evaluation_dirs
        ],
        "generated_artifacts": [
            str(output_dir / "dataset_inventory.json"),
            str(output_dir / "label_distribution_summary.json"),
            str(output_dir / "label_distribution.csv"),
            str(output_dir / "label_outlier_report.json"),
            str(output_dir / "label_smoothness_summary.json"),
            str(output_dir / "label_contact_phase_summary.json"),
            str(output_dir / "label_outcome_correlation_summary.json"),
            str(output_dir / "dataset_episode_proxy_summary.csv"),
            str(output_dir / "evaluation_deployed_action_outcomes.csv"),
            str(output_dir / "plots"),
        ],
        "scope_guard": {
            "new_dataset_generated": False,
            "policy_training_run": False,
            "evaluation_rollout_run": False,
            "track_b_work_done": False,
            "reward_or_controller_or_contact_changed": False,
            "camera_or_sim2real_work_done": False,
        },
    }

    _write_json(output_dir / "dataset_inventory.json", inventory)
    _write_json(output_dir / "label_distribution_summary.json", distribution_summary)
    _write_distribution_csv(output_dir / "label_distribution.csv", distribution_rows)
    _write_json(output_dir / "label_outlier_report.json", outlier_summary)
    _write_json(output_dir / "label_smoothness_summary.json", smoothness_summary)
    _write_json(output_dir / "label_contact_phase_summary.json", contact_phase_summary)
    _write_json(output_dir / "label_outcome_correlation_summary.json", outcome_summary)
    proxy_rows = [
        {"scene": scene, **row}
        for scene, summary in dataset_proxy_summary["datasets"].items()
        for row in summary["episode_rows"]
    ]
    _write_episode_csv(output_dir / "dataset_episode_proxy_summary.csv", proxy_rows)
    _write_episode_csv(output_dir / "evaluation_deployed_action_outcomes.csv", evaluation_summary.get("episode_rows", []))
    _write_plots(output_dir, dataset_payloads)

    if notes_inventory is not None:
        _write_json(notes_inventory, inventory)

    return inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Track A residual BC stiffness-label datasets.")
    parser.add_argument("--datasets", type=Path, nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--evaluation-dirs", type=Path, nargs="*", default=list(DEFAULT_EVALUATION_DIRS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--notes-inventory", type=Path, default=DEFAULT_NOTES_INVENTORY)
    parser.add_argument("--no-notes-inventory", action="store_true")
    args = parser.parse_args(argv)

    inventory = run_analysis(
        datasets=tuple(args.datasets),
        evaluation_dirs=tuple(args.evaluation_dirs),
        output_dir=args.output_dir,
        notes_inventory=None if args.no_notes_inventory else args.notes_inventory,
    )
    print(json.dumps(_json_ready(inventory), indent=2, sort_keys=True))
    print(f"wrote: {args.output_dir}")
    if not args.no_notes_inventory:
        print(f"wrote: {args.notes_inventory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
