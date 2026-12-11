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

from stiffness_copilot_mujoco.analysis.track_a_labels import load_scene_records, write_json  # noqa: E402
from stiffness_copilot_mujoco.learning.stiffness_labels import matrix_to_cholesky_params  # noqa: E402


EXPECTED_ACTIVE_SCENES = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "k_robot_norm_center_bias_v1"
NON_CONTACT_THRESHOLD = 1.0
WEAK_CONTACT_THRESHOLD = 10.0
HIGH_FORCE_FLOOR = 50.0
NEAR_ZERO_THRESHOLD = 0.02
SATURATION_THRESHOLD = 0.34
NORM_HIGH_THRESHOLD_1 = 0.5
NORM_HIGH_THRESHOLD_2 = 0.8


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
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _safe_flat(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=float).reshape(-1)
    return flat[np.isfinite(flat)]


def _stats(values: np.ndarray) -> dict[str, Any]:
    flat = _safe_flat(values)
    if flat.size == 0:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(flat.size),
        "min": float(np.min(flat)),
        "p05": float(np.percentile(flat, 5.0)),
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "p95": float(np.percentile(flat, 95.0)),
        "max": float(np.max(flat)),
    }


def _fractions(values: np.ndarray, *, near_zero_threshold: float | None = None, saturation_threshold: float | None = None) -> dict[str, Any]:
    flat = _safe_flat(values)
    if flat.size == 0:
        return {
            "positive_fraction": None,
            "negative_fraction": None,
            "near_zero_fraction": None,
            "saturation_fraction": None,
        }
    result = {
        "positive_fraction": float(np.mean(flat > 0.0)),
        "negative_fraction": float(np.mean(flat < 0.0)),
        "near_zero_fraction": None,
        "saturation_fraction": None,
    }
    if near_zero_threshold is not None:
        result["near_zero_fraction"] = float(np.mean(np.abs(flat) <= near_zero_threshold))
    if saturation_threshold is not None:
        result["saturation_fraction"] = float(np.mean(np.abs(flat) >= saturation_threshold))
    return result


def _bounded_score_fractions(values: np.ndarray) -> dict[str, Any]:
    flat = _safe_flat(values)
    if flat.size == 0:
        return {
            "fraction_gt_0_5": None,
            "fraction_gt_0_8": None,
            "fraction_lt_0_5": None,
        }
    return {
        "fraction_gt_0_5": float(np.mean(flat > NORM_HIGH_THRESHOLD_1)),
        "fraction_gt_0_8": float(np.mean(flat > NORM_HIGH_THRESHOLD_2)),
        "fraction_lt_0_5": float(np.mean(flat < NORM_HIGH_THRESHOLD_1)),
    }


def _component_summary(values: np.ndarray, *, kind: str) -> dict[str, Any]:
    summary = _stats(values)
    flat = _safe_flat(values)
    if kind == "bounded_01":
        summary.update(_bounded_score_fractions(flat))
        summary.update(
            {
                "positive_fraction": float(np.mean(flat > 0.0)) if flat.size else None,
                "negative_fraction": float(np.mean(flat < 0.0)) if flat.size else None,
                "near_zero_fraction": float(np.mean(np.abs(flat) <= NEAR_ZERO_THRESHOLD)) if flat.size else None,
                "saturation_fraction": float(np.mean(flat >= 0.99)) if flat.size else None,
            }
        )
    else:
        summary.update(_fractions(flat, near_zero_threshold=NEAR_ZERO_THRESHOLD, saturation_threshold=SATURATION_THRESHOLD))
        summary.update(
            {
                "fraction_gt_0_5": None,
                "fraction_gt_0_8": None,
                "fraction_lt_0_5": None,
            }
        )
    return summary


def _scene_condition_mask(force_norm: np.ndarray, *, high_force_threshold: float) -> dict[str, np.ndarray]:
    return {
        "non_contact": force_norm < NON_CONTACT_THRESHOLD,
        "weak_contact": (force_norm >= NON_CONTACT_THRESHOLD) & (force_norm < WEAK_CONTACT_THRESHOLD),
        "contact": force_norm >= WEAK_CONTACT_THRESHOLD,
        "high_force": force_norm >= high_force_threshold,
    }


def _scene_contact_group(scene: str, arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    contact_mask = force_norm >= WEAK_CONTACT_THRESHOLD
    high_force_threshold = max(float(np.percentile(force_norm[np.isfinite(force_norm)], 90.0)) if force_norm.size else HIGH_FORCE_FLOOR, HIGH_FORCE_FLOOR)
    return force_norm, contact_mask, high_force_threshold, np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5, np.asarray(arrays["episode_id"], dtype=int)


def _active_component_name(scene: str, component: str) -> str:
    if scene == "circle":
        return "k_lat_norm" if component == "lateral" else component
    return component


def _active_lateral_score(scene: str, matrices: np.ndarray) -> np.ndarray:
    diag = np.diagonal(matrices, axis1=1, axis2=2)
    if scene == "circle":
        return 0.5 * (diag[:, 0] + diag[:, 1])
    if scene in {"polygon_circle_logic_v1", "star_circle_logic_v1"}:
        return 0.5 * (diag[:, 0] + diag[:, 1])
    raise ValueError(scene)


def _episode_table_rows(scene: str, arrays: dict[str, np.ndarray], episodes_csv: Path) -> list[dict[str, Any]]:
    episode_meta: dict[int, dict[str, Any]] = {}
    if episodes_csv.exists():
        with episodes_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                episode_meta[int(row["episode_id"])] = row

    episode_ids = np.asarray(arrays["episode_id"], dtype=int)
    timestamps = np.asarray(arrays.get("timestamp"), dtype=float) if "timestamp" in arrays else None
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    physical = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    k_robot_norm_lateral = _active_lateral_score(scene, np.asarray(arrays["stiffness_matrix_target"], dtype=float))
    physical_lateral = _active_lateral_score(scene, physical)

    rows: list[dict[str, Any]] = []
    for episode_id in np.unique(episode_ids):
        idx = np.flatnonzero(episode_ids == episode_id)
        row_meta = episode_meta.get(int(episode_id), {})
        episode_contact = contact_mask[idx]
        rows.append(
            {
                "scene": scene,
                "episode_id": int(episode_id),
                "family": row_meta.get("trajectory_family", row_meta.get("family", "")),
                "success": row_meta.get("success", ""),
                "sample_count": int(idx.size),
                "contact_fraction": float(np.mean(episode_contact)) if idx.size else None,
                "mean_k_robot_norm_lateral": float(np.mean(k_robot_norm_lateral[idx])) if idx.size else None,
                "mean_residual": float(np.mean(residual[idx])) if idx.size else None,
                "mean_physical_lateral_stiffness": float(np.mean(physical_lateral[idx])) if idx.size else None,
                "max_contact_force": float(np.max(force_norm[idx])) if idx.size else None,
                "contact_count": int(np.sum(episode_contact)),
                "contact_onset_step": row_meta.get("contact_onset_step", ""),
                "sample_start": row_meta.get("sample_start", ""),
                "sample_stop": row_meta.get("sample_stop", ""),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _json_ready(row.get(field)) for field in fieldnames})


def _normalization_audit_row(scene: str, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> dict[str, Any]:
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    raw_robot = np.asarray(arrays["raw_robot_stiffness_matrix"], dtype=float)
    norm_robot = np.asarray(arrays["stiffness_matrix_target"], dtype=float)
    env_robot = np.asarray(arrays["environment_stiffness_matrix"], dtype=float)
    normalization_mask = np.asarray(arrays["label_normalization_mask"], dtype=float) > 0.5
    contact_mask = force_norm >= WEAK_CONTACT_THRESHOLD
    non_contact_mask = force_norm < NON_CONTACT_THRESHOLD
    weak_contact_mask = (force_norm >= NON_CONTACT_THRESHOLD) & (force_norm < WEAK_CONTACT_THRESHOLD)
    high_force_threshold = max(float(np.percentile(force_norm[np.isfinite(force_norm)], 90.0)) if force_norm.size else HIGH_FORCE_FLOOR, HIGH_FORCE_FLOOR)
    high_force_mask = force_norm >= high_force_threshold

    raw_eig = np.linalg.eigvalsh(raw_robot)
    norm_eig = np.linalg.eigvalsh(norm_robot)
    env_eig = np.linalg.eigvalsh(env_robot)

    label_neighbor_contact_ratio = np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float)
    label_valid_sector_count = np.asarray(arrays["label_valid_sector_count"], dtype=float)
    label_normalization_mask = np.asarray(arrays["label_normalization_mask"], dtype=float)

    return {
        "scene": scene,
        "normalize_percentiles_used": [5.0, 95.0],
        "min_normalization_contact_ratio": metadata.get("min_normalization_contact_ratio", 0.2),
        "min_normalization_valid_sectors": metadata.get("min_normalization_valid_sectors", 2),
        "label_normalization_mask_size": int(label_normalization_mask.size),
        "label_normalization_mask_true_count": int(np.sum(label_normalization_mask > 0.5)),
        "label_normalization_mask_fraction": float(np.mean(label_normalization_mask > 0.5)) if label_normalization_mask.size else None,
        "label_neighbor_contact_ratio_stats": _stats(label_neighbor_contact_ratio),
        "label_valid_sector_count_stats": _stats(label_valid_sector_count),
        "raw_robot_eig_stats": _stats(raw_eig),
        "normalized_robot_eig_stats": _stats(norm_eig),
        "environment_eig_stats": _stats(env_eig),
        "mask_fraction_by_condition": {
            "non_contact": float(np.mean(normalization_mask[non_contact_mask])) if np.any(non_contact_mask) else None,
            "weak_contact": float(np.mean(normalization_mask[weak_contact_mask])) if np.any(weak_contact_mask) else None,
            "contact": float(np.mean(normalization_mask[contact_mask])) if np.any(contact_mask) else None,
            "high_force": float(np.mean(normalization_mask[high_force_mask])) if np.any(high_force_mask) else None,
        },
        "condition_sample_counts": {
            "non_contact": int(np.sum(non_contact_mask)),
            "weak_contact": int(np.sum(weak_contact_mask)),
            "contact": int(np.sum(contact_mask)),
            "high_force": int(np.sum(high_force_mask)),
        },
        "condition_eig_summary": {
            "raw_robot": {
                "non_contact": _stats(raw_eig[non_contact_mask]),
                "weak_contact": _stats(raw_eig[weak_contact_mask]),
                "contact": _stats(raw_eig[contact_mask]),
                "high_force": _stats(raw_eig[high_force_mask]),
            },
            "normalized_robot": {
                "non_contact": _stats(norm_eig[non_contact_mask]),
                "weak_contact": _stats(norm_eig[weak_contact_mask]),
                "contact": _stats(norm_eig[contact_mask]),
                "high_force": _stats(norm_eig[high_force_mask]),
            },
        },
        "included_in_percentile_normalization": {
            "non_contact_any_mask_true": bool(np.any(normalization_mask[non_contact_mask])) if np.any(non_contact_mask) else False,
            "weak_contact_any_mask_true": bool(np.any(normalization_mask[weak_contact_mask])) if np.any(weak_contact_mask) else False,
            "contact_any_mask_true": bool(np.any(normalization_mask[contact_mask])) if np.any(contact_mask) else False,
            "high_force_any_mask_true": bool(np.any(normalization_mask[high_force_mask])) if np.any(high_force_mask) else False,
        },
        "bias_readouts": {
            "non_contact_normalized_robot_mean": float(np.mean(norm_eig[non_contact_mask])) if np.any(non_contact_mask) else None,
            "weak_contact_normalized_robot_mean": float(np.mean(norm_eig[weak_contact_mask])) if np.any(weak_contact_mask) else None,
            "contact_normalized_robot_mean": float(np.mean(norm_eig[contact_mask])) if np.any(contact_mask) else None,
            "high_force_normalized_robot_mean": float(np.mean(norm_eig[high_force_mask])) if np.any(high_force_mask) else None,
            "non_contact_raw_robot_mean": float(np.mean(raw_eig[non_contact_mask])) if np.any(non_contact_mask) else None,
            "weak_contact_raw_robot_mean": float(np.mean(raw_eig[weak_contact_mask])) if np.any(weak_contact_mask) else None,
            "contact_raw_robot_mean": float(np.mean(raw_eig[contact_mask])) if np.any(contact_mask) else None,
            "high_force_raw_robot_mean": float(np.mean(raw_eig[high_force_mask])) if np.any(high_force_mask) else None,
        },
        "force_thresholds": {
            "non_contact_lt": NON_CONTACT_THRESHOLD,
            "weak_contact_low": NON_CONTACT_THRESHOLD,
            "weak_contact_high": WEAK_CONTACT_THRESHOLD,
            "contact_ge": WEAK_CONTACT_THRESHOLD,
            "high_force_ge": high_force_threshold,
        },
        "diagnosis_hint": "If non-contact or weak-contact normalized robot stiffness is mostly > 0.5, the center bias is upstream of residual projection.",
    }


def _scene_rows(scene: str, arrays: dict[str, np.ndarray], metadata: dict[str, Any], episodes_csv: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    norm_robot = np.asarray(arrays["stiffness_matrix_target"], dtype=float)
    physical = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5
    high_force_threshold = max(float(np.percentile(force_norm[np.isfinite(force_norm)], 90.0)) if force_norm.size else HIGH_FORCE_FLOOR, HIGH_FORCE_FLOOR)
    condition_masks = _scene_condition_mask(force_norm, high_force_threshold=high_force_threshold)
    active_lateral = _active_lateral_score(scene, norm_robot)
    physical_lateral = _active_lateral_score(scene, physical)
    residual_flat = _safe_flat(residual)
    residual_sample_mean = np.mean(residual, axis=1) if residual.ndim == 2 else residual_flat

    residual_rows: list[dict[str, Any]] = []
    residual_rows.append(
        {
            "scene": scene,
            "component": "flattened",
            "kind": "signed_centered_residual",
            **_stats(residual_flat),
            **_fractions(residual_flat, near_zero_threshold=NEAR_ZERO_THRESHOLD, saturation_threshold=SATURATION_THRESHOLD),
        }
    )
    for dim in range(residual.shape[1]):
        comp = residual[:, dim]
        residual_rows.append(
            {
                "scene": scene,
                "component": f"dim_{dim}",
                "kind": "signed_centered_residual",
                **_stats(comp),
                **_fractions(comp, near_zero_threshold=NEAR_ZERO_THRESHOLD, saturation_threshold=SATURATION_THRESHOLD),
            }
        )

    norm_rows: list[dict[str, Any]] = []
    if scene == "circle":
        norm_rows.append(
            {
                "scene": scene,
                "component": "k_lat_norm",
                "kind": "bounded_01",
                **_component_summary(active_lateral, kind="bounded_01"),
            }
        )
    elif scene == "polygon_circle_logic_v1":
        diag = np.diagonal(norm_robot, axis1=1, axis2=2)
        norm_rows.extend(
            [
                {
                    "scene": scene,
                    "component": "K_robot_norm_xx",
                    "kind": "bounded_01",
                    **_component_summary(diag[:, 0], kind="bounded_01"),
                },
                {
                    "scene": scene,
                    "component": "K_robot_norm_yy",
                    "kind": "bounded_01",
                    **_component_summary(diag[:, 1], kind="bounded_01"),
                },
            ]
        )
    elif scene == "star_circle_logic_v1":
        diag = np.diagonal(norm_robot, axis1=1, axis2=2)
        cholesky = np.stack([matrix_to_cholesky_params(item) for item in norm_robot], axis=0)
        norm_rows.extend(
            [
                {
                    "scene": scene,
                    "component": "K_robot_norm_xx",
                    "kind": "bounded_01",
                    **_component_summary(diag[:, 0], kind="bounded_01"),
                },
                {
                    "scene": scene,
                    "component": "K_robot_norm_yy",
                    "kind": "bounded_01",
                    **_component_summary(diag[:, 1], kind="bounded_01"),
                },
                {
                    "scene": scene,
                    "component": "l21_cholesky_param",
                    "kind": "signed_centered",
                    **_component_summary(cholesky[:, 3], kind="signed_centered"),
                },
            ]
        )
    else:
        diag = np.diagonal(norm_robot, axis1=1, axis2=2)
        norm_rows.append(
            {
                "scene": scene,
                "component": "K_robot_norm_diag_mean",
                "kind": "bounded_01",
                **_component_summary(0.5 * (diag[:, 0] + diag[:, 1]), kind="bounded_01"),
            }
        )

    contact_rows: list[dict[str, Any]] = []
    for condition, mask in condition_masks.items():
        if scene == "circle":
            active_norm = active_lateral
            physical_active = physical_lateral
        else:
            diag_norm = np.diagonal(norm_robot, axis1=1, axis2=2)
            active_norm = 0.5 * (diag_norm[:, 0] + diag_norm[:, 1])
            physical_active = physical_lateral
        contact_rows.append(
            {
                "scene": scene,
                "condition": condition,
                "threshold_low": float("nan") if condition == "high_force" else (0.0 if condition == "non_contact" else (NON_CONTACT_THRESHOLD if condition == "weak_contact" else WEAK_CONTACT_THRESHOLD)),
                "threshold_high": float("nan")
                if condition in {"contact", "high_force", "non_contact"}
                else WEAK_CONTACT_THRESHOLD,
                "count": int(np.sum(mask)),
                "contact_fraction": float(np.mean(mask)) if mask.size else None,
                "k_robot_norm_active_mean": float(np.mean(active_norm[mask])) if np.any(mask) else None,
                "k_robot_norm_active_median": float(np.median(active_norm[mask])) if np.any(mask) else None,
                "residual_mean": float(np.mean(residual[mask])) if np.any(mask) else None,
                "residual_median": float(np.median(residual[mask])) if np.any(mask) else None,
                "physical_lateral_mean": float(np.mean(physical_active[mask])) if np.any(mask) else None,
                "physical_lateral_median": float(np.median(physical_active[mask])) if np.any(mask) else None,
                "force_mean": float(np.mean(force_norm[mask])) if np.any(mask) else None,
                "force_median": float(np.median(force_norm[mask])) if np.any(mask) else None,
                "label_projection": metadata.get("label_projection"),
                "contact_gate_applied": metadata.get("contact_gate_applied"),
                "contact_gate_mean": metadata.get("contact_gate_mean"),
                "contact_gate_zero_fraction": metadata.get("contact_gate_zero_fraction"),
                "contact_gate_one_fraction": metadata.get("contact_gate_one_fraction"),
            }
        )

    episode_rows = _episode_table_rows(scene, arrays, episodes_csv)

    scene_summary = {
        "scene": scene,
        "label_projection": metadata.get("label_projection"),
        "sample_count": int(residual.shape[0]),
        "episode_count": int(len(np.unique(np.asarray(arrays["episode_id"], dtype=int)))),
        "residual_dim": int(residual.shape[1]),
        "contact_fraction": float(np.mean(contact_mask)) if contact_mask.size else None,
        "positive_residual_fraction": float(np.mean(residual_flat > 0.0)) if residual_flat.size else None,
        "negative_residual_fraction": float(np.mean(residual_flat < 0.0)) if residual_flat.size else None,
        "near_zero_fraction": float(np.mean(np.abs(residual_flat) <= NEAR_ZERO_THRESHOLD)) if residual_flat.size else None,
        "saturation_fraction": float(np.mean(np.abs(residual_flat) >= SATURATION_THRESHOLD)) if residual_flat.size else None,
        "residual_min": float(np.min(residual_flat)) if residual_flat.size else None,
        "residual_p05": float(np.percentile(residual_flat, 5.0)) if residual_flat.size else None,
        "residual_mean": float(np.mean(residual_flat)) if residual_flat.size else None,
        "residual_median": float(np.median(residual_flat)) if residual_flat.size else None,
        "residual_p95": float(np.percentile(residual_flat, 95.0)) if residual_flat.size else None,
        "residual_max": float(np.max(residual_flat)) if residual_flat.size else None,
        "k_robot_norm_active_mean": float(np.mean(active_lateral)) if active_lateral.size else None,
        "k_robot_norm_active_median": float(np.median(active_lateral)) if active_lateral.size else None,
        "k_robot_norm_fraction_gt_0_5": float(np.mean(active_lateral > 0.5)) if active_lateral.size else None,
        "k_robot_norm_fraction_gt_0_8": float(np.mean(active_lateral > 0.8)) if active_lateral.size else None,
        "k_robot_norm_fraction_lt_0_5": float(np.mean(active_lateral < 0.5)) if active_lateral.size else None,
        "non_contact_k_robot_norm_mean": float(np.mean(active_lateral[condition_masks["non_contact"]])) if np.any(condition_masks["non_contact"]) else None,
        "non_contact_k_robot_norm_median": float(np.median(active_lateral[condition_masks["non_contact"]])) if np.any(condition_masks["non_contact"]) else None,
        "contact_k_robot_norm_mean": float(np.mean(active_lateral[condition_masks["contact"]])) if np.any(condition_masks["contact"]) else None,
        "contact_k_robot_norm_median": float(np.median(active_lateral[condition_masks["contact"]])) if np.any(condition_masks["contact"]) else None,
        "physical_lateral_mean": float(np.mean(physical_lateral)) if physical_lateral.size else None,
        "physical_lateral_median": float(np.median(physical_lateral)) if physical_lateral.size else None,
        "non_contact_residual_mean": float(np.mean(residual_sample_mean[~contact_mask])) if np.any(~contact_mask) else None,
        "contact_residual_mean": float(np.mean(residual_sample_mean[contact_mask])) if np.any(contact_mask) else None,
        "contact_gate_applied": metadata.get("contact_gate_applied"),
        "contact_gate_low": metadata.get("contact_gate_low"),
        "contact_gate_high": metadata.get("contact_gate_high"),
        "neutral_contact_threshold": metadata.get("neutral_contact_threshold"),
        "min_calibration_samples": metadata.get("min_calibration_samples"),
        "contact_gate_mean": metadata.get("contact_gate_mean"),
        "contact_gate_zero_fraction": metadata.get("contact_gate_zero_fraction"),
        "contact_gate_one_fraction": metadata.get("contact_gate_one_fraction"),
        "neutral_center_source": metadata.get("neutral_center_source"),
        "neutral_center_values": metadata.get("neutral_center_values"),
        "neutral_mask_count": metadata.get("neutral_mask_count"),
        "robust_scale_source": metadata.get("robust_scale_source"),
        "robust_scale_values": metadata.get("robust_scale_values"),
        "scale_mask_count": metadata.get("scale_mask_count"),
        "free_space_residual_policy": metadata.get("free_space_residual_policy"),
        "residual_group_target_neutral": metadata.get("residual_group_target_neutral"),
        "selected_score_names": metadata.get("selected_score_names"),
        "selected_K_norm_range": metadata.get("selected_K_norm_range"),
        "selected_K_norm_neutral": metadata.get("selected_K_norm_neutral"),
        "high_force_threshold": high_force_threshold,
        "max_contact_force": float(np.max(force_norm)) if force_norm.size else None,
        "diagnosis_hint": "If non-contact or weak-contact k_robot_norm_active_mean is already well above 0.5, the center bias is upstream of residual projection.",
    }

    if scene == "circle":
        scene_summary["active_component"] = "k_lat_norm"
    elif scene == "polygon_circle_logic_v1":
        scene_summary["active_component"] = "K_robot_norm_xx/K_robot_norm_yy"
    elif scene == "star_circle_logic_v1":
        scene_summary["active_component"] = "K_robot_norm_xx/K_robot_norm_yy (+ l21)"
    else:
        scene_summary["active_component"] = "unknown"

    return scene_summary, residual_rows, norm_rows, contact_rows, episode_rows


def _diagnosis_case(scene_rows: list[dict[str, Any]], normalization_rows: list[dict[str, Any]], normalization_audit: dict[str, Any]) -> dict[str, Any]:
    mapping_bug = False
    if scene_rows:
        mapping_bug = any(row.get("residual_min") is not None and row["residual_min"] < -0.05 for row in scene_rows) and any(
            row.get("physical_lateral_median") is not None and row["physical_lateral_median"] <= 600.0 for row in scene_rows
        )
    center_bias = any(
        row.get("k_robot_norm_active_mean") is not None and row["k_robot_norm_active_mean"] > 0.5
        for row in scene_rows
    )
    contact_free_bias = False
    for row in scene_rows:
        if row.get("non_contact_k_robot_norm_mean") is not None and row["non_contact_k_robot_norm_mean"] > 0.5:
            contact_free_bias = True
            break

    if mapping_bug:
        conclusion_case = "A"
        conclusion_text = "Residual-to-physical mapping still incorrectly treats residual_group_target as [0,1]."
        recommended_fix = "Inspect residual_to_physical reconstruction and anchor mapping around residual zero."
    elif contact_free_bias:
        conclusion_case = "C"
        conclusion_text = "K_robot_norm is especially high in non-contact / weak-contact samples, meaning free-space is being mapped to stiffening."
        recommended_fix = "Use free-space neutral-center calibration or tighten the normalization mask to contact-rich samples."
    elif center_bias:
        conclusion_case = "B"
        conclusion_text = "Residual mapping is correct, but K_robot_norm is mostly above 0.5, so residual labels are almost always positive."
        recommended_fix = "Calibrate the neutral center of K_robot_norm before changing the residual formula."
    else:
        conclusion_case = "D"
        conclusion_text = "Non-contact samples are near residual 0, while contact samples produce meaningful positive/negative residuals."
        recommended_fix = "No immediate label change is required; keep monitoring scene balance."

    return {
        "conclusion_case": conclusion_case,
        "conclusion_text": conclusion_text,
        "recommended_fix": recommended_fix,
        "scene_count": len(scene_rows),
        "scene_names": [row["scene"] for row in scene_rows],
        "normalization_mask_fraction": normalization_audit.get("label_normalization_mask_fraction"),
        "non_contact_normalized_robot_mean": normalization_audit.get("bias_readouts", {}).get("non_contact_normalized_robot_mean"),
        "weak_contact_normalized_robot_mean": normalization_audit.get("bias_readouts", {}).get("weak_contact_normalized_robot_mean"),
        "contact_normalized_robot_mean": normalization_audit.get("bias_readouts", {}).get("contact_normalized_robot_mean"),
        "high_force_normalized_robot_mean": normalization_audit.get("bias_readouts", {}).get("high_force_normalized_robot_mean"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose K_robot_norm center bias before changing residual labels.")
    parser.add_argument("--input-root", type=Path, required=True, help="Dataset root, scene root, or eligible_residual_bc.npz path.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    records = load_scene_records(args.input_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    scene_summary_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    norm_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    normalization_audits: dict[str, Any] = {}
    star_l21_rows: list[dict[str, Any]] = []

    for record in records:
        scene = record.name
        scene_summary, scene_residual_rows, scene_norm_rows, scene_contact_rows, scene_episode_rows = _scene_rows(
            scene,
            record.arrays,
            record.metadata,
            record.path.parent / "episodes.csv",
        )
        scene_summary.update(
            {
                "dataset_path": str(record.path),
                "renderer_mode": record.metadata.get("renderer_mode"),
                "fallback_used": bool(record.metadata.get("fallback_used", False)),
                "training_data_valid": record.metadata.get("training_data_valid"),
                "training_data_valid_reason": record.metadata.get("training_data_valid_reason"),
                "label_projection": record.metadata.get("label_projection"),
                "primary_supervision_target": record.metadata.get("primary_supervision_target"),
                "primary_target_space": record.metadata.get("primary_target_space"),
                "physical_stiffness_matrix_target_role": record.metadata.get("physical_stiffness_matrix_target_role"),
            }
        )
        scene_summary_rows.append(scene_summary)
        residual_rows.extend(scene_residual_rows)
        norm_rows.extend(scene_norm_rows)
        contact_rows.extend(scene_contact_rows)
        episode_rows.extend(scene_episode_rows)
        normalization_audits[scene] = _normalization_audit_row(scene, record.arrays, record.metadata)
        if scene == "star_circle_logic_v1":
            norm_robot = np.asarray(record.arrays["stiffness_matrix_target"], dtype=float)
            cholesky = np.stack([matrix_to_cholesky_params(item) for item in norm_robot], axis=0)
            residual = np.asarray(record.arrays["residual_group_target"], dtype=float)
            star_l21_rows.extend(
                [
                    {
                        "scene": scene,
                        "measure": "normalized_l21_cholesky_param",
                        **_component_summary(cholesky[:, 3], kind="signed_centered"),
                    },
                    {
                        "scene": scene,
                        "measure": "residual_l21_target",
                        **_component_summary(residual[:, 2], kind="signed_centered"),
                    },
                ]
            )

    normalization_audit = {
        "input_root": str(args.input_root),
        "records_found": len(records),
        "active_scenes_expected": list(EXPECTED_ACTIVE_SCENES),
        "active_scenes_present": [record.name for record in records],
        "active_scenes_missing": [scene for scene in EXPECTED_ACTIVE_SCENES if scene not in {record.name for record in records}],
        "scenes": normalization_audits,
    }
    diagnosis_summary = _diagnosis_case(scene_summary_rows, norm_rows, next(iter(normalization_audits.values()), {}))

    _write_csv(
        args.output_root / "scene_summary.csv",
        scene_summary_rows,
        [
            "scene",
            "dataset_path",
            "renderer_mode",
            "fallback_used",
            "training_data_valid",
            "training_data_valid_reason",
            "label_projection",
            "primary_supervision_target",
            "primary_target_space",
            "physical_stiffness_matrix_target_role",
            "sample_count",
            "episode_count",
            "residual_dim",
            "contact_fraction",
            "positive_residual_fraction",
            "negative_residual_fraction",
            "near_zero_fraction",
            "saturation_fraction",
            "residual_min",
            "residual_p05",
            "residual_mean",
            "residual_median",
            "residual_p95",
            "residual_max",
            "k_robot_norm_active_mean",
            "k_robot_norm_active_median",
            "k_robot_norm_fraction_gt_0_5",
            "k_robot_norm_fraction_gt_0_8",
            "k_robot_norm_fraction_lt_0_5",
            "non_contact_k_robot_norm_mean",
            "non_contact_k_robot_norm_median",
            "contact_k_robot_norm_mean",
            "contact_k_robot_norm_median",
            "physical_lateral_mean",
            "physical_lateral_median",
            "non_contact_residual_mean",
            "contact_residual_mean",
            "high_force_threshold",
            "max_contact_force",
            "active_component",
            "diagnosis_hint",
        ],
    )
    _write_csv(
        args.output_root / "residual_distribution.csv",
        residual_rows,
        ["scene", "component", "kind", "count", "min", "p05", "mean", "median", "p95", "max", "positive_fraction", "negative_fraction", "near_zero_fraction", "saturation_fraction", "fraction_gt_0_5", "fraction_gt_0_8", "fraction_lt_0_5"],
    )
    _write_csv(
        args.output_root / "k_robot_norm_distribution.csv",
        norm_rows,
        ["scene", "component", "kind", "count", "min", "p05", "mean", "median", "p95", "max", "positive_fraction", "negative_fraction", "near_zero_fraction", "saturation_fraction", "fraction_gt_0_5", "fraction_gt_0_8", "fraction_lt_0_5"],
    )
    _write_csv(
        args.output_root / "contact_conditioned_summary.csv",
        contact_rows,
        [
            "scene",
            "condition",
            "threshold_low",
            "threshold_high",
            "count",
            "contact_fraction",
            "k_robot_norm_active_mean",
            "k_robot_norm_active_median",
            "residual_mean",
            "residual_median",
            "physical_lateral_mean",
            "physical_lateral_median",
            "force_mean",
            "force_median",
        ],
    )
    _write_csv(
        args.output_root / "episode_summary.csv",
        episode_rows,
        [
            "scene",
            "episode_id",
            "family",
            "success",
            "sample_count",
            "contact_fraction",
            "mean_k_robot_norm_lateral",
            "mean_residual",
            "mean_physical_lateral_stiffness",
            "max_contact_force",
            "contact_count",
            "contact_onset_step",
            "sample_start",
            "sample_stop",
        ],
    )
    if star_l21_rows:
        _write_csv(
            args.output_root / "star_l21_center_bias_summary.csv",
            star_l21_rows,
            ["scene", "measure", "count", "min", "p05", "mean", "median", "p95", "max", "positive_fraction", "negative_fraction", "near_zero_fraction", "saturation_fraction", "fraction_gt_0_5", "fraction_gt_0_8", "fraction_lt_0_5"],
        )
    write_json(args.output_root / "normalization_audit.json", normalization_audit)
    write_json(args.output_root / "diagnosis_summary.json", diagnosis_summary)

    print(f"wrote: {args.output_root / 'scene_summary.csv'}")
    print(f"wrote: {args.output_root / 'residual_distribution.csv'}")
    print(f"wrote: {args.output_root / 'k_robot_norm_distribution.csv'}")
    print(f"wrote: {args.output_root / 'contact_conditioned_summary.csv'}")
    print(f"wrote: {args.output_root / 'normalization_audit.json'}")
    print(f"wrote: {args.output_root / 'episode_summary.csv'}")
    if star_l21_rows:
        print(f"wrote: {args.output_root / 'star_l21_center_bias_summary.csv'}")
    print(f"wrote: {args.output_root / 'diagnosis_summary.json'}")
    print(json.dumps(_json_ready(diagnosis_summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
