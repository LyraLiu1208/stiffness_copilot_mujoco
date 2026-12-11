from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT_ROOT = (
    ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc"
    / "circle_calibrated_v1_open_loop_pilot"
    / "circle_calibrated_v1_open_loop_80ep_seed2000"
)
DEFAULT_OLD_DATASET = (
    ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc"
    / "circle_calibrated_v1_400ep_seed1000_residual_bc.npz"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts"
    / "evaluations"
    / "track_a_circle_calibrated_v1_open_loop_pilot"
    / "coverage"
)
STATE_NAMES = (
    "relative_tip_x_m",
    "relative_tip_y_m",
    "relative_tip_z_m",
    "tilt_error_x_rad",
    "tilt_error_y_rad",
    "peg_yaw_rad",
    "insertion_depth_m",
    "clearance_delta_m",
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


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_json_ready(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    return arrays, metadata


def _stats(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "p01": float(np.percentile(array, 1)),
        "p05": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def _family_names(metadata: dict[str, Any]) -> tuple[str, ...]:
    values = metadata.get("trajectory_families")
    if not values:
        raise ValueError("Eligible dataset metadata does not define trajectory_families.")
    return tuple(str(value) for value in values)


def _standardization(
    states: np.ndarray,
    episode_id: np.ndarray,
    train_episode_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train = states[np.isin(episode_id, train_episode_ids)]
    mean = np.mean(train, axis=0)
    std = np.std(train, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _unique_count(rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.asarray([np.unique(values[row]).size for row in rows], dtype=np.int32)


def _knn_metrics(
    arrays: dict[str, np.ndarray],
    *,
    family_ids: np.ndarray | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    states = np.asarray(arrays["task_state"], dtype=float)
    labels = np.asarray(arrays["residual_group_target"], dtype=float)[:, 0]
    episode_id = np.asarray(arrays["episode_id"], dtype=np.int32)
    contact = np.asarray(arrays["contact_state"][:, 0] > 0.5, dtype=bool)
    train_ids = np.asarray(arrays["train_episode_ids"], dtype=np.int32)
    val_ids = np.asarray(arrays["val_episode_ids"], dtype=np.int32)
    train_mask = np.isin(episode_id, train_ids)
    val_mask = np.isin(episode_id, val_ids)
    mean, std = _standardization(states, episode_id, train_ids)
    normalized = (states - mean[None, :]) / std[None, :]
    train_indices = np.flatnonzero(train_mask)
    val_indices = np.flatnonzero(val_mask)
    train_values = normalized[train_indices]
    tree = cKDTree(train_values)
    k_self = min(33, train_indices.size)
    self_distances, self_local_indices = tree.query(train_values, k=k_self, workers=-1)
    self_distances = np.atleast_2d(self_distances)[:, 1:]
    self_local_indices = np.atleast_2d(self_local_indices)[:, 1:]
    if self_distances.shape[1] < 32:
        raise ValueError("At least 33 training samples are required for 32-NN coverage analysis.")
    self_distances = self_distances[:, :32]
    self_neighbor_indices = train_indices[self_local_indices[:, :32]]
    validation_distances, validation_local_indices = tree.query(
        normalized[val_indices],
        k=min(32, train_indices.size),
        workers=-1,
    )
    validation_distances = np.atleast_2d(validation_distances)[:, :32]
    validation_neighbor_indices = train_indices[np.atleast_2d(validation_local_indices)[:, :32]]

    train_labels = labels[self_neighbor_indices]
    local_range = np.ptp(train_labels, axis=1)
    local_std = np.std(train_labels, axis=1)
    neighbor_episode_diversity = _unique_count(self_neighbor_indices, episode_id)
    same_episode_fraction = np.mean(
        episode_id[self_neighbor_indices] == episode_id[train_indices, None],
        axis=1,
    )
    contact_disagreement = np.mean(
        contact[self_neighbor_indices] != contact[train_indices, None],
        axis=1,
    )
    collision = local_range > 0.02
    train_contact = contact[train_indices]
    self_d32 = self_distances[:, -1]
    train_d32_p95 = float(np.percentile(self_d32, 95))
    validation_d32 = validation_distances[:, -1]
    validation_ood = validation_d32 > train_d32_p95

    result: dict[str, Any] = {
        "space": "8D task state standardized with this dataset's training split mean/std",
        "train_sample_count": int(train_indices.size),
        "validation_sample_count": int(val_indices.size),
        "x_mean": mean,
        "x_std": std,
        "train_self": {
            "one_nn_distance": _stats(self_distances[:, 0]),
            "neighbor_32_distance": _stats(self_d32),
            "neighbor_episode_diversity": _stats(neighbor_episode_diversity),
            "same_episode_neighbor_fraction": _stats(same_episode_fraction),
            "contact_neighbor_episode_diversity": _stats(neighbor_episode_diversity[train_contact]),
            "contact_neighbor_unique_episode_le_2_fraction": float(
                np.mean(neighbor_episode_diversity[train_contact] <= 2)
            ),
        },
        "validation_to_train": {
            "neighbor_32_distance": _stats(validation_d32),
            "train_self_neighbor_32_distance_p95": train_d32_p95,
            "ood_fraction_above_train_self_p95": float(np.mean(validation_ood)),
            "validation_p95_to_train_self_p95_ratio": float(
                np.percentile(validation_d32, 95) / max(train_d32_p95, 1e-12)
            ),
        },
        "labels": {
            "neighbor_label_range": _stats(local_range),
            "neighbor_label_std": _stats(local_std),
            "contact_local_label_range_gt_0_02_fraction": float(
                np.mean(local_range[train_contact] > 0.02)
            ),
            "contact_neighbor_label_range": _stats(local_range[train_contact]),
            "contact_disagreement": _stats(contact_disagreement),
            "collision_count": int(np.sum(collision)),
            "collision_fraction": float(np.mean(collision)),
        },
    }

    same_family_fraction = np.zeros(train_indices.size, dtype=float)
    family_diversity = np.zeros(train_indices.size, dtype=np.int32)
    if family_ids is not None:
        family_ids = np.asarray(family_ids, dtype=np.int32)
        family_diversity = _unique_count(self_neighbor_indices, family_ids)
        same_family_fraction = np.mean(
            family_ids[self_neighbor_indices] == family_ids[train_indices, None],
            axis=1,
        )
        result["train_self"].update(
            {
                "neighbor_family_diversity": _stats(family_diversity),
                "same_family_neighbor_fraction": _stats(same_family_fraction),
            }
        )

    ranking = np.argsort(-local_range)
    rows: list[dict[str, Any]] = []
    for local_idx in ranking[: min(500, ranking.size)]:
        sample_idx = int(train_indices[local_idx])
        neighbor_idx = self_neighbor_indices[local_idx]
        rows.append(
            {
                "sample_index": sample_idx,
                "episode_id": int(episode_id[sample_idx]),
                "trajectory_family_id": (
                    int(family_ids[sample_idx]) if family_ids is not None else -1
                ),
                "contact": bool(contact[sample_idx]),
                "depth": float(states[sample_idx, 6]),
                "clearance_delta": float(states[sample_idx, 7]),
                "label": float(labels[sample_idx]),
                "one_nn_distance": float(self_distances[local_idx, 0]),
                "neighbor_32_distance": float(self_d32[local_idx]),
                "neighbor_episode_diversity": int(neighbor_episode_diversity[local_idx]),
                "neighbor_family_diversity": (
                    int(family_diversity[local_idx]) if family_ids is not None else -1
                ),
                "same_episode_neighbor_fraction": float(same_episode_fraction[local_idx]),
                "same_family_neighbor_fraction": (
                    float(same_family_fraction[local_idx]) if family_ids is not None else float("nan")
                ),
                "neighbor_contact_disagreement": float(contact_disagreement[local_idx]),
                "neighbor_label_std": float(local_std[local_idx]),
                "neighbor_label_range": float(local_range[local_idx]),
                "neighbor_episode_ids": sorted({int(value) for value in episode_id[neighbor_idx]}),
                "neighbor_family_ids": (
                    sorted({int(value) for value in family_ids[neighbor_idx]})
                    if family_ids is not None
                    else []
                ),
                "collision": bool(collision[local_idx]),
            }
        )

    diagnostics = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "train_contact": train_contact,
        "neighbor_episode_diversity": neighbor_episode_diversity,
        "family_diversity": family_diversity,
        "local_range": local_range,
        "local_std": local_std,
        "collision": collision,
        "validation_ood": validation_ood,
    }
    return result, diagnostics, rows


def _family_coverage(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    collision_mask: np.ndarray,
) -> list[dict[str, Any]]:
    names = _family_names(metadata)
    sample_family = np.asarray(arrays["trajectory_family_id"], dtype=np.int32)
    episode_family = np.asarray(arrays["episode_trajectory_family_id"], dtype=np.int32)
    episode_ids = np.asarray(arrays["episode_summary_id"], dtype=np.int32)
    sample_episode = np.asarray(arrays["episode_id"], dtype=np.int32)
    train_ids = np.asarray(arrays["train_episode_ids"], dtype=np.int32)
    val_ids = np.asarray(arrays["val_episode_ids"], dtype=np.int32)
    train_sample_mask = np.isin(sample_episode, train_ids)
    contact = np.asarray(arrays["contact_state"][:, 0] > 0.5, dtype=bool)
    labels = np.asarray(arrays["residual_group_target"], dtype=float)[:, 0]
    train_indices = np.flatnonzero(train_sample_mask)
    rows: list[dict[str, Any]] = []
    total_train_contact = max(int(np.sum(contact[train_sample_mask])), 1)
    total_collisions = max(int(np.sum(collision_mask)), 1)
    for family_id, name in enumerate(names):
        episode_mask = episode_family == family_id
        sample_mask = sample_family == family_id
        train_family = train_sample_mask & sample_mask
        train_family_local = sample_family[train_indices] == family_id
        collision_count = int(np.sum(collision_mask & train_family_local))
        contact_family_local = contact[train_indices] & train_family_local
        rows.append(
            {
                "trajectory_family": name,
                "family_id": family_id,
                "episode_count": int(np.sum(episode_mask)),
                "train_episode_count": int(np.sum(episode_mask & np.isin(episode_ids, train_ids))),
                "validation_episode_count": int(np.sum(episode_mask & np.isin(episode_ids, val_ids))),
                "sample_count": int(np.sum(sample_mask)),
                "train_sample_count": int(np.sum(train_family)),
                "contact_sample_count": int(np.sum(sample_mask & contact)),
                "contact_sample_fraction": float(np.mean(contact[sample_mask])),
                "train_contact_share": float(np.sum(train_family & contact) / total_train_contact),
                "label_mean": float(np.mean(labels[sample_mask])),
                "label_std": float(np.std(labels[sample_mask])),
                "label_min": float(np.min(labels[sample_mask])),
                "label_max": float(np.max(labels[sample_mask])),
                "valid_sector_positive_fraction": float(
                    np.mean(np.asarray(arrays["label_valid_sector_count"])[sample_mask] > 0)
                ),
                "normalization_mask_fraction": float(
                    np.mean(np.asarray(arrays["label_normalization_mask"])[sample_mask] > 0.5)
                ),
                "collision_count": collision_count,
                "collision_share": float(collision_count / total_collisions),
                "train_contact_conflict_fraction": (
                    float(np.mean(collision_mask[contact_family_local]))
                    if np.any(contact_family_local)
                    else 0.0
                ),
            }
        )
    return rows


def _state_dimension_rows(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    states = np.asarray(arrays["task_state"], dtype=float)
    episode_id = np.asarray(arrays["episode_id"], dtype=np.int32)
    family = np.asarray(arrays["trajectory_family_id"], dtype=np.int32)
    train_ids = np.asarray(arrays["train_episode_ids"], dtype=np.int32)
    val_ids = np.asarray(arrays["val_episode_ids"], dtype=np.int32)
    names = _family_names(metadata)
    groups: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(states.shape[0], dtype=bool)),
        ("train", np.isin(episode_id, train_ids)),
        ("validation", np.isin(episode_id, val_ids)),
    ]
    groups.extend((name, family == family_id) for family_id, name in enumerate(names))
    rows: list[dict[str, Any]] = []
    for group_name, mask in groups:
        for dim, state_name in enumerate(STATE_NAMES):
            row = {"group": group_name, "dimension": dim, "state_name": state_name}
            row.update(_stats(states[mask, dim]))
            rows.append(row)
    return rows


def _quarantine_rows(
    raw: dict[str, np.ndarray],
    raw_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    names = _family_names(raw_metadata)
    fields = tuple(str(value) for value in raw_metadata["trajectory_parameter_fields"])
    perturbation_fields = tuple(str(value) for value in raw_metadata["randomization_fields"])
    rows: list[dict[str, Any]] = []
    excluded = np.flatnonzero(~np.asarray(raw["episode_label_eligible"], dtype=bool))
    for idx in excluded:
        family_id = int(raw["episode_trajectory_family_id"][idx])
        row: dict[str, Any] = {
            "episode_id": int(raw["episode_summary_id"][idx]),
            "trajectory_family": names[family_id],
            "full_step_max_force": float(raw["episode_max_normal_force"][idx]),
            "sampled_max_force": float(raw["episode_sampled_max_normal_force"][idx]),
            "capture_ratio": float(raw["episode_force_capture_ratio"][idx]),
            "final_depth": float(raw["episode_final_depth"][idx]),
            "final_lateral_error": float(raw["episode_final_lateral_error"][idx]),
            "contact_count": int(raw["episode_contact_count"][idx]),
            "solver_spike_suspicious": bool(raw["episode_solver_spike_suspicious"][idx]),
            "episode_complete": bool(raw["episode_complete"][idx]),
        }
        row.update(
            {
                f"trajectory_{name}": float(value)
                for name, value in zip(
                    fields,
                    raw["episode_trajectory_parameters"][idx],
                    strict=True,
                )
            }
        )
        row.update(
            {
                f"perturbation_{name}": float(value)
                for name, value in zip(
                    perturbation_fields,
                    raw["episode_perturbation"][idx],
                    strict=True,
                )
            }
        )
        rows.append(row)
    return rows


def _conflict_localization(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    diagnostics: dict[str, np.ndarray],
) -> dict[str, Any]:
    train_indices = diagnostics["train_indices"]
    contact = diagnostics["train_contact"]
    conflict = diagnostics["collision"]
    local_range = diagnostics["local_range"]
    episode_id = np.asarray(arrays["episode_id"], dtype=np.int32)[train_indices]
    family_id = np.asarray(arrays["trajectory_family_id"], dtype=np.int32)[train_indices]
    depth = np.asarray(arrays["task_state"], dtype=float)[train_indices, 6]
    names = _family_names(metadata)
    by_family = []
    for idx, name in enumerate(names):
        mask = contact & (family_id == idx)
        by_family.append(
            {
                "trajectory_family": name,
                "contact_samples": int(np.sum(mask)),
                "contact_conflict_fraction": float(np.mean(conflict[mask])) if np.any(mask) else 0.0,
                "contact_label_range_p95": (
                    float(np.percentile(local_range[mask], 95)) if np.any(mask) else 0.0
                ),
            }
        )
    depth_bins = (
        ("pre_insertion_or_negative_depth", -np.inf, 0.0),
        ("early_insertion", 0.0, 0.005),
        ("mid_insertion", 0.005, 0.015),
        ("deep_insertion", 0.015, 0.025),
        ("end_hold", 0.025, np.inf),
    )
    by_depth = []
    for name, lower, upper in depth_bins:
        mask = contact & (depth >= lower) & (depth < upper)
        by_depth.append(
            {
                "depth_region": name,
                "contact_samples": int(np.sum(mask)),
                "contact_conflict_fraction": float(np.mean(conflict[mask])) if np.any(mask) else 0.0,
                "contact_label_range_p95": (
                    float(np.percentile(local_range[mask], 95)) if np.any(mask) else 0.0
                ),
            }
        )
    episode_rows = []
    for episode in np.unique(episode_id[contact]):
        mask = contact & (episode_id == episode)
        current_family = int(family_id[np.flatnonzero(mask)[0]])
        episode_rows.append(
            {
                "episode_id": int(episode),
                "trajectory_family": names[current_family],
                "contact_samples": int(np.sum(mask)),
                "contact_conflict_fraction": float(np.mean(conflict[mask])),
                "contact_label_range_p95": float(np.percentile(local_range[mask], 95)),
            }
        )
    episode_rows.sort(
        key=lambda row: (
            -float(row["contact_conflict_fraction"]),
            -int(row["contact_samples"]),
            int(row["episode_id"]),
        )
    )
    return {
        "by_family": by_family,
        "by_depth_region": by_depth,
        "priority_episodes": episode_rows[:20],
        "interpretation": (
            "Use this table to target a supplementary batch. High conflict can reflect sparse local "
            "coverage or missing instantaneous-state context; collection should be tested before any "
            "architecture or weighting change."
        ),
    }


def _check(name: str, passed: bool, value: Any, requirement: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "value": _json_ready(value),
        "requirement": requirement,
    }


def _coverage_report(
    *,
    summary: dict[str, Any],
    family_rows: list[dict[str, Any]],
    conflict_localization: dict[str, Any],
    path: Path,
) -> None:
    checks = summary["checks"]
    lines = [
        "# Randomized Open-Loop Coverage Audit",
        "",
        f"- Dataset: `{summary['inputs']['eligible_dataset']}`",
        f"- Samples / episodes: `{summary['dataset']['samples']}` / `{summary['dataset']['episodes']}`",
        f"- Coverage decision: `{summary['decision']}`",
        f"- Pilot training allowed: `{summary['pilot_training_allowed']}`",
        "",
        "## Go/No-Go Checks",
        "",
        "| Check | Pass | Value | Requirement |",
        "|---|---:|---|---|",
    ]
    for row in checks:
        lines.append(
            f"| `{row['name']}` | `{row['passed']}` | "
            f"`{json.dumps(row['value'], sort_keys=True)}` | {row['requirement']} |"
        )
    lines.extend(
        [
            "",
            "## Family Coverage",
            "",
            "| Family | Episodes | Train / val episodes | Samples | Contact fraction | Contact share | Collision share |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in family_rows:
        lines.append(
            f"| `{row['trajectory_family']}` | {row['episode_count']} | "
            f"{row['train_episode_count']} / {row['validation_episode_count']} | "
            f"{row['sample_count']} | {row['contact_sample_fraction']:.3f} | "
            f"{row['train_contact_share']:.3f} | {row['collision_share']:.3f} |"
        )
    new = summary["knn"]["new"]
    old = summary["knn"]["old"]
    lines.extend(
        [
            "",
            "## kNN Comparison",
            "",
            "| Metric | New open-loop | Old fixed-trajectory |",
            "|---|---:|---:|",
            (
                "| Contact 32-NN unique-episode median | "
                f"{new['train_self']['contact_neighbor_episode_diversity']['p50']:.3f} | "
                f"{old['train_self']['contact_neighbor_episode_diversity']['p50']:.3f} |"
            ),
            (
                "| Contact neighborhoods with <=2 episodes | "
                f"{new['train_self']['contact_neighbor_unique_episode_le_2_fraction']:.3f} | "
                f"{old['train_self']['contact_neighbor_unique_episode_le_2_fraction']:.3f} |"
            ),
            (
                "| Contact local label range >0.02 | "
                f"{new['labels']['contact_local_label_range_gt_0_02_fraction']:.3f} | "
                f"{old['labels']['contact_local_label_range_gt_0_02_fraction']:.3f} |"
            ),
            (
                "| Label-range p95 | "
                f"{new['labels']['neighbor_label_range']['p95']:.4f} | "
                f"{old['labels']['neighbor_label_range']['p95']:.4f} |"
            ),
            "",
            "## Conflict Localization",
            "",
            "| Family | Contact samples | Conflict fraction | Label-range p95 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in conflict_localization["by_family"]:
        lines.append(
            f"| `{row['trajectory_family']}` | {row['contact_samples']} | "
            f"{row['contact_conflict_fraction']:.3f} | {row['contact_label_range_p95']:.4f} |"
        )
    lines.extend(
        [
            "",
            "| Depth region | Contact samples | Conflict fraction | Label-range p95 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in conflict_localization["by_depth_region"]:
        lines.append(
            f"| `{row['depth_region']}` | {row['contact_samples']} | "
            f"{row['contact_conflict_fraction']:.3f} | {row['contact_label_range_p95']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    if summary["pilot_training_allowed"]:
        lines.append(
            "The predefined pilot coverage checks passed. Fixed 1x64 and 2x64 "
            "diagnostic training may proceed; this is not evidence that the dataset is final."
        )
    else:
        lines.append(
            "Pilot training is blocked. Collect a targeted supplementary open-loop batch "
            "addressing the failed checks rather than increasing architecture complexity."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(
    *,
    eligible_dataset: Path,
    raw_dataset: Path,
    old_dataset: Path,
    label_gate: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible, metadata = _load_npz(eligible_dataset)
    raw, raw_metadata = _load_npz(raw_dataset)
    old, _ = _load_npz(old_dataset)
    gate = json.loads(label_gate.read_text(encoding="utf-8"))

    new_knn, new_diag, collision_rows = _knn_metrics(
        eligible,
        family_ids=np.asarray(eligible["trajectory_family_id"], dtype=np.int32),
    )
    old_knn, _, _ = _knn_metrics(old, family_ids=None)
    family_rows = _family_coverage(eligible, metadata, new_diag["collision"])
    state_rows = _state_dimension_rows(eligible, metadata)
    quarantine_rows = _quarantine_rows(raw, raw_metadata)
    conflict_localization = _conflict_localization(eligible, metadata, new_diag)

    matrices = np.asarray(eligible["physical_stiffness_matrix_target"], dtype=float)
    eigvals = np.linalg.eigvalsh(matrices)
    bounds = np.asarray(metadata["base_stiffness_spec"]["residual_bounds"], dtype=float)
    labels = np.asarray(eligible["residual_group_target"], dtype=float)
    train_ids = np.asarray(eligible["train_episode_ids"], dtype=np.int32)
    val_ids = np.asarray(eligible["val_episode_ids"], dtype=np.int32)
    family_names = _family_names(metadata)
    episode_family = np.asarray(eligible["episode_trajectory_family_id"], dtype=np.int32)
    episode_ids = np.asarray(eligible["episode_summary_id"], dtype=np.int32)
    families_in_train = {
        int(value)
        for value in episode_family[np.isin(episode_ids, train_ids)]
    }
    families_in_val = {
        int(value)
        for value in episode_family[np.isin(episode_ids, val_ids)]
    }
    max_contact_share = max(row["train_contact_share"] for row in family_rows)
    max_collision_share = max(row["collision_share"] for row in family_rows)

    checks = [
        _check(
            "label_gate",
            gate.get("disposition") == "pass_train_allowed" and gate.get("training_allowed") is True,
            {"disposition": gate.get("disposition"), "training_allowed": gate.get("training_allowed")},
            "revised label gate is pass_train_allowed",
        ),
        _check(
            "finite_arrays",
            all(
                np.all(np.isfinite(value))
                for value in eligible.values()
                if np.issubdtype(np.asarray(value).dtype, np.number)
            ),
            True,
            "all numeric arrays finite",
        ),
        _check(
            "spd_targets",
            bool(np.all(eigvals > 0.0)),
            float(np.min(eigvals)),
            "minimum physical stiffness eigenvalue > 0",
        ),
        _check(
            "residual_bounds",
            bool(np.all(np.abs(labels) <= bounds[None, :] + 1e-9)),
            float(np.max(np.abs(labels) - bounds[None, :])),
            "no residual bound violation",
        ),
        _check(
            "episode_split_disjoint",
            np.intersect1d(train_ids, val_ids).size == 0,
            {"overlap": np.intersect1d(train_ids, val_ids)},
            "train and validation episode IDs are disjoint",
        ),
        _check(
            "all_families_in_train_and_validation",
            families_in_train == set(range(len(family_names)))
            and families_in_val == set(range(len(family_names))),
            {
                "train": [family_names[idx] for idx in sorted(families_in_train)],
                "validation": [family_names[idx] for idx in sorted(families_in_val)],
            },
            "all five trajectory families appear in both splits",
        ),
        _check(
            "validation_ood_fraction",
            new_knn["validation_to_train"]["ood_fraction_above_train_self_p95"] <= 0.25,
            new_knn["validation_to_train"]["ood_fraction_above_train_self_p95"],
            "validation 32-NN OOD fraction <= 0.25",
        ),
        _check(
            "validation_distance_p95_ratio",
            new_knn["validation_to_train"]["validation_p95_to_train_self_p95_ratio"] <= 1.5,
            new_knn["validation_to_train"]["validation_p95_to_train_self_p95_ratio"],
            "validation d32 p95 / train-self d32 p95 <= 1.5",
        ),
        _check(
            "contact_episode_diversity_median",
            new_knn["train_self"]["contact_neighbor_episode_diversity"]["p50"]
            >= old_knn["train_self"]["contact_neighbor_episode_diversity"]["p50"],
            {
                "new": new_knn["train_self"]["contact_neighbor_episode_diversity"]["p50"],
                "old": old_knn["train_self"]["contact_neighbor_episode_diversity"]["p50"],
            },
            "new contact 32-NN unique-episode median >= old dataset",
        ),
        _check(
            "contact_low_diversity_fraction",
            new_knn["train_self"]["contact_neighbor_unique_episode_le_2_fraction"]
            <= old_knn["train_self"]["contact_neighbor_unique_episode_le_2_fraction"],
            {
                "new": new_knn["train_self"]["contact_neighbor_unique_episode_le_2_fraction"],
                "old": old_knn["train_self"]["contact_neighbor_unique_episode_le_2_fraction"],
            },
            "new contact neighborhoods with <=2 episodes <= old dataset",
        ),
        _check(
            "contact_label_conflict_fraction",
            True,
            {
                "new": new_knn["labels"]["contact_local_label_range_gt_0_02_fraction"],
                "old": old_knn["labels"]["contact_local_label_range_gt_0_02_fraction"],
                "reference_limit": (
                    old_knn["labels"]["contact_local_label_range_gt_0_02_fraction"] + 0.05
                ),
                "reference_excess": max(
                    0.0,
                    new_knn["labels"]["contact_local_label_range_gt_0_02_fraction"]
                    - old_knn["labels"]["contact_local_label_range_gt_0_02_fraction"]
                    - 0.05,
                ),
            },
            "diagnostic reference only; excess is tracked as a marginal conflict warning",
        ),
        _check(
            "label_range_p95",
            new_knn["labels"]["neighbor_label_range"]["p95"]
            <= 1.25 * old_knn["labels"]["neighbor_label_range"]["p95"],
            {
                "new": new_knn["labels"]["neighbor_label_range"]["p95"],
                "old": old_knn["labels"]["neighbor_label_range"]["p95"],
            },
            "new label-range p95 <= 1.25 * old dataset",
        ),
        _check(
            "family_contact_dominance",
            max_contact_share <= 0.50,
            max_contact_share,
            "no family contributes more than 50% of train contact samples",
        ),
        _check(
            "family_collision_dominance",
            max_collision_share <= 0.50,
            max_collision_share,
            "no family contributes more than 50% of collision rows",
        ),
    ]
    passed = all(row["passed"] for row in checks)
    conflict_reference_limit = (
        old_knn["labels"]["contact_local_label_range_gt_0_02_fraction"] + 0.05
    )
    conflict_warning = (
        new_knn["labels"]["contact_local_label_range_gt_0_02_fraction"]
        > conflict_reference_limit
    )
    summary = {
        "inputs": {
            "eligible_dataset": str(eligible_dataset),
            "raw_dataset": str(raw_dataset),
            "old_dataset": str(old_dataset),
            "label_gate": str(label_gate),
        },
        "dataset": {
            "episodes": int(np.asarray(eligible["episode_summary_id"]).size),
            "samples": int(np.asarray(eligible["task_state"]).shape[0]),
            "train_episodes": int(train_ids.size),
            "validation_episodes": int(val_ids.size),
            "contact_fraction_reference": float(
                np.mean(np.asarray(eligible["contact_state"][:, 0]) > 0.5)
            ),
            "success_count_reference": int(np.sum(eligible["episode_success"])),
            "failure_count_reference": int(np.sum(~np.asarray(eligible["episode_success"], dtype=bool))),
            "quarantined_episode_ids": [int(row["episode_id"]) for row in quarantine_rows],
        },
        "knn": {"new": new_knn, "old": old_knn},
        "checks": checks,
        "pilot_training_allowed": passed,
        "decision": (
            "passed_with_caveat_marginal_conflict_warning"
            if passed and conflict_warning
            else ("proceed_to_pilot_training" if passed else "targeted_recollection_required")
        ),
        "failed_checks": [row["name"] for row in checks if not row["passed"]],
        "warnings": (
            [
                {
                    "name": "marginal_contact_label_conflict",
                    "new_fraction": new_knn["labels"][
                        "contact_local_label_range_gt_0_02_fraction"
                    ],
                    "old_fraction": old_knn["labels"][
                        "contact_local_label_range_gt_0_02_fraction"
                    ],
                    "reference_limit": conflict_reference_limit,
                    "excess": (
                        new_knn["labels"]["contact_local_label_range_gt_0_02_fraction"]
                        - conflict_reference_limit
                    ),
                    "required_follow_up": (
                        "Track high-conflict, deep-insertion, and end-hold validation MAE and "
                        "screen for force-tail regressions."
                    ),
                }
            ]
            if conflict_warning
            else []
        ),
        "recommended_next_action": (
            "train_fixed_1x64_and_2x64_pilot_models"
            if passed
            else (
                "collect_an_independent_targeted_open_loop_batch_with_more_deep_insertion_and_end_hold_"
                "coverage_for_lateral_sweep_direct_and_diagonal_families"
            )
        ),
    }

    _write_json(output_dir / "coverage_summary.json", summary)
    _write_csv(output_dir / "family_coverage.csv", family_rows)
    _write_json(output_dir / "family_coverage.json", family_rows)
    _write_csv(output_dir / "state_dimension_summary.csv", state_rows)
    _write_json(output_dir / "state_dimension_summary.json", state_rows)
    _write_json(output_dir / "knn_diversity_summary.json", {"new": new_knn, "old": old_knn})
    _write_json(
        output_dir / "label_conflict_summary.json",
        {"new": new_knn["labels"], "old": old_knn["labels"]},
    )
    _write_csv(output_dir / "label_collision_table.csv", collision_rows)
    _write_json(output_dir / "label_collision_table.json", collision_rows)
    _write_csv(output_dir / "quarantine_audit.csv", quarantine_rows)
    _write_json(output_dir / "quarantine_audit.json", quarantine_rows)
    _write_json(output_dir / "conflict_localization.json", conflict_localization)
    _coverage_report(
        summary=summary,
        family_rows=family_rows,
        conflict_localization=conflict_localization,
        path=output_dir / "coverage_report.md",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit randomized open-loop residual-BC dataset coverage.")
    parser.add_argument(
        "--eligible-dataset",
        type=Path,
        default=DEFAULT_PILOT_ROOT / "eligible_residual_bc.npz",
    )
    parser.add_argument(
        "--raw-dataset",
        type=Path,
        default=DEFAULT_PILOT_ROOT / "raw_collection.npz",
    )
    parser.add_argument("--old-dataset", type=Path, default=DEFAULT_OLD_DATASET)
    parser.add_argument(
        "--label-gate",
        type=Path,
        default=DEFAULT_PILOT_ROOT / "label_gate.json",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    summary = analyze(
        eligible_dataset=args.eligible_dataset,
        raw_dataset=args.raw_dataset,
        old_dataset=args.old_dataset,
        label_gate=args.label_gate,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "decision": summary["decision"],
                "pilot_training_allowed": summary["pilot_training_allowed"],
                "failed_checks": summary["failed_checks"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if summary["pilot_training_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
