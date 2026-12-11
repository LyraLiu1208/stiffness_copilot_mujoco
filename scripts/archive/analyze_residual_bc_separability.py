from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_stiffness import ResidualSPDStiffnessPolicy  # noqa: E402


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


@dataclass(frozen=True)
class DatasetView:
    task_state: np.ndarray
    residual_label: np.ndarray
    episode_id: np.ndarray
    timestamp: np.ndarray
    normal_force: np.ndarray
    contact: np.ndarray
    label_neighbor_contact_ratio: np.ndarray | None
    label_valid_sector_count: np.ndarray | None
    metadata: dict[str, Any]


def _parse_int_list(text: str) -> list[int]:
    if not text.strip():
        return []
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _safe_std(values: np.ndarray, *, axis: int | None = None) -> np.ndarray:
    std = np.std(values, axis=axis)
    return np.where(std < 1e-12, 1.0, std)


def _safe_scale(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(np.abs(values) < 1e-12, 1.0, values)


def _percentiles(values: np.ndarray, points: tuple[float, ...] = (5.0, 25.0, 50.0, 75.0, 95.0, 99.0)) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {f"p{point:g}": 0.0 for point in points}
    result = np.percentile(values, points)
    return {f"p{point:g}": float(value) for point, value in zip(points, result, strict=True)}


def _stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": float(np.min(values)), "mean": float(np.mean(values)), "max": float(np.max(values))}


def _load_dataset(path: Path) -> DatasetView:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    task_state = np.asarray(arrays["task_state"], dtype=float)
    residual_label = np.asarray(arrays["residual_group_target"], dtype=float)
    episode_id = np.asarray(arrays["episode_id"], dtype=int)
    timestamp = np.asarray(arrays["timestamp"], dtype=float)
    contact_state = np.asarray(arrays["contact_state"], dtype=float)
    if contact_state.ndim != 2 or contact_state.shape[1] < 2:
        raise ValueError(f"contact_state must have shape [N, >=2], got {contact_state.shape}.")
    return DatasetView(
        task_state=task_state,
        residual_label=residual_label,
        episode_id=episode_id,
        timestamp=timestamp,
        normal_force=contact_state[:, 1],
        contact=contact_state[:, 0] > 0.5,
        label_neighbor_contact_ratio=np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float)
        if "label_neighbor_contact_ratio" in arrays
        else None,
        label_valid_sector_count=np.asarray(arrays["label_valid_sector_count"], dtype=float)
        if "label_valid_sector_count" in arrays
        else None,
        metadata=metadata,
    )


def _normalization(dataset: DatasetView, bc_policy_path: Path | None) -> tuple[np.ndarray, np.ndarray, str]:
    if bc_policy_path is not None:
        policy = ResidualSPDStiffnessPolicy.load(bc_policy_path)
        x_mean = np.asarray(policy.x_mean, dtype=float)
        x_std = np.asarray(policy.x_std, dtype=float)
        if x_mean.ndim == 0:
            x_mean = np.full(dataset.task_state.shape[1], float(x_mean), dtype=float)
        if x_std.ndim == 0:
            x_std = np.full(dataset.task_state.shape[1], float(x_std), dtype=float)
        if x_mean.shape != (dataset.task_state.shape[1],) or x_std.shape != (dataset.task_state.shape[1],):
            raise ValueError(
                f"BC normalization shape mismatch: x_mean={x_mean.shape}, x_std={x_std.shape}, "
                f"task_state_dim={dataset.task_state.shape[1]}."
            )
        return x_mean, _safe_scale(x_std), "bc_policy"
    return np.mean(dataset.task_state, axis=0), _safe_scale(_safe_std(dataset.task_state, axis=0)), "dataset"


def _knn_indices(
    queries: np.ndarray,
    references: np.ndarray,
    *,
    k: int,
    block_size: int,
    exclude_query_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_query = queries.shape[0]
    k = min(k, references.shape[0])
    all_indices = np.empty((n_query, k), dtype=int)
    all_distances = np.empty((n_query, k), dtype=float)
    ref_norm = np.sum(references * references, axis=1)
    for start in range(0, n_query, block_size):
        stop = min(start + block_size, n_query)
        block = queries[start:stop]
        distances = np.sum(block * block, axis=1, keepdims=True) + ref_norm[None, :] - 2.0 * block @ references.T
        np.maximum(distances, 0.0, out=distances)
        if exclude_query_indices is not None:
            for row_offset, ref_index in enumerate(exclude_query_indices[start:stop]):
                if 0 <= ref_index < references.shape[0]:
                    distances[row_offset, ref_index] = np.inf
        part = np.argpartition(distances, kth=np.arange(k), axis=1)[:, :k]
        part_dist = np.take_along_axis(distances, part, axis=1)
        order = np.argsort(part_dist, axis=1)
        sorted_idx = np.take_along_axis(part, order, axis=1)
        sorted_dist = np.sqrt(np.take_along_axis(part_dist, order, axis=1))
        all_indices[start:stop] = sorted_idx
        all_distances[start:stop] = sorted_dist
    return all_indices, all_distances


def _write_focus_rows(
    path: Path,
    dataset: DatasetView,
    focus_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
) -> None:
    fields = [
        "sample_index",
        "episode_id",
        "timestamp",
        "contact",
        "normal_force",
        "label_norm",
        "neighbor_distance_mean",
        "neighbor_distance_min",
        "neighbor_label_std_norm",
        "neighbor_label_range_norm",
        "neighbor_force_mean",
        "neighbor_force_p95",
        "neighbor_contact_ratio",
        "neighbor_episode_count",
        *TASK_STATE_FIELDS,
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row_id, sample_index in enumerate(focus_indices):
            neighbors = neighbor_indices[row_id]
            labels = dataset.residual_label[neighbors]
            forces = dataset.normal_force[neighbors]
            episodes = dataset.episode_id[neighbors]
            row = {
                "sample_index": int(sample_index),
                "episode_id": int(dataset.episode_id[sample_index]),
                "timestamp": float(dataset.timestamp[sample_index]),
                "contact": int(dataset.contact[sample_index]),
                "normal_force": float(dataset.normal_force[sample_index]),
                "label_norm": float(np.linalg.norm(dataset.residual_label[sample_index])),
                "neighbor_distance_mean": float(np.mean(neighbor_distances[row_id])),
                "neighbor_distance_min": float(np.min(neighbor_distances[row_id])),
                "neighbor_label_std_norm": float(np.linalg.norm(np.std(labels, axis=0))),
                "neighbor_label_range_norm": float(np.linalg.norm(np.max(labels, axis=0) - np.min(labels, axis=0))),
                "neighbor_force_mean": float(np.mean(forces)),
                "neighbor_force_p95": float(np.percentile(forces, 95.0)),
                "neighbor_contact_ratio": float(np.mean(dataset.contact[neighbors])),
                "neighbor_episode_count": int(np.unique(episodes).size),
            }
            row.update({field: float(value) for field, value in zip(TASK_STATE_FIELDS, dataset.task_state[sample_index], strict=True)})
            writer.writerow(row)


def _write_neighbor_rows(
    path: Path,
    dataset: DatasetView,
    focus_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
) -> None:
    fields = [
        "focus_sample_index",
        "focus_episode_id",
        "neighbor_rank",
        "neighbor_sample_index",
        "neighbor_episode_id",
        "distance",
        "neighbor_timestamp",
        "neighbor_contact",
        "neighbor_normal_force",
        "neighbor_label_norm",
        "label_distance_norm",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row_id, sample_index in enumerate(focus_indices):
            focus_label = dataset.residual_label[sample_index]
            for rank, neighbor_index in enumerate(neighbor_indices[row_id]):
                writer.writerow(
                    {
                        "focus_sample_index": int(sample_index),
                        "focus_episode_id": int(dataset.episode_id[sample_index]),
                        "neighbor_rank": int(rank),
                        "neighbor_sample_index": int(neighbor_index),
                        "neighbor_episode_id": int(dataset.episode_id[neighbor_index]),
                        "distance": float(neighbor_distances[row_id, rank]),
                        "neighbor_timestamp": float(dataset.timestamp[neighbor_index]),
                        "neighbor_contact": int(dataset.contact[neighbor_index]),
                        "neighbor_normal_force": float(dataset.normal_force[neighbor_index]),
                        "neighbor_label_norm": float(np.linalg.norm(dataset.residual_label[neighbor_index])),
                        "label_distance_norm": float(np.linalg.norm(dataset.residual_label[neighbor_index] - focus_label)),
                    }
                )


def _label_consistency_summary(
    dataset: DatasetView,
    focus_indices: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
) -> dict[str, Any]:
    per_sample = []
    for row_id, sample_index in enumerate(focus_indices):
        neighbors = neighbor_indices[row_id]
        labels = dataset.residual_label[neighbors]
        forces = dataset.normal_force[neighbors]
        per_sample.append(
            {
                "sample_index": int(sample_index),
                "episode_id": int(dataset.episode_id[sample_index]),
                "timestamp": float(dataset.timestamp[sample_index]),
                "normal_force": float(dataset.normal_force[sample_index]),
                "neighbor_distance_mean": float(np.mean(neighbor_distances[row_id])),
                "neighbor_label_std_norm": float(np.linalg.norm(np.std(labels, axis=0))),
                "neighbor_label_range_norm": float(np.linalg.norm(np.max(labels, axis=0) - np.min(labels, axis=0))),
                "neighbor_force_p95": float(np.percentile(forces, 95.0)),
                "neighbor_contact_ratio": float(np.mean(dataset.contact[neighbors])),
                "neighbor_episode_count": int(np.unique(dataset.episode_id[neighbors]).size),
            }
        )
    std_values = np.array([row["neighbor_label_std_norm"] for row in per_sample], dtype=float)
    range_values = np.array([row["neighbor_label_range_norm"] for row in per_sample], dtype=float)
    force_p95_values = np.array([row["neighbor_force_p95"] for row in per_sample], dtype=float)
    return {
        "focus_sample_count": int(focus_indices.size),
        "focus_episode_ids": [int(v) for v in sorted(np.unique(dataset.episode_id[focus_indices]))],
        "neighbor_label_std_norm": {"stats": _stats(std_values), "percentiles": _percentiles(std_values)},
        "neighbor_label_range_norm": {"stats": _stats(range_values), "percentiles": _percentiles(range_values)},
        "neighbor_force_p95": {"stats": _stats(force_p95_values), "percentiles": _percentiles(force_p95_values)},
        "top_inconsistent_samples": sorted(per_sample, key=lambda row: float(row["neighbor_label_range_norm"]), reverse=True)[:20],
    }


def _auc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    positives = int(np.sum(labels))
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, labels.size + 1, dtype=float)
    # Average tied ranks.
    unique_scores, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    _ = unique_scores
    if np.any(counts > 1):
        for group in np.where(counts > 1)[0]:
            mask = inverse == group
            ranks[mask] = float(np.mean(ranks[mask]))
    rank_sum_pos = float(np.sum(ranks[labels]))
    return float((rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives))


def _best_balanced_accuracy(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    thresholds = np.unique(scores)
    if thresholds.size > 1000:
        thresholds = np.percentile(scores, np.linspace(0.0, 100.0, 1000))
    best = {"balanced_accuracy": 0.0, "threshold": 0.0, "tpr": 0.0, "tnr": 0.0}
    positives = max(int(np.sum(labels)), 1)
    negatives = max(int(np.sum(~labels)), 1)
    for threshold in thresholds:
        pred = scores >= threshold
        tpr = float(np.sum(pred & labels) / positives)
        tnr = float(np.sum((~pred) & (~labels)) / negatives)
        balanced = 0.5 * (tpr + tnr)
        if balanced > best["balanced_accuracy"]:
            best = {"balanced_accuracy": balanced, "threshold": float(threshold), "tpr": tpr, "tnr": tnr}
    return best


def _nearest_class_distance(
    queries: np.ndarray,
    references: np.ndarray,
    *,
    k: int,
    block_size: int,
    exclude_self: bool,
    query_global_indices: np.ndarray | None,
    reference_global_indices: np.ndarray | None,
) -> np.ndarray:
    exclude = None
    if exclude_self and query_global_indices is not None and reference_global_indices is not None:
        index_to_ref = {int(global_index): local for local, global_index in enumerate(reference_global_indices)}
        exclude = np.array([index_to_ref.get(int(global_index), -1) for global_index in query_global_indices], dtype=int)
    idx, dist = _knn_indices(queries, references, k=k, block_size=block_size, exclude_query_indices=exclude)
    _ = idx
    finite = np.isfinite(dist)
    if not np.all(finite):
        dist = np.where(finite, dist, np.nan)
    return np.nanmean(dist, axis=1)


def _feature_separability_summary(
    dataset: DatasetView,
    x_norm: np.ndarray,
    *,
    safe_force_threshold: float,
    high_force_threshold: float,
    contact_only: bool,
    k: int,
    block_size: int,
) -> dict[str, Any]:
    high_mask = dataset.normal_force >= high_force_threshold
    safe_mask = dataset.normal_force <= safe_force_threshold
    if contact_only:
        high_mask &= dataset.contact
        safe_mask &= dataset.contact
    candidate_mask = high_mask | safe_mask
    candidate_indices = np.flatnonzero(candidate_mask)
    high_indices = np.flatnonzero(high_mask)
    safe_indices = np.flatnonzero(safe_mask)
    if high_indices.size < 2 or safe_indices.size < 2:
        return {
            "contact_only": bool(contact_only),
            "safe_force_threshold": float(safe_force_threshold),
            "high_force_threshold": float(high_force_threshold),
            "safe_sample_count": int(safe_indices.size),
            "high_sample_count": int(high_indices.size),
            "error": "not enough high or safe samples for separability analysis",
        }

    queries = x_norm[candidate_indices]
    labels = high_mask[candidate_indices]
    high_dist = _nearest_class_distance(
        queries,
        x_norm[high_indices],
        k=k,
        block_size=block_size,
        exclude_self=True,
        query_global_indices=candidate_indices,
        reference_global_indices=high_indices,
    )
    safe_dist = _nearest_class_distance(
        queries,
        x_norm[safe_indices],
        k=k,
        block_size=block_size,
        exclude_self=True,
        query_global_indices=candidate_indices,
        reference_global_indices=safe_indices,
    )
    scores = safe_dist - high_dist
    pred = scores >= 0.0
    positives = max(int(np.sum(labels)), 1)
    negatives = max(int(np.sum(~labels)), 1)
    threshold_zero = {
        "balanced_accuracy": float(
            0.5 * (np.sum(pred & labels) / positives + np.sum((~pred) & (~labels)) / negatives)
        ),
        "tpr": float(np.sum(pred & labels) / positives),
        "tnr": float(np.sum((~pred) & (~labels)) / negatives),
    }
    return {
        "contact_only": bool(contact_only),
        "safe_force_threshold": float(safe_force_threshold),
        "high_force_threshold": float(high_force_threshold),
        "candidate_sample_count": int(candidate_indices.size),
        "safe_sample_count": int(safe_indices.size),
        "high_sample_count": int(high_indices.size),
        "score_definition": "mean_distance_to_safe_knn - mean_distance_to_high_knn",
        "roc_auc": _auc_from_scores(labels, scores),
        "threshold_zero": threshold_zero,
        "best_threshold": _best_balanced_accuracy(labels, scores),
        "distance_to_high": {"high_samples": _percentiles(high_dist[labels]), "safe_samples": _percentiles(high_dist[~labels])},
        "distance_to_safe": {"high_samples": _percentiles(safe_dist[labels]), "safe_samples": _percentiles(safe_dist[~labels])},
        "score_percentiles": {"high_samples": _percentiles(scores[labels]), "safe_samples": _percentiles(scores[~labels])},
    }


def _episode_force_summary(dataset: DatasetView) -> list[dict[str, Any]]:
    rows = []
    for episode_id in sorted(np.unique(dataset.episode_id)):
        mask = dataset.episode_id == episode_id
        rows.append(
            {
                "episode_id": int(episode_id),
                "sample_count": int(np.sum(mask)),
                "contact_ratio": float(np.mean(dataset.contact[mask])),
                "max_normal_force": float(np.max(dataset.normal_force[mask])),
                "p95_normal_force": float(np.percentile(dataset.normal_force[mask], 95.0)),
                "label_std_norm": float(np.linalg.norm(np.std(dataset.residual_label[mask], axis=0))),
                "label_range_norm": float(np.linalg.norm(np.max(dataset.residual_label[mask], axis=0) - np.min(dataset.residual_label[mask], axis=0))),
            }
        )
    return rows


def _maybe_write_plots(output: Path, summary: dict[str, Any]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    label_std = summary["label_consistency"]["neighbor_label_std_norm"]["percentiles"]
    names = list(label_std.keys())
    values = [label_std[name] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, values)
    ax.set_ylabel("neighbor label std norm")
    ax.set_title("Focus-state local label inconsistency")
    fig.tight_layout()
    fig.savefig(plots / "focus_neighbor_label_std_percentiles.png", dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze residual BC label consistency and task-state feature separability.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bc-policy", type=Path, default=None, help="Use BC x_mean/x_std for task-state normalization.")
    parser.add_argument("--focus-episodes", type=str, default="1,8,12,39")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--separability-neighbors", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--safe-force-threshold", type=float, default=200.0)
    parser.add_argument("--high-force-threshold", type=float, default=1000.0)
    parser.add_argument("--include-same-episode-neighbors", action="store_true")
    parser.add_argument("--separability-all-samples", action="store_true", help="Do not restrict high/safe separability to contact samples.")
    args = parser.parse_args(argv)

    dataset = _load_dataset(args.dataset)
    x_mean, x_std, normalization_source = _normalization(dataset, args.bc_policy)
    x_norm = (dataset.task_state - x_mean[None, :]) / x_std[None, :]

    focus_episode_ids = _parse_int_list(args.focus_episodes)
    focus_mask = np.isin(dataset.episode_id, np.asarray(focus_episode_ids, dtype=int))
    focus_indices = np.flatnonzero(focus_mask)
    if focus_indices.size == 0:
        raise ValueError(f"No samples found for focus episodes {focus_episode_ids}.")

    references = x_norm
    exclude_indices = focus_indices.copy()
    if args.include_same_episode_neighbors:
        neighbor_indices, neighbor_distances = _knn_indices(
            x_norm[focus_indices],
            references,
            k=args.neighbors,
            block_size=args.block_size,
            exclude_query_indices=exclude_indices,
        )
    else:
        # First take an oversampled local neighborhood, then remove same-episode samples.
        raw_k = min(max(args.neighbors * 8, args.neighbors + 1), references.shape[0])
        raw_indices, raw_distances = _knn_indices(
            x_norm[focus_indices],
            references,
            k=raw_k,
            block_size=args.block_size,
            exclude_query_indices=exclude_indices,
        )
        neighbor_indices = np.empty((focus_indices.size, args.neighbors), dtype=int)
        neighbor_distances = np.empty((focus_indices.size, args.neighbors), dtype=float)
        for row_id, sample_index in enumerate(focus_indices):
            keep = dataset.episode_id[raw_indices[row_id]] != dataset.episode_id[sample_index]
            kept_indices = raw_indices[row_id][keep]
            kept_distances = raw_distances[row_id][keep]
            if kept_indices.size < args.neighbors:
                kept_indices = raw_indices[row_id][: args.neighbors]
                kept_distances = raw_distances[row_id][: args.neighbors]
            neighbor_indices[row_id] = kept_indices[: args.neighbors]
            neighbor_distances[row_id] = kept_distances[: args.neighbors]

    args.output.mkdir(parents=True, exist_ok=False)
    _write_focus_rows(args.output / "focus_episode_states.csv", dataset, focus_indices, neighbor_indices, neighbor_distances)
    _write_neighbor_rows(args.output / "nearest_neighbors.csv", dataset, focus_indices, neighbor_indices, neighbor_distances)
    episode_rows = _episode_force_summary(dataset)
    with (args.output / "episode_force_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)

    label_summary = _label_consistency_summary(dataset, focus_indices, neighbor_indices, neighbor_distances)
    separability = _feature_separability_summary(
        dataset,
        x_norm,
        safe_force_threshold=args.safe_force_threshold,
        high_force_threshold=args.high_force_threshold,
        contact_only=not args.separability_all_samples,
        k=args.separability_neighbors,
        block_size=args.block_size,
    )
    summary = {
        "dataset": str(args.dataset),
        "bc_policy": str(args.bc_policy) if args.bc_policy is not None else None,
        "normalization_source": normalization_source,
        "metadata": {
            "scene": dataset.metadata.get("scene"),
            "setting_id": dataset.metadata.get("setting_id") or dataset.metadata.get("difficulty"),
            "seed": dataset.metadata.get("seed"),
            "num_episodes": dataset.metadata.get("num_episodes"),
            "num_samples": dataset.metadata.get("num_samples"),
            "sample_stride": dataset.metadata.get("sample_stride"),
            "residual_dim": dataset.metadata.get("residual_dim"),
        },
        "task_state_fields": list(TASK_STATE_FIELDS),
        "focus_episodes": focus_episode_ids,
        "global_force": {"stats": _stats(dataset.normal_force), "percentiles": _percentiles(dataset.normal_force)},
        "global_label_norm": {
            "stats": _stats(np.linalg.norm(dataset.residual_label, axis=1)),
            "percentiles": _percentiles(np.linalg.norm(dataset.residual_label, axis=1)),
        },
        "label_consistency": label_summary,
        "feature_separability": separability,
        "top_dataset_force_episodes": sorted(episode_rows, key=lambda row: float(row["max_normal_force"]), reverse=True)[:20],
    }
    (args.output / "label_consistency_summary.json").write_text(
        json.dumps(label_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "feature_separability_summary.json").write_text(
        json.dumps(separability, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _maybe_write_plots(args.output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
