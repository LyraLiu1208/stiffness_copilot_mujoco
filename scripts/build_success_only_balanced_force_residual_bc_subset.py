from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_success_only_contact_rich_residual_bc_subset import (  # noqa: E402
    TRAJECTORY_FAMILIES,
    _as_bool,
    _as_float,
    _as_int,
    _load_csv_rows,
    _load_json,
    _write_csv,
    _write_json,
)
from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl, write_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.learning.frozen_train_val_split import FrozenTrainValSplit, load_frozen_train_val_split  # noqa: E402


SELECTION_MODE = "success_only_balanced_force_v1"
DEFAULT_FORCE_SCORE_METRIC = "sampled_max_force"


def _candidate_rows(
    rows: list[dict[str, Any]],
    *,
    require_success: bool,
    require_label_eligible: bool,
    min_full_step_max_force: float,
    min_sampled_max_force: float,
    min_contact_count: int,
    min_contact_fraction: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        if require_success and not _as_bool(row.get("success", False)):
            continue
        if require_label_eligible and not _as_bool(row.get("label_eligible", True)):
            continue
        if _as_float(row, "full_step_max_force") < min_full_step_max_force:
            continue
        if _as_float(row, "sampled_max_force") < min_sampled_max_force:
            continue
        if _as_int(row, "contact_count") < min_contact_count:
            continue
        sample_count = max(_as_int(row, "sample_count", 1), 1)
        contact_fraction = _as_int(row, "contact_count") / float(sample_count)
        if contact_fraction < min_contact_fraction:
            continue
        selected.append(row)
    return selected


def _force_score(row: dict[str, Any], metric: str) -> float:
    if metric not in {"sampled_max_force", "full_step_max_force", "capture_ratio"}:
        raise ValueError(f"Unsupported force score metric {metric!r}.")
    return _as_float(row, metric)


def _family_order(rows: list[dict[str, Any]]) -> list[str]:
    present = {str(row.get("trajectory_family") or "unknown") for row in rows}
    ordered = [family for family in TRAJECTORY_FAMILIES if family in present]
    extra = sorted(present - set(TRAJECTORY_FAMILIES))
    ordered.extend(extra)
    return ordered


def _balanced_select_episode_ids(
    rows: list[dict[str, Any]],
    *,
    max_episodes: int,
    min_per_family: int,
    num_force_bins: int,
    force_score_metric: str,
    trim_low_percentile: float,
    trim_high_percentile: float,
    require_success: bool,
    require_label_eligible: bool,
    min_full_step_max_force: float,
    min_sampled_max_force: float,
    min_contact_count: int,
    min_contact_fraction: float,
) -> tuple[list[int], dict[str, Any]]:
    candidates = _candidate_rows(
        rows,
        require_success=require_success,
        require_label_eligible=require_label_eligible,
        min_full_step_max_force=min_full_step_max_force,
        min_sampled_max_force=min_sampled_max_force,
        min_contact_count=min_contact_count,
        min_contact_fraction=min_contact_fraction,
    )
    if not candidates:
        return [], {
            "candidate_count": 0,
            "trimmed_candidate_count": 0,
            "selected_episode_count": 0,
            "force_bin_edges": [],
            "force_bin_targets": [],
            "force_bin_counts": [],
            "force_bin_remaining_counts": [],
            "trim_low_percentile": float(trim_low_percentile),
            "trim_high_percentile": float(trim_high_percentile),
        }

    candidate_scores = np.asarray([_force_score(row, force_score_metric) for row in candidates], dtype=float)
    low_cut = float(np.percentile(candidate_scores, trim_low_percentile)) if trim_low_percentile > 0.0 else float(np.min(candidate_scores))
    high_cut = float(np.percentile(candidate_scores, trim_high_percentile)) if trim_high_percentile < 100.0 else float(np.max(candidate_scores))
    trimmed = [row for row in candidates if low_cut <= _force_score(row, force_score_metric) <= high_cut]
    if not trimmed:
        trimmed = candidates
        low_cut = float(np.min(candidate_scores))
        high_cut = float(np.max(candidate_scores))

    trimmed_scores = np.asarray([_force_score(row, force_score_metric) for row in trimmed], dtype=float)
    if trimmed_scores.size == 0:
        return [], {
            "candidate_count": int(len(candidates)),
            "trimmed_candidate_count": 0,
            "selected_episode_count": 0,
            "force_bin_edges": [],
            "force_bin_targets": [],
            "force_bin_counts": [],
            "force_bin_remaining_counts": [],
            "trim_low_percentile": float(trim_low_percentile),
            "trim_high_percentile": float(trim_high_percentile),
        }

    effective_bins = int(max(1, min(num_force_bins, trimmed_scores.size, max_episodes)))
    if trimmed_scores.size == 1:
        bin_edges = np.asarray([trimmed_scores[0] - 1e-9, trimmed_scores[0] + 1e-9], dtype=float)
    else:
        quantiles = np.linspace(0.0, 1.0, effective_bins + 1)
        bin_edges = np.unique(np.quantile(trimmed_scores, quantiles))
        if bin_edges.size < 2:
            bin_edges = np.asarray([float(np.min(trimmed_scores)) - 1e-9, float(np.max(trimmed_scores)) + 1e-9], dtype=float)

    if bin_edges.size < 2:
        bin_edges = np.asarray([float(np.min(trimmed_scores)) - 1e-9, float(np.max(trimmed_scores)) + 1e-9], dtype=float)

    internal_edges = bin_edges[1:-1]
    row_bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    row_scores: dict[int, float] = {}
    for row in trimmed:
        score = _force_score(row, force_score_metric)
        bin_idx = int(np.digitize(score, internal_edges, right=True))
        row_bins[bin_idx].append(row)
        row_scores[int(_as_int(row, "episode_id"))] = score

    bin_count = max(1, int(bin_edges.size - 1))
    family_order = _family_order(trimmed)
    bin_centers = []
    sorted_rows_by_bin: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for bin_idx in range(bin_count):
        rows_in_bin = row_bins.get(bin_idx, [])
        if rows_in_bin:
            scores_in_bin = np.asarray([_force_score(row, force_score_metric) for row in rows_in_bin], dtype=float)
            center = float(np.median(scores_in_bin))
        else:
            center = float(0.5 * (bin_edges[min(bin_idx, bin_edges.size - 2)] + bin_edges[min(bin_idx + 1, bin_edges.size - 1)]))
        bin_centers.append(center)
        family_map: dict[str, list[dict[str, Any]]] = {}
        for family in family_order:
            family_rows = [row for row in rows_in_bin if str(row.get("trajectory_family") or "unknown") == family]
            family_rows.sort(
                key=lambda row: (
                    abs(_force_score(row, force_score_metric) - center),
                    -_as_int(row, "contact_count"),
                    -_as_float(row, "capture_ratio"),
                    _as_int(row, "episode_id"),
                )
            )
            family_map[family] = family_rows
        sorted_rows_by_bin[bin_idx] = family_map

    def _allocate_targets(total: int, bins: int) -> list[int]:
        base = total // bins
        remainder = total % bins
        return [base + (1 if idx < remainder else 0) for idx in range(bins)]

    bin_targets = _allocate_targets(max_episodes, bin_count)
    bin_counts = [0 for _ in range(bin_count)]
    family_cursor = [0 for _ in range(bin_count)]
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()

    def _pick_from_bin(bin_idx: int) -> dict[str, Any] | None:
        family_map = sorted_rows_by_bin.get(bin_idx, {})
        if not family_map:
            return None
        for offset in range(len(family_order)):
            family = family_order[(family_cursor[bin_idx] + offset) % len(family_order)]
            bucket = family_map.get(family, [])
            while bucket and _as_int(bucket[0], "episode_id") in selected_ids:
                bucket.pop(0)
            if bucket:
                family_cursor[bin_idx] = (family_cursor[bin_idx] + offset + 1) % len(family_order)
                return bucket.pop(0)
        return None

    while len(selected) < max_episodes:
        progress = False
        for bin_idx in range(bin_count):
            if len(selected) >= max_episodes:
                break
            if bin_counts[bin_idx] >= bin_targets[bin_idx]:
                continue
            row = _pick_from_bin(bin_idx)
            if row is None:
                continue
            episode_id = _as_int(row, "episode_id")
            if episode_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(episode_id)
            bin_counts[bin_idx] += 1
            progress = True
        if not progress:
            break

    if len(selected) < max_episodes:
        remaining = [row for row in trimmed if _as_int(row, "episode_id") not in selected_ids]
        remaining.sort(
            key=lambda row: (
                int(np.digitize(_force_score(row, force_score_metric), internal_edges, right=True)),
                abs(_force_score(row, force_score_metric) - bin_centers[int(np.digitize(_force_score(row, force_score_metric), internal_edges, right=True))]),
                -_as_int(row, "contact_count"),
                -_as_float(row, "capture_ratio"),
                _as_int(row, "episode_id"),
            )
        )
        for row in remaining:
            if len(selected) >= max_episodes:
                break
            episode_id = _as_int(row, "episode_id")
            if episode_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(episode_id)

    selected.sort(key=lambda row: _as_int(row, "episode_id"))
    summary = {
        "candidate_count": int(len(candidates)),
        "trimmed_candidate_count": int(len(trimmed)),
        "selected_episode_count": int(len(selected)),
        "force_score_metric": force_score_metric,
        "trim_low_percentile": float(trim_low_percentile),
        "trim_high_percentile": float(trim_high_percentile),
        "trim_low_cut": float(low_cut),
        "trim_high_cut": float(high_cut),
        "force_bin_edges": [float(value) for value in bin_edges.tolist()],
        "force_bin_targets": [int(value) for value in bin_targets],
        "force_bin_counts": [int(value) for value in bin_counts],
        "force_bin_remaining_counts": [
            int(sum(len(bucket) for bucket in sorted_rows_by_bin.get(bin_idx, {}).values()))
            for bin_idx in range(bin_count)
        ],
        "family_order": family_order,
        "selected_family_counts": {
            family: int(sum(1 for row in selected if str(row.get("trajectory_family") or "unknown") == family))
            for family in family_order
        },
        "selected_force_score_min": float(np.min([_force_score(row, force_score_metric) for row in selected])) if selected else None,
        "selected_force_score_mean": float(np.mean([_force_score(row, force_score_metric) for row in selected])) if selected else None,
        "selected_force_score_median": float(np.median([_force_score(row, force_score_metric) for row in selected])) if selected else None,
        "selected_force_score_p90": float(np.percentile([_force_score(row, force_score_metric) for row in selected], 90)) if selected else None,
        "selected_force_score_max": float(np.max([_force_score(row, force_score_metric) for row in selected])) if selected else None,
    }
    return [_as_int(row, "episode_id") for row in selected], summary


def _subset_raw_npz_balanced(
    input_npz: Path,
    output_npz: Path,
    selected_ids: list[int],
    *,
    source_split_path: Path,
    output_split_path: Path,
    output_episode_specs_path: Path,
    output_frozen_specs_path: Path,
    source_rows: list[dict[str, Any]],
    selection_summary: dict[str, Any],
) -> dict[str, Any]:
    with np.load(input_npz, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        arrays = {key: np.asarray(data[key]) for key in data.files if key != "metadata"}

    if "episode_id" not in arrays or "episode_summary_id" not in arrays:
        raise KeyError(f"{input_npz} is missing required episode indexing arrays.")

    sample_episode_ids = np.asarray(arrays["episode_id"], dtype=np.int64)
    episode_summary_ids = np.asarray(arrays["episode_summary_id"], dtype=np.int64)
    selected_set = set(int(value) for value in selected_ids)
    sample_mask = np.isin(sample_episode_ids, np.asarray(selected_ids, dtype=np.int64))
    episode_index_by_id = {int(eid): idx for idx, eid in enumerate(episode_summary_ids.tolist())}
    selected_episode_indices = [episode_index_by_id[eid] for eid in selected_ids if eid in episode_index_by_id]

    if not selected_episode_indices:
        raise ValueError(f"No selected episode ids were present in {input_npz}.")

    output_arrays: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if key in {"train_episode_ids", "val_episode_ids"}:
            continue
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] == sample_episode_ids.shape[0]:
            output_arrays[key] = arr[sample_mask]
            continue
        if arr.ndim >= 1 and arr.shape[0] == episode_summary_ids.shape[0]:
            output_arrays[key] = arr[selected_episode_indices]
            continue
        output_arrays[key] = arr

    if source_split_path.exists():
        split = load_frozen_train_val_split(source_split_path)
        train_ids = np.asarray([eid for eid in split.train_episode_ids.tolist() if eid in selected_set], dtype=np.int64)
        val_ids = np.asarray([eid for eid in split.val_episode_ids.tolist() if eid in selected_set], dtype=np.int64)
        split_seed = int(split.split_seed)
        collection_seed = int(split.collection_seed)
    else:
        train_ids = np.asarray([], dtype=np.int64)
        val_ids = np.asarray([], dtype=np.int64)
        split_seed = 0
        collection_seed = int(metadata.get("collection_seed", 0))

    if train_ids.size == 0 or val_ids.size == 0:
        rng = np.random.default_rng(split_seed)
        shuffled = np.asarray(selected_ids, dtype=np.int64).copy()
        rng.shuffle(shuffled)
        split_index = max(1, int(round(0.8 * shuffled.size)))
        train_ids = np.sort(shuffled[:split_index])
        val_ids = np.sort(shuffled[split_index:])
        if val_ids.size == 0:
            val_ids = train_ids[-1:]
            train_ids = train_ids[:-1]

    eligible_dataset_path = output_npz.parent / "eligible_residual_bc.npz"
    output_arrays["train_episode_ids"] = train_ids
    output_arrays["val_episode_ids"] = val_ids

    new_metadata = dict(metadata)
    new_metadata.update(
        {
            "dataset_path": str(output_npz),
            "raw_source_dataset": str(input_npz),
            "selection_mode": SELECTION_MODE,
            "selection_filter": {
                "require_success": True,
                "require_label_eligible": True,
                "max_episodes": int(len(selected_ids)),
            },
            "selection_summary": selection_summary,
            "selected_episode_ids": selected_ids,
            "selected_episode_count": int(len(selected_ids)),
            "source_episode_count": int(len(episode_summary_ids)),
            "source_success_count": int(sum(_as_bool(row.get("success", False)) for row in source_rows)),
            "source_success_rate": float(sum(_as_bool(row.get("success", False)) for row in source_rows))
            / float(max(len(source_rows), 1)),
            "num_episodes": int(len(selected_ids)),
            "num_samples": int(np.count_nonzero(sample_mask)),
            "train_episode_ids": train_ids.tolist(),
            "val_episode_ids": val_ids.tolist(),
            "episode_specs_path": str(output_episode_specs_path),
            "frozen_paired_episode_specs_path": str(output_frozen_specs_path),
            "frozen_train_val_split_path": str(output_split_path),
            "selection_summary_path": str(output_npz.parent / "selection_summary.json"),
            "eligible_dataset": str(eligible_dataset_path),
        }
    )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, metadata=json.dumps(new_metadata, sort_keys=True), **output_arrays)
    return new_metadata


def _write_filtered_split(
    output_split: Path,
    *,
    dataset_path: Path,
    collection_seed: int,
    split_seed: int,
    train_episode_ids: np.ndarray,
    val_episode_ids: np.ndarray,
    source_split_path: Path | None,
) -> None:
    FrozenTrainValSplit(
        dataset_path=str(dataset_path),
        collection_seed=int(collection_seed),
        split_seed=int(split_seed),
        train_episode_ids=np.asarray(train_episode_ids, dtype=np.int64),
        val_episode_ids=np.asarray(val_episode_ids, dtype=np.int64),
        metadata={
            "selection_mode": SELECTION_MODE,
            "source_split_path": None if source_split_path is None else str(source_split_path),
        },
    ).write(output_split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a balanced success-only subset from a success-only Track A collection root."
    )
    parser.add_argument("--input-root", type=Path, required=True, help="Collection scene root containing raw_collection.npz.")
    parser.add_argument("--output-root", type=Path, required=True, help="Output scene root for the balanced build input.")
    parser.add_argument("--max-episodes", type=int, default=120, help="Maximum episode count to keep.")
    parser.add_argument("--min-per-family", type=int, default=1, help="Minimum retained episodes per trajectory family when available.")
    parser.add_argument("--num-force-bins", type=int, default=5, help="Number of force bins used for balanced coverage.")
    parser.add_argument(
        "--force-score-metric",
        choices=("sampled_max_force", "full_step_max_force", "capture_ratio"),
        default=DEFAULT_FORCE_SCORE_METRIC,
        help="Episode metric used to form force bins and trim outliers.",
    )
    parser.add_argument("--trim-low-percentile", type=float, default=0.0)
    parser.add_argument("--trim-high-percentile", type=float, default=97.5)
    parser.add_argument("--min-full-step-max-force", type=float, default=0.0)
    parser.add_argument("--min-sampled-max-force", type=float, default=0.0)
    parser.add_argument("--min-contact-count", type=int, default=1)
    parser.add_argument("--min-contact-fraction", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    input_root = args.input_root
    output_root = args.output_root
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output root already exists: {output_root}. Use --overwrite to replace it.")
        shutil.rmtree(output_root)

    input_npz = input_root / "raw_collection.npz"
    input_csv = input_root / "episodes.csv"
    input_specs = input_root / "episode_specs.jsonl"
    input_frozen_specs = input_root / "frozen_paired_episode_specs.jsonl"
    input_split = input_root / "frozen_train_val_split.json"
    input_summary = input_root / "collection_summary.json"
    input_metadata = input_root / "collection_metadata.json"
    if not input_npz.exists():
        raise FileNotFoundError(f"Missing raw collection dataset: {input_npz}")
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing episode CSV: {input_csv}")
    if not input_specs.exists():
        raise FileNotFoundError(f"Missing episode specs: {input_specs}")
    if not input_frozen_specs.exists():
        raise FileNotFoundError(f"Missing frozen paired episode specs: {input_frozen_specs}")
    if not input_split.exists():
        raise FileNotFoundError(f"Missing frozen split: {input_split}")

    rows = _load_csv_rows(input_csv)
    selected_ids, selection_summary = _balanced_select_episode_ids(
        rows,
        max_episodes=args.max_episodes,
        min_per_family=args.min_per_family,
        num_force_bins=args.num_force_bins,
        force_score_metric=args.force_score_metric,
        trim_low_percentile=args.trim_low_percentile,
        trim_high_percentile=args.trim_high_percentile,
        require_success=True,
        require_label_eligible=True,
        min_full_step_max_force=args.min_full_step_max_force,
        min_sampled_max_force=args.min_sampled_max_force,
        min_contact_count=args.min_contact_count,
        min_contact_fraction=args.min_contact_fraction,
    )
    if not selected_ids:
        raise ValueError(f"No balanced success-only episodes found under {input_root}.")

    output_root.mkdir(parents=True, exist_ok=True)
    output_npz = output_root / "raw_collection.npz"
    output_csv = output_root / "episodes.csv"
    output_specs = output_root / "episode_specs.jsonl"
    output_frozen_specs = output_root / "frozen_paired_episode_specs.jsonl"
    output_split = output_root / "frozen_train_val_split.json"
    output_summary = output_root / "collection_summary.json"
    output_selection_summary = output_root / "selection_summary.json"
    output_metadata_path = output_root / "collection_metadata.json"

    new_metadata = _subset_raw_npz_balanced(
        input_npz,
        output_npz,
        selected_ids,
        source_split_path=input_split,
        output_split_path=output_split,
        output_episode_specs_path=output_specs,
        output_frozen_specs_path=output_frozen_specs,
        source_rows=rows,
        selection_summary=selection_summary,
    )

    selected_set = set(selected_ids)
    _write_csv(output_csv, [row for row in rows if _as_int(row, "episode_id") in selected_set])
    write_episode_specs_jsonl(output_specs, [spec for spec in load_episode_specs_jsonl(input_specs) if int(spec.episode_id) in selected_set])
    write_episode_specs_jsonl(output_frozen_specs, [spec for spec in load_episode_specs_jsonl(input_frozen_specs) if int(spec.episode_id) in selected_set])

    source_split = load_frozen_train_val_split(input_split)
    _write_filtered_split(
        output_split,
        dataset_path=output_root / "eligible_residual_bc.npz",
        collection_seed=int(source_split.collection_seed),
        split_seed=int(source_split.split_seed if source_split.split_seed else args.split_seed),
        train_episode_ids=np.asarray([eid for eid in source_split.train_episode_ids.tolist() if eid in selected_set], dtype=np.int64),
        val_episode_ids=np.asarray([eid for eid in source_split.val_episode_ids.tolist() if eid in selected_set], dtype=np.int64),
        source_split_path=input_split,
    )

    source_summary = _load_json(input_summary)
    source_metadata = _load_json(input_metadata)
    selected_rows = [row for row in rows if _as_int(row, "episode_id") in selected_set]
    selected_force_values = np.asarray([_force_score(row, args.force_score_metric) for row in selected_rows], dtype=float)
    selected_full_force_values = np.asarray([_as_float(row, "full_step_max_force") for row in selected_rows], dtype=float)
    selected_sampled_force_values = np.asarray([_as_float(row, "sampled_max_force") for row in selected_rows], dtype=float)
    selected_contact_counts = np.asarray([_as_int(row, "contact_count") for row in selected_rows], dtype=float)
    source_family_order = _family_order(rows)
    selected_family_counts = {
        family: int(sum(1 for row in selected_rows if str(row.get("trajectory_family") or "unknown") == family))
        for family in source_family_order
    }

    summary = {
        "status": "passed",
        "selection_mode": SELECTION_MODE,
        "force_score_metric": args.force_score_metric,
        "source_root": str(input_root),
        "output_root": str(output_root),
        "source_collection_summary": str(input_summary),
        "source_collection_metadata": str(input_metadata),
        "source_episode_count": int(len(rows)),
        "source_candidate_count": int(len(_candidate_rows(
            rows,
            require_success=True,
            require_label_eligible=True,
            min_full_step_max_force=args.min_full_step_max_force,
            min_sampled_max_force=args.min_sampled_max_force,
            min_contact_count=args.min_contact_count,
            min_contact_fraction=args.min_contact_fraction,
        ))),
        "selected_episode_count": int(len(selected_ids)),
        "selected_episode_ids": selected_ids,
        "selected_family_counts": selected_family_counts,
        "selection_filter": {
            "require_success": True,
            "require_label_eligible": True,
            "min_full_step_max_force": float(args.min_full_step_max_force),
            "min_sampled_max_force": float(args.min_sampled_max_force),
            "min_contact_count": int(args.min_contact_count),
            "min_contact_fraction": float(args.min_contact_fraction),
            "max_episodes": int(args.max_episodes),
            "min_per_family": int(args.min_per_family),
            "num_force_bins": int(args.num_force_bins),
            "trim_low_percentile": float(args.trim_low_percentile),
            "trim_high_percentile": float(args.trim_high_percentile),
        },
        "selection_summary": selection_summary,
        "ranking_summary": {
            "metric": args.force_score_metric,
            "selected_metric_min": float(np.min(selected_force_values)) if selected_force_values.size else None,
            "selected_metric_mean": float(np.mean(selected_force_values)) if selected_force_values.size else None,
            "selected_metric_median": float(np.median(selected_force_values)) if selected_force_values.size else None,
            "selected_metric_p90": float(np.percentile(selected_force_values, 90)) if selected_force_values.size else None,
            "selected_metric_max": float(np.max(selected_force_values)) if selected_force_values.size else None,
            "selected_full_step_max_force_mean": float(np.mean(selected_full_force_values)) if selected_full_force_values.size else None,
            "selected_sampled_max_force_mean": float(np.mean(selected_sampled_force_values)) if selected_sampled_force_values.size else None,
            "selected_contact_count_mean": float(np.mean(selected_contact_counts)) if selected_contact_counts.size else None,
        },
        "output_files": {
            "raw_dataset": str(output_npz),
            "episodes_csv": str(output_csv),
            "episode_specs": str(output_specs),
            "frozen_paired_episode_specs": str(output_frozen_specs),
            "frozen_train_val_split": str(output_split),
            "collection_summary": str(output_summary),
            "selection_summary": str(output_selection_summary),
            "collection_metadata": str(output_metadata_path),
        },
        "metadata": {
            "num_episodes": int(new_metadata.get("num_episodes", len(selected_ids))),
            "num_samples": int(new_metadata.get("num_samples", 0)),
            "collection_seed": source_metadata.get("collection_seed", source_split.collection_seed),
            "split_seed": source_split.split_seed,
        },
    }
    _write_json(output_selection_summary, summary)

    filtered_summary = dict(source_summary)
    filtered_summary.update(
        {
            "selection_mode": SELECTION_MODE,
            "force_score_metric": args.force_score_metric,
            "selected_episode_ids": selected_ids,
            "selected_episode_count": int(len(selected_ids)),
            "selected_family_counts": selected_family_counts,
            "selection_filter": summary["selection_filter"],
            "selection_summary": selection_summary,
            "ranking_summary": summary["ranking_summary"],
            "source_root": str(input_root),
            "output_root": str(output_root),
            "output_dataset": str(output_npz),
            "selection_summary_path": str(output_selection_summary),
            "metadata": {
                "selected_episode_count": int(len(selected_ids)),
                "num_episodes": int(new_metadata.get("num_episodes", len(selected_ids))),
                "num_samples": int(new_metadata.get("num_samples", 0)),
            },
        }
    )
    _write_json(output_summary, filtered_summary)
    output_metadata_path.write_text(json.dumps(new_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "input_root": str(input_root),
                "output_root": str(output_root),
                "selected_episode_count": int(len(selected_ids)),
                "selected_episode_ids": selected_ids,
                "selection_mode": SELECTION_MODE,
                "force_score_metric": args.force_score_metric,
                "selection_summary": selection_summary,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
