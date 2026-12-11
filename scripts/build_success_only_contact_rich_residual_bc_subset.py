from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl, write_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.learning.frozen_train_val_split import FrozenTrainValSplit, load_frozen_train_val_split  # noqa: E402


TRAJECTORY_FAMILIES = (
    "direct_insertion",
    "diagonal_insertion",
    "lateral_sweep_insertion",
    "arc_approach_insertion",
    "decaying_spiral_insertion",
)


def _json_ready(value: object) -> object:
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


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return True
        if text in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def _as_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value is None:
        return float(default)
    return float(value)


def _as_int(row: dict[str, Any], key: str, default: int = 0) -> int:
    value = row.get(key, default)
    if value is None:
        return int(default)
    return int(float(value))


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _score_row(row: dict[str, Any], metric: str) -> tuple[float, float, float, int]:
    if metric not in {"sampled_max_force", "full_step_max_force", "capture_ratio"}:
        raise ValueError(f"Unsupported ranking metric {metric!r}.")
    score = _as_float(row, metric)
    full_force = _as_float(row, "full_step_max_force")
    sampled_force = _as_float(row, "sampled_max_force")
    episode_id = _as_int(row, "episode_id")
    return score, full_force, sampled_force, episode_id


def _select_episode_ids(
    rows: list[dict[str, Any]],
    *,
    max_episodes: int,
    min_per_family: int,
    ranking_metric: str,
    require_success: bool,
    require_label_eligible: bool,
    min_full_step_max_force: float,
    min_sampled_max_force: float,
    min_contact_count: int,
    min_contact_fraction: float,
) -> list[int]:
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
        return []

    family_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        family_to_rows[str(row.get("trajectory_family") or "unknown")].append(row)

    family_order = [family for family in TRAJECTORY_FAMILIES if family in family_to_rows]
    extra_families = sorted(family for family in family_to_rows if family not in TRAJECTORY_FAMILIES)
    family_order.extend(extra_families)

    for family in family_order:
        family_to_rows[family] = sorted(
            family_to_rows[family],
            key=lambda row: _score_row(row, ranking_metric),
            reverse=True,
        )

    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    per_family_cursor = {family: 0 for family in family_order}

    first_pass = max(0, min(int(min_per_family), max_episodes))
    for family in family_order:
        if len(selected) >= max_episodes:
            break
        rows_for_family = family_to_rows[family]
        if not rows_for_family:
            continue
        take_count = min(first_pass, len(rows_for_family))
        if first_pass <= 0:
            take_count = 1
        for _ in range(take_count):
            if len(selected) >= max_episodes:
                break
            row = rows_for_family[per_family_cursor[family]]
            per_family_cursor[family] += 1
            episode_id = _as_int(row, "episode_id")
            if episode_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(episode_id)

    while len(selected) < max_episodes:
        added = False
        for family in family_order:
            rows_for_family = family_to_rows[family]
            idx = per_family_cursor[family]
            if idx >= len(rows_for_family):
                continue
            row = rows_for_family[idx]
            per_family_cursor[family] += 1
            episode_id = _as_int(row, "episode_id")
            if episode_id in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(episode_id)
            added = True
            if len(selected) >= max_episodes:
                break
        if not added:
            break

    selected_sorted = sorted(selected, key=lambda row: _as_int(row, "episode_id"))
    return [_as_int(row, "episode_id") for row in selected_sorted]


def _subset_raw_npz(
    input_npz: Path,
    output_npz: Path,
    selected_ids: list[int],
    *,
    source_split_path: Path,
    output_split_path: Path,
    output_episode_specs_path: Path,
    output_frozen_specs_path: Path,
    source_rows: list[dict[str, Any]],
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
        if key == "train_episode_ids" or key == "val_episode_ids":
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
            "selection_mode": "success_only_contact_rich",
            "selection_filter": {
                "require_success": True,
                "require_label_eligible": True,
                "max_episodes": int(len(selected_ids)),
            },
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
            "selection_mode": "success_only_contact_rich",
            "source_split_path": None if source_split_path is None else str(source_split_path),
        },
    ).write(output_split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a contact-rich success-only subset from a success-only Track A collection root."
    )
    parser.add_argument("--input-root", type=Path, required=True, help="Collection scene root containing raw_collection.npz.")
    parser.add_argument("--output-root", type=Path, required=True, help="Output scene root for the filtered build input.")
    parser.add_argument("--max-episodes", type=int, default=80, help="Maximum episode count to keep.")
    parser.add_argument("--min-per-family", type=int, default=1, help="Minimum retained episodes per trajectory family when available.")
    parser.add_argument(
        "--ranking-metric",
        choices=("sampled_max_force", "full_step_max_force", "capture_ratio"),
        default="sampled_max_force",
        help="Episode ranking metric used after threshold filtering.",
    )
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
    selected_ids = _select_episode_ids(
        rows,
        max_episodes=args.max_episodes,
        min_per_family=args.min_per_family,
        ranking_metric=args.ranking_metric,
        require_success=True,
        require_label_eligible=True,
        min_full_step_max_force=args.min_full_step_max_force,
        min_sampled_max_force=args.min_sampled_max_force,
        min_contact_count=args.min_contact_count,
        min_contact_fraction=args.min_contact_fraction,
    )
    if not selected_ids:
        raise ValueError(f"No contact-rich success-only episodes found under {input_root}.")

    output_root.mkdir(parents=True, exist_ok=True)
    output_npz = output_root / "raw_collection.npz"
    output_csv = output_root / "episodes.csv"
    output_specs = output_root / "episode_specs.jsonl"
    output_frozen_specs = output_root / "frozen_paired_episode_specs.jsonl"
    output_split = output_root / "frozen_train_val_split.json"
    output_summary = output_root / "collection_summary.json"
    output_selection_summary = output_root / "selection_summary.json"
    output_metadata_path = output_root / "collection_metadata.json"

    new_metadata = _subset_raw_npz(
        input_npz,
        output_npz,
        selected_ids,
        source_split_path=input_split,
        output_split_path=output_split,
        output_episode_specs_path=output_specs,
        output_frozen_specs_path=output_frozen_specs,
        source_rows=rows,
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
    selected_force_values = np.asarray([_as_float(row, args.ranking_metric) for row in selected_rows], dtype=float)
    selected_full_force_values = np.asarray([_as_float(row, "full_step_max_force") for row in selected_rows], dtype=float)
    selected_sampled_force_values = np.asarray([_as_float(row, "sampled_max_force") for row in selected_rows], dtype=float)
    selected_contact_counts = np.asarray([_as_int(row, "contact_count") for row in selected_rows], dtype=float)
    selected_family_counts = {
        family: int(sum(1 for row in selected_rows if str(row.get("trajectory_family") or "unknown") == family))
        for family in TRAJECTORY_FAMILIES
    }
    selected_family_counts.update(
        {
            family: int(sum(1 for row in selected_rows if str(row.get("trajectory_family") or "unknown") == family))
            for family in sorted(
                {str(row.get("trajectory_family") or "unknown") for row in selected_rows}
                - set(TRAJECTORY_FAMILIES)
            )
        }
    )

    summary = {
        "status": "passed",
        "selection_mode": "success_only_contact_rich",
        "ranking_metric": args.ranking_metric,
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
        },
        "ranking_summary": {
            "metric": args.ranking_metric,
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
            "selection_mode": "success_only_contact_rich",
            "ranking_metric": args.ranking_metric,
            "selected_episode_ids": selected_ids,
            "selected_episode_count": int(len(selected_ids)),
            "selected_family_counts": selected_family_counts,
            "selection_filter": summary["selection_filter"],
            "ranking_summary": summary["ranking_summary"],
            "source_root": str(input_root),
            "output_root": str(output_root),
            "output_dataset": str(output_npz),
            "selection_summary": str(output_selection_summary),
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
                "selection_mode": "success_only_contact_rich",
                "ranking_metric": args.ranking_metric,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
