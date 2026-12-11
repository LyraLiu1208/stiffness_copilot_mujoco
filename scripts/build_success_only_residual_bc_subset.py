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

from stiffness_copilot_mujoco.episodes import load_episode_specs_jsonl, write_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.learning.frozen_train_val_split import FrozenTrainValSplit, load_frozen_train_val_split  # noqa: E402


EPISODE_LEVEL_KEYS = {
    "episode_summary_id",
    "episode_success",
    "episode_final_depth",
    "episode_final_lateral_error",
    "episode_max_normal_force",
    "episode_contact_count",
    "episode_contact_onset_step",
    "episode_perturbation",
    "episode_command_xy_offset",
    "episode_trajectory_family_id",
    "episode_trajectory_parameters",
}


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


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _select_episode_ids(rows: list[dict[str, Any]], *, max_episodes: int | None) -> list[int]:
    selected = [
        int(row["episode_id"])
        for row in rows
        if _as_bool(row.get("success", False)) and _as_bool(row.get("label_eligible", True))
    ]
    selected = sorted(set(selected))
    if max_episodes is not None:
        selected = selected[: int(max_episodes)]
    return selected


def _subset_npz(
    input_npz: Path,
    output_npz: Path,
    selected_ids: list[int],
    *,
    split_seed: int,
    source_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    with np.load(input_npz, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        arrays = {key: np.asarray(data[key]) for key in data.files if key != "metadata"}
        source_train_ids = np.asarray(data["train_episode_ids"], dtype=np.int64)
        source_val_ids = np.asarray(data["val_episode_ids"], dtype=np.int64)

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

    selected_episode_summary_ids = [int(episode_summary_ids[idx]) for idx in selected_episode_indices]

    output_arrays: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if key == "train_episode_ids" or key == "val_episode_ids":
            continue
        if key in EPISODE_LEVEL_KEYS:
            output_arrays[key] = np.asarray(value)[selected_episode_indices]
            continue
        if value.ndim >= 1 and value.shape[0] == sample_episode_ids.shape[0]:
            output_arrays[key] = np.asarray(value)[sample_mask]
            continue
        if value.ndim >= 1 and value.shape[0] == episode_summary_ids.shape[0]:
            output_arrays[key] = np.asarray(value)[selected_episode_indices]
            continue
        output_arrays[key] = np.asarray(value)

    train_ids = np.asarray([eid for eid in source_train_ids.tolist() if eid in selected_set], dtype=np.int64)
    val_ids = np.asarray([eid for eid in source_val_ids.tolist() if eid in selected_set], dtype=np.int64)
    if train_ids.size == 0 or val_ids.size == 0:
        rng = np.random.default_rng(split_seed)
        shuffled = np.asarray(selected_ids, dtype=np.int64).copy()
        rng.shuffle(shuffled)
        split = max(1, int(round(0.8 * shuffled.size)))
        train_ids = np.sort(shuffled[:split])
        val_ids = np.sort(shuffled[split:])
        if val_ids.size == 0:
            val_ids = train_ids[-1:]
            train_ids = train_ids[:-1]
    output_arrays["train_episode_ids"] = train_ids
    output_arrays["val_episode_ids"] = val_ids

    new_metadata = dict(metadata)
    new_metadata.update(
        {
            "dataset_path": str(output_npz),
            "raw_source_dataset": str(input_npz),
            "selection_mode": "success_only",
            "selected_episode_ids": selected_ids,
            "selected_episode_count": int(len(selected_ids)),
            "source_episode_count": int(len(episode_summary_ids)),
            "source_success_count": int(sum(_as_bool(row.get("success", False)) for row in source_rows)),
            "source_success_rate": float(sum(_as_bool(row.get("success", False)) for row in source_rows))
            / float(max(len(source_rows), 1)),
            "selection_filter": {
                "mode": "success_only",
                "require_success": True,
                "require_label_eligible": True,
                "max_episodes": int(len(selected_ids)),
                "split_seed": int(split_seed),
            },
            "num_episodes": int(len(selected_episode_summary_ids)),
            "num_samples": int(np.count_nonzero(sample_mask)),
            "train_episode_ids": train_ids.tolist(),
            "val_episode_ids": val_ids.tolist(),
        }
    )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, metadata=json.dumps(new_metadata, sort_keys=True), **output_arrays)
    return new_metadata


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_filtered_csv(source_csv: Path, output_csv: Path, selected_ids: set[int]) -> None:
    rows = _load_csv_rows(source_csv)
    filtered = [row for row in rows if int(row["episode_id"]) in selected_ids]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(filtered)


def _write_filtered_episode_specs(source_jsonl: Path, output_jsonl: Path, selected_ids: set[int]) -> None:
    specs = load_episode_specs_jsonl(source_jsonl)
    filtered = [spec for spec in specs if int(spec.episode_id) in selected_ids]
    write_episode_specs_jsonl(output_jsonl, filtered)


def _write_filtered_split(source_split: Path, output_split: Path, output_dataset: Path, selected_ids: set[int], *, split_seed: int) -> None:
    split = load_frozen_train_val_split(source_split)
    train_ids = np.asarray([eid for eid in split.train_episode_ids.tolist() if eid in selected_ids], dtype=np.int64)
    val_ids = np.asarray([eid for eid in split.val_episode_ids.tolist() if eid in selected_ids], dtype=np.int64)
    if train_ids.size == 0 or val_ids.size == 0:
        rng = np.random.default_rng(split_seed)
        shuffled = np.asarray(sorted(selected_ids), dtype=np.int64)
        rng.shuffle(shuffled)
        split_index = max(1, int(round(0.8 * shuffled.size)))
        train_ids = np.sort(shuffled[:split_index])
        val_ids = np.sort(shuffled[split_index:])
        if val_ids.size == 0:
            val_ids = train_ids[-1:]
            train_ids = train_ids[:-1]
    FrozenTrainValSplit(
        dataset_path=str(output_dataset),
        collection_seed=int(split.collection_seed),
        split_seed=int(split.split_seed if split.split_seed else split_seed),
        train_episode_ids=train_ids,
        val_episode_ids=val_ids,
        metadata={
            "selection_mode": "success_only",
            "source_split_path": str(source_split),
        },
    ).write(output_split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a success-only subset from an existing residual BC dataset.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int, default=80)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args(argv)

    input_root = args.input_root
    output_root = args.output_root
    input_npz = input_root / "eligible_residual_bc.npz"
    input_csv = input_root / "episodes.csv"
    input_specs = input_root / "episode_specs.jsonl"
    input_frozen_specs = input_root / "frozen_paired_episode_specs.jsonl"
    input_split = input_root / "frozen_train_val_split.json"
    input_summary = input_root / "collection_summary.json"
    if not input_npz.exists():
        raise FileNotFoundError(f"Missing eligible dataset: {input_npz}")
    if not input_csv.exists():
        raise FileNotFoundError(f"Missing episode CSV: {input_csv}")
    if not input_specs.exists():
        raise FileNotFoundError(f"Missing episode specs: {input_specs}")
    if not input_frozen_specs.exists():
        raise FileNotFoundError(f"Missing frozen paired episode specs: {input_frozen_specs}")
    if not input_split.exists():
        raise FileNotFoundError(f"Missing frozen split: {input_split}")

    rows = _load_csv_rows(input_csv)
    selected_ids = _select_episode_ids(rows, max_episodes=args.max_episodes)
    selected_set = set(selected_ids)
    if not selected_ids:
        raise ValueError(f"No success-only episodes found under {input_root}.")

    output_root.mkdir(parents=True, exist_ok=True)
    output_npz = output_root / "eligible_residual_bc.npz"
    output_csv = output_root / "episodes.csv"
    output_specs = output_root / "episode_specs.jsonl"
    output_frozen_specs = output_root / "frozen_paired_episode_specs.jsonl"
    output_split = output_root / "frozen_train_val_split.json"
    output_summary = output_root / "collection_summary.json"

    new_metadata = _subset_npz(input_npz, output_npz, selected_ids, split_seed=args.split_seed, source_rows=rows)
    _write_filtered_csv(input_csv, output_csv, selected_set)
    _write_filtered_episode_specs(input_specs, output_specs, selected_set)
    _write_filtered_episode_specs(input_frozen_specs, output_frozen_specs, selected_set)
    _write_filtered_split(input_split, output_split, output_npz, selected_set, split_seed=args.split_seed)

    source_summary = _load_json(input_summary)
    filtered_summary = dict(source_summary)
    filtered_summary.update(
        {
            "selection_mode": "success_only",
            "selected_episode_ids": selected_ids,
            "selected_episode_count": int(len(selected_ids)),
            "output_dataset": str(output_npz),
            "output_root": str(output_root),
            "source_root": str(input_root),
            "metadata": {
                "selected_episode_count": int(len(selected_ids)),
                "num_episodes": int(new_metadata.get("num_episodes", len(selected_ids))),
                "num_samples": int(new_metadata.get("num_samples", 0)),
            },
        }
    )
    output_summary.write_text(json.dumps(filtered_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(
        {
            "input_root": str(input_root),
            "output_root": str(output_root),
            "selected_episode_count": int(len(selected_ids)),
            "selected_episode_ids": selected_ids,
        },
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
