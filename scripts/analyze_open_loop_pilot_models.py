from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_stiffness import (  # noqa: E402
    ResidualSPDStiffnessPolicy,
)


DEFAULT_DATASET = (
    ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc"
    / "circle_calibrated_v1_open_loop_pilot"
    / "circle_calibrated_v1_open_loop_80ep_seed2000"
    / "eligible_residual_bc.npz"
)
DEFAULT_MODEL_ROOT = (
    ROOT
    / "artifacts"
    / "models"
    / "residual_bc"
    / "circle_calibrated_v1_open_loop_pilot"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts"
    / "evaluations"
    / "track_a_circle_calibrated_v1_open_loop_pilot"
    / "training"
)
OLD_POLICY = ROOT / "artifacts" / "models" / "residual_bc" / "circle_medium_200ep_policy.npz"


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _predict(policy: ResidualSPDStiffnessPolicy, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.stack([policy.predict_group_delta_raw(row) for row in states])
    bounds = policy.base_spec.residual_bounds[None, :]
    bounded = bounds * np.tanh(raw / np.maximum(bounds, 1e-12))
    return raw, bounded


def _metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {"count": 0, "mae": None, "p95_abs_error": None, "prediction_mean": None}
    error = np.abs(prediction[mask] - target[mask])
    return {
        "count": count,
        "mae": float(np.mean(error)),
        "p95_abs_error": float(np.percentile(error, 95)),
        "prediction_mean": float(np.mean(prediction[mask])),
        "prediction_std": float(np.std(prediction[mask])),
        "target_mean": float(np.mean(target[mask])),
        "target_std": float(np.std(target[mask])),
    }


def _local_conflict_masks(
    states: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_mean = np.mean(states[train_mask], axis=0)
    train_std = np.std(states[train_mask], axis=0)
    train_std = np.where(train_std < 1e-8, 1.0, train_std)
    normalized = (states - train_mean[None, :]) / train_std[None, :]
    train_indices = np.flatnonzero(train_mask)
    val_indices = np.flatnonzero(val_mask)
    tree = cKDTree(normalized[train_indices])

    self_dist, self_local = tree.query(normalized[train_indices], k=33, workers=-1)
    self_neighbors = train_indices[np.atleast_2d(self_local)[:, 1:33]]
    train_range = np.ptp(labels[self_neighbors], axis=1)
    train_conflict = np.zeros(states.shape[0], dtype=bool)
    train_conflict[train_indices] = train_range > 0.02

    val_dist, val_local = tree.query(normalized[val_indices], k=32, workers=-1)
    val_neighbors = train_indices[np.atleast_2d(val_local)[:, :32]]
    val_range = np.ptp(labels[val_neighbors], axis=1)
    val_conflict = np.zeros(states.shape[0], dtype=bool)
    val_conflict[val_indices] = val_range > 0.02
    return train_conflict, val_conflict, {
        "train_high_conflict_fraction": float(np.mean(train_range > 0.02)),
        "validation_high_conflict_fraction": float(np.mean(val_range > 0.02)),
        "validation_neighbor_label_range_p95": float(np.percentile(val_range, 95)),
        "validation_neighbor_32_distance_p95": float(np.percentile(np.atleast_2d(val_dist)[:, -1], 95)),
    }


def analyze(
    *,
    dataset: Path,
    models: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(dataset, allow_pickle=False) as data:
        states = np.asarray(data["task_state"], dtype=float)
        labels = np.asarray(data["residual_group_target"], dtype=float)
        episode_id = np.asarray(data["episode_id"], dtype=np.int32)
        train_ids = np.asarray(data["train_episode_ids"], dtype=np.int32)
        val_ids = np.asarray(data["val_episode_ids"], dtype=np.int32)
        contact = np.asarray(data["contact_state"][:, 0] > 0.5, dtype=bool)
        family_id = np.asarray(data["trajectory_family_id"], dtype=np.int32)
        metadata = json.loads(str(data["metadata"]))

    train_mask = np.isin(episode_id, train_ids)
    val_mask = np.isin(episode_id, val_ids)
    train_conflict, val_conflict, conflict_summary = _local_conflict_masks(
        states,
        labels[:, 0],
        train_mask,
        val_mask,
    )
    high_conflict = train_conflict | val_conflict
    depth = states[:, 6]
    subset_masks = {
        "all": np.ones(states.shape[0], dtype=bool),
        "contact": contact,
        "non_contact": ~contact,
        "high_conflict": high_conflict,
        "low_conflict": ~high_conflict,
        "deep_insertion": contact & (depth >= 0.015) & (depth < 0.025),
        "end_hold": contact & (depth >= 0.025),
    }
    family_names = tuple(str(value) for value in metadata["trajectory_families"])
    for idx, name in enumerate(family_names):
        subset_masks[f"family:{name}"] = family_id == idx

    results: dict[str, Any] = {
        "dataset": str(dataset),
        "conflict_definition": "32 train-neighbor residual-label range > 0.02",
        "conflict_summary": conflict_summary,
        "models": {},
    }
    csv_rows: list[dict[str, Any]] = []
    for name, path in models.items():
        policy = ResidualSPDStiffnessPolicy.load(path)
        raw, prediction = _predict(policy, states)
        roundtrip = ResidualSPDStiffnessPolicy.load(path)
        _, roundtrip_prediction = _predict(roundtrip, states[:32])
        bounds = policy.base_spec.residual_bounds[None, :]
        model_result: dict[str, Any] = {
            "path": str(path),
            "hidden_dims": list(policy.hidden_dims),
            "metadata": {
                key: policy.metadata.get(key)
                for key in (
                    "schema_version",
                    "architecture_schema_version",
                    "best_epoch",
                    "best_validation_loss",
                    "epochs_completed",
                    "failure_episode_weight",
                    "contact_weight",
                    "force_weight",
                    "insert_weight",
                    "free_delta_penalty",
                )
            },
            "finite_predictions": bool(np.all(np.isfinite(prediction))),
            "bound_safe": bool(np.all(np.abs(prediction) <= bounds + 1e-12)),
            "roundtrip_exact": bool(np.allclose(prediction[:32], roundtrip_prediction, atol=0.0, rtol=0.0)),
            "raw_prediction": {
                "min": float(np.min(raw)),
                "max": float(np.max(raw)),
            },
            "bounded_prediction": {
                "min": float(np.min(prediction)),
                "max": float(np.max(prediction)),
                "near_bound_fraction": float(np.mean(np.abs(prediction) >= 0.90 * bounds)),
            },
            "train": {},
            "validation": {},
        }
        for subset, subset_mask in subset_masks.items():
            train_values = _metrics(labels, prediction, train_mask & subset_mask)
            val_values = _metrics(labels, prediction, val_mask & subset_mask)
            model_result["train"][subset] = train_values
            model_result["validation"][subset] = val_values
            for split, values in (("train", train_values), ("validation", val_values)):
                csv_rows.append(
                    {
                        "model": name,
                        "split": split,
                        "subset": subset,
                        **values,
                    }
                )
        high_train = model_result["train"]["high_conflict"]["mae"]
        high_val = model_result["validation"]["high_conflict"]["mae"]
        model_result["high_conflict_generalization_gap"] = (
            float(high_val - high_train)
            if high_train is not None and high_val is not None
            else None
        )
        results["models"][name] = model_result

    old_policy = ResidualSPDStiffnessPolicy.load(OLD_POLICY)
    old_state = states[0]
    old_prediction = old_policy.predict(old_state)[-1]
    results["historical_policy_compatibility"] = {
        "path": str(OLD_POLICY),
        "loaded": True,
        "hidden_dims": list(old_policy.hidden_dims),
        "finite_prediction": bool(np.all(np.isfinite(old_prediction))),
    }

    one = results["models"]["uniform_1x64"]
    two = results["models"]["uniform_2x64"]
    one_train = one["train"]["high_conflict"]["mae"]
    one_val = one["validation"]["high_conflict"]["mae"]
    two_train = two["train"]["high_conflict"]["mae"]
    two_val = two["validation"]["high_conflict"]["mae"]
    results["overfit_assessment"] = {
        "uniform_1x64_high_conflict_train_val_mae": [one_train, one_val],
        "uniform_2x64_high_conflict_train_val_mae": [two_train, two_val],
        "uniform_2x64_overfits_conflict_heavy_regions": bool(
            two_train is not None
            and two_val is not None
            and one_train is not None
            and one_val is not None
            and two_train < one_train
            and two_val > one_val
        ),
    }

    (output_dir / "model_validation_diagnostics.json").write_text(
        json.dumps(_json_ready(results), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "model_validation_subsets.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze open-loop pilot model validation subsets.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--uniform-1x64",
        type=Path,
        default=DEFAULT_MODEL_ROOT / "uniform_1x64_policy.npz",
    )
    parser.add_argument(
        "--uniform-2x64",
        type=Path,
        default=DEFAULT_MODEL_ROOT / "uniform_2x64_policy.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    result = analyze(
        dataset=args.dataset,
        models={
            "uniform_1x64": args.uniform_1x64,
            "uniform_2x64": args.uniform_2x64,
        },
        output_dir=args.output_dir,
    )
    print(json.dumps(result["overfit_assessment"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
