from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}

BASELINE_COLOR = "#767676"
RESIDUAL_COLOR = "#0F4D92"
TRAIN_COLOR = "#0F4D92"
VAL_COLOR = "#767676"
PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#42949E",
    "red": "#B64342",
    "blue_light": "#AFC6E8",
    "teal_light": "#BFE2E4",
    "red_light": "#E7B7B4",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
}


def _setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.9,
            "legend.frameon": False,
        }
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_ready(value) for key, value in row.items()})


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _choose_best_candidate(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No matching data files found.")

    def score(path: Path) -> tuple[int, int, float, str]:
        rel = path.as_posix()
        contains_runs = 1 if "/_runs/" in rel else 0
        depth = len(path.parts)
        mtime = path.stat().st_mtime
        return (contains_runs, depth, -mtime, rel)

    return min(candidates, key=score)


def _discover_path(root: Path, scene_key: str, filename: str) -> Path:
    if root.is_file():
        if root.name == filename and scene_key in root.as_posix():
            return root
        raise FileNotFoundError(f"Explicit path does not match {scene_key!r} / {filename!r}: {root}")

    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    candidates = []
    for path in root.rglob(filename):
        if scene_key in path.parts:
            candidates.append(path)
    return _choose_best_candidate(candidates)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _maybe_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _maybe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and np.isfinite(value):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _stats(values: np.ndarray, *, residual_bound: float | None = None) -> dict[str, Any]:
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {
            "count": int(array.size),
            "finite_count": 0,
            "nonfinite_count": int(array.size),
            "min": None,
            "p05": None,
            "q1": None,
            "median": None,
            "mean": None,
            "q3": None,
            "p95": None,
            "max": None,
            "std": None,
            "positive_fraction": None,
            "negative_fraction": None,
            "near_zero_fraction": None,
            "saturation_rate": None,
        }
    threshold = 0.10 * residual_bound if residual_bound is not None else None
    saturation_threshold = 0.99 * residual_bound if residual_bound is not None else None
    return {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "nonfinite_count": int(array.size - finite.size),
        "min": float(np.min(finite)),
        "p05": float(np.percentile(finite, 5.0)),
        "q1": float(np.percentile(finite, 25.0)),
        "median": float(np.median(finite)),
        "mean": float(np.mean(finite)),
        "q3": float(np.percentile(finite, 75.0)),
        "p95": float(np.percentile(finite, 95.0)),
        "max": float(np.max(finite)),
        "std": float(np.std(finite)),
        "positive_fraction": float(np.mean(finite > 0.0)),
        "negative_fraction": float(np.mean(finite < 0.0)),
        "near_zero_fraction": float(np.mean(np.abs(finite) <= threshold)) if threshold is not None else None,
        "saturation_rate": float(np.mean(np.abs(finite) >= saturation_threshold)) if saturation_threshold is not None else None,
    }


def _composition_stats(values: np.ndarray, *, residual_bound: float) -> dict[str, float]:
    array = np.asarray(values, dtype=float).reshape(-1)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {
            "negative_tail_fraction": 0.0,
            "neutral_fraction": 0.0,
            "positive_tail_fraction": 0.0,
            "saturation_rate": 0.0,
        }
    threshold = 0.10 * residual_bound
    saturation_threshold = 0.99 * residual_bound
    return {
        "negative_tail_fraction": float(np.mean(finite < -threshold)),
        "neutral_fraction": float(np.mean(np.abs(finite) <= threshold)),
        "positive_tail_fraction": float(np.mean(finite > threshold)),
        "saturation_rate": float(np.mean(np.abs(finite) >= saturation_threshold)),
    }


def _load_scene_npz(scene_root: Path) -> tuple[dict[str, Any], np.ndarray]:
    dataset_path = scene_root / "eligible_residual_bc.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        residual = np.asarray(data["residual_group_target"], dtype=float)
    return metadata, residual


def _scene_audit(residual: np.ndarray, *, residual_bound: float) -> dict[str, Any]:
    flat = np.asarray(residual, dtype=float).reshape(-1)
    finite = flat[np.isfinite(flat)]
    threshold = 0.10 * residual_bound
    saturation_threshold = 0.99 * residual_bound
    if finite.size == 0:
        return {
            "residual_min": None,
            "residual_max": None,
            "residual_mean": None,
            "residual_std": None,
            "positive_residual_fraction": None,
            "negative_residual_fraction": None,
            "near_zero_residual_fraction": None,
            "residual_saturation_rate": None,
        }
    return {
        "residual_min": float(np.min(finite)),
        "residual_max": float(np.max(finite)),
        "residual_mean": float(np.mean(finite)),
        "residual_std": float(np.std(finite)),
        "positive_residual_fraction": float(np.mean(finite > 0.0)),
        "negative_residual_fraction": float(np.mean(finite < 0.0)),
        "near_zero_residual_fraction": float(np.mean(np.abs(finite) <= threshold)),
        "residual_saturation_rate": float(np.mean(np.abs(finite) >= saturation_threshold)),
    }


def _load_model_metadata(scene_root: Path, scene: str) -> dict[str, Any]:
    model_dir = scene_root / "model"
    candidates = []
    if model_dir.exists():
        candidates.extend(sorted(model_dir.glob(f"{scene}_policy*.npz")))
        candidates.extend(sorted(model_dir.glob("*policy*.npz")))
    if not candidates:
        raise FileNotFoundError(f"No model npz found for {scene!r} under {model_dir}")

    def score(path: Path) -> tuple[int, int, float, str]:
        name = path.name
        exact_scene = 0 if name.startswith(f"{scene}_policy") else 1
        has_6d = 0 if "6d" in name else 1
        return (exact_scene, has_6d, -path.stat().st_mtime, name)

    model_path = min(candidates, key=score)
    with np.load(model_path, allow_pickle=True) as data:
        metadata = json.loads(str(data["metadata"]))
    return metadata


def _present_scenes(root: Path) -> list[str]:
    return [scene for scene in SCENE_ORDER if (root / scene / "eligible_residual_bc.npz").exists()]


def _scene_summary_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    scene_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    composition_rows: list[dict[str, Any]] = []
    plot_payloads: list[dict[str, Any]] = []

    for scene in _present_scenes(root):
        metadata, residual = _load_scene_npz(root / scene)
        score_names = [str(name) for name in metadata.get("selected_score_names", [])]
        if not score_names:
            score_names = [f"component_{idx + 1}" for idx in range(residual.shape[1])]
        residual_bound = float(metadata.get("residual_bound", 0.0))
        train_episode_ids = np.asarray(metadata.get("train_episode_ids", []), dtype=int)
        val_episode_ids = np.asarray(metadata.get("val_episode_ids", []), dtype=int)
        audit = _scene_audit(residual, residual_bound=residual_bound)
        row = {
            "scene": scene,
            "scene_label": SCENE_LABELS.get(scene, scene),
            "dataset_path": str(root / scene / "eligible_residual_bc.npz"),
            "collection_seed": metadata.get("collection_seed"),
            "split_seed": metadata.get("split_seed"),
            "episode_count": int(metadata.get("num_episodes", residual.shape[0])),
            "sample_count": int(residual.shape[0]),
            "train_episode_count": int(train_episode_ids.size),
            "val_episode_count": int(val_episode_ids.size),
            "residual_dim": int(residual.shape[1]),
            "residual_bound": residual_bound,
            "label_projection": metadata.get("label_projection"),
            "selected_score_names": json.dumps(score_names),
            "label_neighbors": metadata.get("label_neighbors"),
            "neutral_mask_count": metadata.get("neutral_mask_count"),
            "scale_mask_count": metadata.get("scale_mask_count"),
            "contact_gate_mean": metadata.get("contact_gate_mean"),
            "contact_gate_zero_fraction": metadata.get("contact_gate_zero_fraction"),
            "contact_gate_one_fraction": metadata.get("contact_gate_one_fraction"),
            "residual_min": audit.get("residual_min"),
            "residual_max": audit.get("residual_max"),
            "residual_mean": audit.get("residual_mean"),
            "residual_std": audit.get("residual_std"),
            "positive_residual_fraction": audit.get("positive_residual_fraction"),
            "negative_residual_fraction": audit.get("negative_residual_fraction"),
            "near_zero_residual_fraction": audit.get("near_zero_residual_fraction"),
            "residual_saturation_rate": audit.get("residual_saturation_rate"),
        }
        scene_rows.append(row)

        flattened = residual.reshape(-1)
        component_rows.append(
            {
                "scene": scene,
                "component_index": -1,
                "component_name": "flattened",
                **_stats(flattened, residual_bound=residual_bound),
            }
        )
        for idx, name in enumerate(score_names):
            composition = _composition_stats(residual[:, idx], residual_bound=residual_bound)
            component_rows.append(
                {
                    "scene": scene,
                    "component_index": idx,
                    "component_name": name,
                    **_stats(residual[:, idx], residual_bound=residual_bound),
                }
            )
            composition_rows.append(
                {
                    "scene": scene,
                    "component_index": idx,
                    "component_name": name,
                    "scene_component": f"{SCENE_LABELS.get(scene, scene)} / {name}",
                    **composition,
                }
            )

        plot_payloads.append(
            {
                "scene": scene,
                "scene_label": SCENE_LABELS.get(scene, scene),
                "score_names": score_names,
                "values": residual,
                "residual_bound": residual_bound,
            }
        )

    return scene_rows, component_rows, composition_rows, plot_payloads


def _training_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    dim_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    for scene in SCENE_ORDER:
        scene_root = root / scene
        if not scene_root.exists():
            continue
        metadata, _ = _load_scene_npz(scene_root)
        model_md = _load_model_metadata(scene_root, scene)
        training_summary = dict(model_md["training_summary"])
        history = list(model_md["history"])
        score_names = [str(name) for name in metadata.get("selected_score_names", [])]
        if not score_names:
            score_names = [f"component_{idx + 1}" for idx in range(len(training_summary.get("val_per_dim_mae", [])))]
        train_mae = np.asarray(training_summary.get("train_per_dim_mae", []), dtype=float)
        val_mae = np.asarray(training_summary.get("val_per_dim_mae", []), dtype=float)
        train_sign = np.asarray(training_summary.get("train_per_dim_sign_accuracy", []), dtype=float)
        val_sign = np.asarray(training_summary.get("val_per_dim_sign_accuracy", []), dtype=float)
        train_label_mean = np.asarray(training_summary.get("train_label_target_mean", []), dtype=float)
        train_label_std = np.asarray(training_summary.get("train_label_target_std", []), dtype=float)
        val_label_mean = np.asarray(training_summary.get("val_label_target_mean", []), dtype=float)
        val_label_std = np.asarray(training_summary.get("val_label_target_std", []), dtype=float)
        train_pred_mean = np.asarray(training_summary.get("train_prediction_mean", []), dtype=float)
        train_pred_std = np.asarray(training_summary.get("train_prediction_std", []), dtype=float)
        val_pred_mean = np.asarray(training_summary.get("val_prediction_mean", []), dtype=float)
        val_pred_std = np.asarray(training_summary.get("val_prediction_std", []), dtype=float)

        summary_rows.append(
            {
                "scene": scene,
                "scene_label": SCENE_LABELS.get(scene, scene),
                "dataset_path": str(scene_root / "model" / f"{scene}_policy.npz"),
                "seed": model_md.get("seed"),
                "input_mode": model_md.get("input_mode"),
                "epochs_ran": model_md.get("epochs"),
                "best_epoch": training_summary.get("best_epoch"),
                "early_stop_reason": training_summary.get("early_stop_reason"),
                "best_train_loss": training_summary.get("best_train_loss"),
                "best_val_loss": training_summary.get("best_val_loss"),
                "final_train_loss": training_summary.get("train_loss"),
                "final_val_loss": training_summary.get("val_loss"),
                "train_mae_mean": float(np.mean(train_mae)) if train_mae.size else None,
                "val_mae_mean": float(np.mean(val_mae)) if val_mae.size else None,
                "train_sign_accuracy_mean": float(np.mean(train_sign)) if train_sign.size else None,
                "val_sign_accuracy_mean": float(np.mean(val_sign)) if val_sign.size else None,
                "prediction_saturation_rate": training_summary.get("prediction_saturation_rate"),
                "output_dim": int(train_mae.size),
                "backbone_type": model_md.get("backbone_type"),
                "backbone_frozen": model_md.get("backbone_frozen"),
                "controller_policy_consistency_passed": model_md.get("controller_policy_consistency_passed"),
                "augmentation_applied": model_md.get("augmentation_applied"),
                "head_type": training_summary.get("head_type"),
                "head_hidden_dims": json.dumps(training_summary.get("head_hidden_dims", [])),
                "residual_bound": training_summary.get("residual_bound"),
                "collection_controller_id": model_md.get("collection_controller_id"),
                "train_label_target_mean": json.dumps(train_label_mean.tolist()),
                "train_label_target_std": json.dumps(train_label_std.tolist()),
                "val_label_target_mean": json.dumps(val_label_mean.tolist()),
                "val_label_target_std": json.dumps(val_label_std.tolist()),
                "train_prediction_mean": json.dumps(train_pred_mean.tolist()),
                "train_prediction_std": json.dumps(train_pred_std.tolist()),
                "val_prediction_mean": json.dumps(val_pred_mean.tolist()),
                "val_prediction_std": json.dumps(val_pred_std.tolist()),
                "selected_score_names": json.dumps(score_names),
            }
        )

        for epoch, train_loss, val_loss in history:
            history_rows.append(
                {
                    "scene": scene,
                    "scene_label": SCENE_LABELS.get(scene, scene),
                    "epoch": int(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                }
            )

        for idx, name in enumerate(score_names):
            dim_rows.append(
                {
                    "scene": scene,
                    "scene_label": SCENE_LABELS.get(scene, scene),
                    "component_index": idx,
                    "component_name": name,
                    "train_label_target_mean": float(train_label_mean[idx]) if idx < train_label_mean.size else None,
                    "train_label_target_std": float(train_label_std[idx]) if idx < train_label_std.size else None,
                    "val_label_target_mean": float(val_label_mean[idx]) if idx < val_label_mean.size else None,
                    "val_label_target_std": float(val_label_std[idx]) if idx < val_label_std.size else None,
                    "train_prediction_mean": float(train_pred_mean[idx]) if idx < train_pred_mean.size else None,
                    "train_prediction_std": float(train_pred_std[idx]) if idx < train_pred_std.size else None,
                    "val_prediction_mean": float(val_pred_mean[idx]) if idx < val_pred_mean.size else None,
                    "val_prediction_std": float(val_pred_std[idx]) if idx < val_pred_std.size else None,
                    "train_mae": float(train_mae[idx]) if idx < train_mae.size else None,
                    "val_mae": float(val_mae[idx]) if idx < val_mae.size else None,
                    "train_sign_accuracy": float(train_sign[idx]) if idx < train_sign.size else None,
                    "val_sign_accuracy": float(val_sign[idx]) if idx < val_sign.size else None,
                }
            )

    return summary_rows, dim_rows, history_rows


def _paired_screening_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    old_scene_csv = root / "scene_comparison_three_scenes_split_v2" / "scene_summary.csv"
    old_family_csv = root / "family_facet_summary_v1_filtered" / "family_summary.csv"
    old_episode_csv = root / "scene_comparison_three_scenes_split_v2" / "episode_metrics.csv"

    if old_scene_csv.exists() and old_family_csv.exists() and old_episode_csv.exists():
        scene_rows_raw = _read_csv(old_scene_csv)
        family_rows_raw = _read_csv(old_family_csv)
        episode_rows_raw = _read_csv(old_episode_csv)

        force_samples_by_scene: dict[str, dict[str, list[float]]] = {
            scene: {"baseline": [], "residual": []} for scene in SCENE_ORDER
        }
        for row in episode_rows_raw:
            scene = str(row.get("scene", ""))
            if scene not in force_samples_by_scene:
                continue
            for key in ("baseline", "residual"):
                force_value = _maybe_float(row.get(f"{key}_filtered_peak_force"))
                if force_value is not None and np.isfinite(force_value):
                    force_samples_by_scene[scene][key].append(force_value)

        scene_rows: list[dict[str, Any]] = []
        for row in scene_rows_raw:
            baseline_success = _maybe_float(row.get("baseline_success_rate"))
            residual_success = _maybe_float(row.get("residual_success_rate"))
            baseline_force = _maybe_float(row.get("baseline_peak_force_mean"))
            residual_force = _maybe_float(row.get("residual_peak_force_mean"))
            scene_key = str(row.get("scene", ""))
            baseline_force_samples = np.asarray(force_samples_by_scene.get(scene_key, {}).get("baseline", []), dtype=float)
            residual_force_samples = np.asarray(force_samples_by_scene.get(scene_key, {}).get("residual", []), dtype=float)
            baseline_force_median = (
                float(np.median(baseline_force_samples[np.isfinite(baseline_force_samples)]))
                if np.isfinite(baseline_force_samples).any()
                else None
            )
            residual_force_median = (
                float(np.median(residual_force_samples[np.isfinite(residual_force_samples)]))
                if np.isfinite(residual_force_samples).any()
                else None
            )
            scene_rows.append(
                {
                    "scene": row.get("scene"),
                    "scene_label": row.get("scene_label"),
                    "episodes": _maybe_int(row.get("episodes")),
                    "baseline_success_rate": baseline_success,
                    "residual_success_rate": residual_success,
                    "success_rate_delta": None if baseline_success is None or residual_success is None else residual_success - baseline_success,
                    "baseline_peak_force_mean": baseline_force,
                    "residual_peak_force_mean": residual_force,
                    "peak_force_delta": None if baseline_force is None or residual_force is None else residual_force - baseline_force,
                    "baseline_peak_force_median": baseline_force_median,
                    "residual_peak_force_median": residual_force_median,
                    "peak_force_median_delta": None if baseline_force_median is None or residual_force_median is None else residual_force_median - baseline_force_median,
                    "baseline_success_rate_source": str(old_scene_csv),
                    "residual_success_rate_source": str(old_scene_csv),
                }
            )

        family_rows: list[dict[str, Any]] = []
        for row in family_rows_raw:
            baseline_success = _maybe_float(row.get("baseline_success_rate"))
            residual_success = _maybe_float(row.get("residual_success_rate"))
            baseline_force = _maybe_float(row.get("baseline_peak_force_mean"))
            residual_force = _maybe_float(row.get("residual_peak_force_mean"))
            baseline_force_median = _maybe_float(row.get("baseline_peak_force_median"))
            residual_force_median = _maybe_float(row.get("residual_peak_force_median"))
            family_rows.append(
                {
                    "scene": row.get("scene"),
                    "trajectory_family": row.get("trajectory_family"),
                    "episodes": _maybe_int(row.get("episodes")),
                    "baseline_success_rate": baseline_success,
                    "residual_success_rate": residual_success,
                    "success_rate_delta": None if baseline_success is None or residual_success is None else residual_success - baseline_success,
                    "baseline_peak_force_mean": baseline_force,
                    "residual_peak_force_mean": residual_force,
                    "peak_force_delta": None if baseline_force is None or residual_force is None else residual_force - baseline_force,
                    "baseline_peak_force_median": baseline_force_median,
                    "residual_peak_force_median": residual_force_median,
                    "peak_force_median_delta": None if baseline_force_median is None or residual_force_median is None else residual_force_median - baseline_force_median,
                }
            )

        return scene_rows, family_rows, episode_rows_raw, family_rows_raw

    scene_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    family_episode_rows: list[dict[str, Any]] = []

    for scene in SCENE_ORDER:
        try:
            screening_csv = _discover_path(root, scene, "screening_index.csv")
        except FileNotFoundError:
            continue

        rows = _read_csv(screening_csv)
        if not rows:
            continue

        baseline_success = np.asarray([_maybe_bool(row.get("baseline_success")) for row in rows], dtype=object)
        residual_success = np.asarray([_maybe_bool(row.get("residual_success")) for row in rows], dtype=object)
        baseline_force = np.asarray([_maybe_float(row.get("baseline_raw_max_force")) for row in rows], dtype=float)
        residual_force = np.asarray([_maybe_float(row.get("residual_raw_max_force")) for row in rows], dtype=float)

        baseline_success_rate = float(np.mean([bool(v) for v in baseline_success if v is not None])) if any(v is not None for v in baseline_success) else None
        residual_success_rate = float(np.mean([bool(v) for v in residual_success if v is not None])) if any(v is not None for v in residual_success) else None
        baseline_force_finite = baseline_force[np.isfinite(baseline_force)]
        residual_force_finite = residual_force[np.isfinite(residual_force)]

        scene_rows.append(
            {
                "scene": scene,
                "scene_label": SCENE_LABELS.get(scene, scene),
                "episodes": len(rows),
                "baseline_success_rate": baseline_success_rate,
                "residual_success_rate": residual_success_rate,
                "success_rate_delta": None if baseline_success_rate is None or residual_success_rate is None else residual_success_rate - baseline_success_rate,
                "baseline_peak_force_mean": float(np.mean(baseline_force_finite)) if baseline_force_finite.size else None,
                "residual_peak_force_mean": float(np.mean(residual_force_finite)) if residual_force_finite.size else None,
                "peak_force_delta": None if not baseline_force_finite.size or not residual_force_finite.size else float(np.mean(residual_force_finite) - np.mean(baseline_force_finite)),
                "baseline_peak_force_median": float(np.median(baseline_force_finite)) if baseline_force_finite.size else None,
                "residual_peak_force_median": float(np.median(residual_force_finite)) if residual_force_finite.size else None,
                "peak_force_median_delta": None if not baseline_force_finite.size or not residual_force_finite.size else float(np.median(residual_force_finite) - np.median(baseline_force_finite)),
                "baseline_success_rate_source": str(screening_csv),
                "residual_success_rate_source": str(screening_csv),
            }
        )

        for row in rows:
            episode_rows.append(
                {
                    "scene": scene,
                    "scene_label": SCENE_LABELS.get(scene, scene),
                    "trajectory_family": row.get("trajectory_family"),
                    "episode_order": _maybe_int(row.get("episode_order")),
                    "episode_id": _maybe_int(row.get("episode_id")),
                    "episode_spec_id": row.get("episode_spec_id"),
                    "baseline_success": _maybe_bool(row.get("baseline_success")),
                    "residual_success": _maybe_bool(row.get("residual_success")),
                    "baseline_low_force_success": _maybe_bool(row.get("baseline_low_force_success")),
                    "residual_low_force_success": _maybe_bool(row.get("residual_low_force_success")),
                    "baseline_raw_max_force": _maybe_float(row.get("baseline_raw_max_force")),
                    "residual_raw_max_force": _maybe_float(row.get("residual_raw_max_force")),
                    "baseline_filtered_peak_force": _maybe_float(row.get("baseline_raw_max_force")),
                    "residual_filtered_peak_force": _maybe_float(row.get("residual_raw_max_force")),
                    "baseline_raw_max_force_step": _maybe_int(row.get("baseline_raw_max_force_step")),
                    "residual_raw_max_force_step": _maybe_int(row.get("residual_raw_max_force_step")),
                    "baseline_raw_max_force_contact_state": _maybe_bool(row.get("baseline_raw_max_force_contact_state")),
                    "residual_raw_max_force_contact_state": _maybe_bool(row.get("residual_raw_max_force_contact_state")),
                }
            )

        by_family: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            family = str(row.get("trajectory_family", ""))
            by_family.setdefault(family, []).append(row)

        for family, family_rows_raw in sorted(by_family.items()):
            baseline_success = np.asarray([_maybe_bool(row.get("baseline_success")) for row in family_rows_raw], dtype=object)
            residual_success = np.asarray([_maybe_bool(row.get("residual_success")) for row in family_rows_raw], dtype=object)
            baseline_force = np.asarray([_maybe_float(row.get("baseline_raw_max_force")) for row in family_rows_raw], dtype=float)
            residual_force = np.asarray([_maybe_float(row.get("residual_raw_max_force")) for row in family_rows_raw], dtype=float)
            baseline_success_rate = float(np.mean([bool(v) for v in baseline_success if v is not None])) if any(v is not None for v in baseline_success) else None
            residual_success_rate = float(np.mean([bool(v) for v in residual_success if v is not None])) if any(v is not None for v in residual_success) else None
            baseline_force_finite = baseline_force[np.isfinite(baseline_force)]
            residual_force_finite = residual_force[np.isfinite(residual_force)]
            family_rows.append(
                {
                    "scene": scene,
                    "trajectory_family": family,
                    "episodes": len(family_rows_raw),
                    "baseline_success_rate": baseline_success_rate,
                    "residual_success_rate": residual_success_rate,
                    "success_rate_delta": None if baseline_success_rate is None or residual_success_rate is None else residual_success_rate - baseline_success_rate,
                    "baseline_peak_force_mean": float(np.mean(baseline_force_finite)) if baseline_force_finite.size else None,
                    "residual_peak_force_mean": float(np.mean(residual_force_finite)) if residual_force_finite.size else None,
                    "peak_force_delta": None if not baseline_force_finite.size or not residual_force_finite.size else float(np.mean(residual_force_finite) - np.mean(baseline_force_finite)),
                    "baseline_peak_force_median": float(np.median(baseline_force_finite)) if baseline_force_finite.size else None,
                    "residual_peak_force_median": float(np.median(residual_force_finite)) if residual_force_finite.size else None,
                    "peak_force_median_delta": None if not baseline_force_finite.size or not residual_force_finite.size else float(np.median(residual_force_finite) - np.median(baseline_force_finite)),
                }
            )

        family_episode_rows.extend(
            {
                **episode_row,
                "episode_family": episode_row.get("trajectory_family"),
            }
            for episode_row in episode_rows[-len(rows):]
        )

    return scene_rows, family_rows, episode_rows, family_episode_rows


def _plot_label_distribution(payloads: list[dict[str, Any]], output_prefix: Path) -> None:
    _setup_style()
    fig, axes = plt.subplots(
        len(payloads),
        1,
        figsize=(7.4, max(3.0, 2.2 * len(payloads))),
        sharey=True,
        constrained_layout=True,
    )
    if len(payloads) == 1:
        axes = [axes]

    component_colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["red"]]

    for ax, payload in zip(axes, payloads, strict=False):
        values = np.asarray(payload["values"], dtype=float)
        score_names = list(payload["score_names"])
        bound = float(payload["residual_bound"])
        bins = np.linspace(-bound, bound, 61)
        for idx, name in enumerate(score_names):
            ax.hist(
                values[:, idx],
                bins=bins,
                density=True,
                color=component_colors[idx % len(component_colors)],
                alpha=0.22,
                edgecolor=component_colors[idx % len(component_colors)],
                linewidth=1.0,
                label=name,
            )

        ax.axhline(0.0, color=PALETTE["neutral_dark"], linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xlim(-bound, bound)
        ax.set_ylabel("Density")
        ax.set_xlabel("Residual label value")
        ax.set_title(
            f"{payload['scene_label']}  n={values.shape[0]} samples, bound=±{bound:.2f}",
            loc="left",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.grid(True, axis="y", alpha=0.15)
        if values.shape[1] > 1:
            ax.legend(loc="upper right", fontsize=7.0, ncol=min(3, values.shape[1]))

    fig.suptitle("Collection + build label distribution", fontsize=10.5, fontweight="bold")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_collection_build_dashboard(
    scene_rows: list[dict[str, Any]],
    composition_rows: list[dict[str, Any]],
    output_prefix: Path,
) -> None:
    _setup_style()
    fig = plt.figure(figsize=(11.4, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[0, 1])

    labels = [row["scene_component"] for row in composition_rows]
    negative = np.asarray([float(row["negative_tail_fraction"]) for row in composition_rows], dtype=float)
    neutral = np.asarray([float(row["neutral_fraction"]) for row in composition_rows], dtype=float)
    positive = np.asarray([float(row["positive_tail_fraction"]) for row in composition_rows], dtype=float)
    y = np.arange(len(labels), dtype=float)

    ax_bar.barh(y, negative, color=PALETTE["red"], alpha=0.75, edgecolor=PALETTE["red"], label="Negative tail")
    ax_bar.barh(y, neutral, left=negative, color=PALETTE["neutral_mid"], alpha=0.35, edgecolor=PALETTE["neutral_dark"], label="Near zero")
    ax_bar.barh(y, positive, left=negative + neutral, color=PALETTE["blue_main"], alpha=0.75, edgecolor=PALETTE["blue_main"], label="Positive tail")

    for idx in range(len(labels)):
        if negative[idx] >= 0.06:
            ax_bar.text(negative[idx] / 2, idx, f"{negative[idx]*100:.0f}%", ha="center", va="center", fontsize=7.0, color="white")
        if neutral[idx] >= 0.12:
            ax_bar.text(negative[idx] + neutral[idx] / 2, idx, f"{neutral[idx]*100:.0f}%", ha="center", va="center", fontsize=7.0, color=PALETTE["neutral_black"])
        if positive[idx] >= 0.06:
            ax_bar.text(
                negative[idx] + neutral[idx] + positive[idx] / 2,
                idx,
                f"{positive[idx]*100:.0f}%",
                ha="center",
                va="center",
                fontsize=7.0,
                color=PALETTE["neutral_black"],
            )

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_xlabel("Fraction of samples")
    ax_bar.set_title("Label composition by scene/component", loc="left", fontsize=9.4, fontweight="bold")
    ax_bar.grid(True, axis="x", alpha=0.15)
    ax_bar.legend(loc="lower right", ncol=3, fontsize=7.2)

    ax_tbl.axis("off")
    table_rows = []
    for row in scene_rows:
        table_rows.append(
            [
                row["scene_label"],
                f'{int(row["episode_count"]):d}',
                f'{int(row["sample_count"]):d}',
                f'{int(row["train_episode_count"]):d}/{int(row["val_episode_count"]):d}',
                f'{int(row["residual_dim"]):d}',
                f'{float(row["contact_gate_mean"]):.3f}' if row.get("contact_gate_mean") is not None else "NA",
                f'{float(row["near_zero_residual_fraction"])*100:.1f}%' if row.get("near_zero_residual_fraction") is not None else "NA",
                f'{float(row["residual_saturation_rate"])*100:.1f}%' if row.get("residual_saturation_rate") is not None else "NA",
            ]
        )
    col_labels = ["Scene", "Episodes", "Samples", "Train/\nVal", "Dim", "Contact\ngate", "Near\nzero", "Satur\nation"]
    tbl = ax_tbl.table(
        cellText=table_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
        bbox=[0.0, 0.05, 1.0, 0.88],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.0)
    tbl.scale(1.0, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        if r == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(weight="bold", color=PALETTE["neutral_black"])
        elif c == 0:
            cell.set_text_props(weight="bold")
    ax_tbl.set_title("Collection/build summary", loc="left", fontsize=9.4, fontweight="bold")
    ax_tbl.text(
        0.0,
        0.0,
        "Residual projection: residual_first_contact_gated_centered_v2",
        transform=ax_tbl.transAxes,
        fontsize=7.0,
        color=PALETTE["neutral_dark"],
    )

    fig.suptitle("Collection + build overview", fontsize=10.6, fontweight="bold")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(history_rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]], output_prefix: Path) -> None:
    _setup_style()
    scene_history: dict[str, list[dict[str, Any]]] = {scene: [] for scene in SCENE_ORDER}
    for row in history_rows:
        scene_history.setdefault(str(row["scene"]), []).append(row)
    summary_by_scene = {str(row["scene"]): row for row in summary_rows}

    fig, axes = plt.subplots(1, len(SCENE_ORDER), figsize=(10.6, 3.3), sharex=True, sharey=True, constrained_layout=True)
    if len(SCENE_ORDER) == 1:
        axes = [axes]

    for ax, scene in zip(axes, SCENE_ORDER, strict=False):
        rows = sorted(scene_history.get(scene, []), key=lambda row: int(row["epoch"]))
        if not rows:
            continue
        epochs = np.asarray([int(row["epoch"]) for row in rows], dtype=int)
        train_loss = np.asarray([float(row["train_loss"]) for row in rows], dtype=float)
        val_loss = np.asarray([float(row["val_loss"]) for row in rows], dtype=float)
        summary = summary_by_scene.get(scene, {})
        best_epoch = _maybe_int(summary.get("best_epoch"))
        best_val_loss = _maybe_float(summary.get("best_val_loss"))

        ax.plot(epochs, train_loss, color=TRAIN_COLOR, linewidth=1.8, marker="o", markersize=3, label="Train")
        ax.plot(epochs, val_loss, color=VAL_COLOR, linewidth=1.8, marker="o", markersize=3, label="Validation")
        if best_epoch is not None and best_val_loss is not None:
            ax.scatter([best_epoch], [best_val_loss], color=PALETTE["red"], s=38, zorder=3, label="Best val")
        ax.set_title(
            f"{SCENE_LABELS.get(scene, scene)}\n"
            f"best val={best_val_loss:.3f}" if best_val_loss is not None else SCENE_LABELS.get(scene, scene),
            loc="left",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.15)

    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="upper right", fontsize=7.2)
    fig.suptitle("Training curves", fontsize=10.5, fontweight="bold")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_paired_screening(scene_rows: list[dict[str, Any]], output_prefix: Path) -> None:
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), sharex=True, constrained_layout=True)
    scene_labels = [row["scene_label"] for row in scene_rows]
    x = np.arange(len(scene_rows), dtype=float)
    width = 0.34

    metrics = [
        ("Success rate", "baseline_success_rate", "residual_success_rate", (0.0, 1.05)),
        ("Mean max force (N)", "baseline_peak_force_mean", "residual_peak_force_mean", None),
        ("Median max force (N)", "baseline_peak_force_median", "residual_peak_force_median", None),
    ]

    for ax, (title, base_key, resid_key, ylim) in zip(axes, metrics, strict=False):
        baseline = np.asarray([_maybe_float(row.get(base_key)) for row in scene_rows], dtype=float)
        residual = np.asarray([_maybe_float(row.get(resid_key)) for row in scene_rows], dtype=float)
        ax.bar(x - width / 2, baseline, width=width, color=BASELINE_COLOR, label="Baseline")
        ax.bar(x + width / 2, residual, width=width, color=RESIDUAL_COLOR, label="Residual")
        for idx, (base_val, resid_val) in enumerate(zip(baseline, residual, strict=False)):
            if np.isfinite(base_val) and np.isfinite(resid_val):
                ax.text(
                    idx,
                    max(base_val, resid_val) + (0.01 * (ylim[1] if ylim else max(base_val, resid_val, 1.0))),
                    f"{resid_val - base_val:+.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=PALETTE["neutral_dark"],
                )
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scene_labels)
        ax.grid(True, axis="y", alpha=0.15)

    axes[0].legend(loc="upper right", fontsize=7.2)
    fig.suptitle("Paired screening results", fontsize=10.5, fontweight="bold")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_paired_screening_metric(
    scene_rows: list[dict[str, Any]],
    output_prefix: Path,
    *,
    base_key: str,
    resid_key: str,
    ylabel: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    _setup_style()
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.4), constrained_layout=True)
    scene_labels = [row["scene_label"] for row in scene_rows]
    x = np.arange(len(scene_rows), dtype=float)
    width = 0.34

    baseline = np.asarray([_maybe_float(row.get(base_key)) for row in scene_rows], dtype=float)
    residual = np.asarray([_maybe_float(row.get(resid_key)) for row in scene_rows], dtype=float)
    ax.bar(x - width / 2, baseline, width=width, color=BASELINE_COLOR, label="Baseline")
    ax.bar(x + width / 2, residual, width=width, color=RESIDUAL_COLOR, label="Residual")

    for idx, (base_val, resid_val) in enumerate(zip(baseline, residual, strict=False)):
        if np.isfinite(base_val) and np.isfinite(resid_val):
            pad = 0.01 * (ylim[1] if ylim else max(abs(base_val), abs(resid_val), 1.0))
            ax.text(
                idx,
                max(base_val, resid_val) + pad,
                f"{resid_val - base_val:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=PALETTE["neutral_dark"],
            )

    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(scene_labels)
    ax.set_xlabel("Scene")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(loc="upper right", fontsize=7.2)

    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _copy_csv(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build_package(root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)

    scene_summary_rows, label_component_rows, composition_rows, label_payloads = _scene_summary_rows(root)
    training_summary_rows, training_dim_rows, training_history_rows = _training_rows(root)
    screening_scene_rows, screening_family_rows, screening_episode_rows, screening_family_episode_rows = _paired_screening_rows(root)

    _write_csv(
        output_root / "collection_build_summary.csv",
        scene_summary_rows,
        [
            "scene",
            "scene_label",
            "dataset_path",
            "collection_seed",
            "split_seed",
            "episode_count",
            "sample_count",
            "train_episode_count",
            "val_episode_count",
            "residual_dim",
            "residual_bound",
            "label_projection",
            "selected_score_names",
            "label_neighbors",
            "neutral_mask_count",
            "scale_mask_count",
            "contact_gate_mean",
            "contact_gate_zero_fraction",
            "contact_gate_one_fraction",
            "residual_min",
            "residual_max",
            "residual_mean",
            "residual_std",
            "positive_residual_fraction",
            "negative_residual_fraction",
            "near_zero_residual_fraction",
            "residual_saturation_rate",
        ],
    )
    _write_csv(
        output_root / "collection_build_label_distribution.csv",
        label_component_rows,
        [
            "scene",
            "component_index",
            "component_name",
            "count",
            "finite_count",
            "nonfinite_count",
            "min",
            "p05",
            "q1",
            "median",
            "mean",
            "q3",
            "p95",
            "max",
            "std",
            "positive_fraction",
            "negative_fraction",
            "near_zero_fraction",
            "saturation_rate",
        ],
    )
    _write_csv(
        output_root / "collection_build_composition.csv",
        composition_rows,
        [
            "scene",
            "component_index",
            "component_name",
            "scene_component",
            "negative_tail_fraction",
            "neutral_fraction",
            "positive_tail_fraction",
            "saturation_rate",
        ],
    )
    _write_csv(
        output_root / "training_results_summary.csv",
        training_summary_rows,
        [
            "scene",
            "scene_label",
            "dataset_path",
            "seed",
            "input_mode",
            "epochs_ran",
            "best_epoch",
            "early_stop_reason",
            "best_train_loss",
            "best_val_loss",
            "final_train_loss",
            "final_val_loss",
            "train_mae_mean",
            "val_mae_mean",
            "train_sign_accuracy_mean",
            "val_sign_accuracy_mean",
            "prediction_saturation_rate",
            "output_dim",
            "backbone_type",
            "backbone_frozen",
            "controller_policy_consistency_passed",
            "augmentation_applied",
            "head_type",
            "head_hidden_dims",
            "residual_bound",
            "collection_controller_id",
            "train_label_target_mean",
            "train_label_target_std",
            "val_label_target_mean",
            "val_label_target_std",
            "train_prediction_mean",
            "train_prediction_std",
            "val_prediction_mean",
            "val_prediction_std",
            "selected_score_names",
        ],
    )
    _write_csv(
        output_root / "training_dim_metrics.csv",
        training_dim_rows,
        [
            "scene",
            "scene_label",
            "component_index",
            "component_name",
            "train_label_target_mean",
            "train_label_target_std",
            "val_label_target_mean",
            "val_label_target_std",
            "train_prediction_mean",
            "train_prediction_std",
            "val_prediction_mean",
            "val_prediction_std",
            "train_mae",
            "val_mae",
            "train_sign_accuracy",
            "val_sign_accuracy",
        ],
    )
    _write_csv(
        output_root / "training_history.csv",
        training_history_rows,
        ["scene", "scene_label", "epoch", "train_loss", "val_loss"],
    )
    _write_csv(
        output_root / "paired_screening_scene_summary.csv",
        screening_scene_rows,
        [
            "scene",
            "scene_label",
            "episodes",
            "baseline_success_rate",
            "residual_success_rate",
            "success_rate_delta",
            "baseline_peak_force_mean",
            "residual_peak_force_mean",
            "peak_force_delta",
            "baseline_peak_force_median",
            "residual_peak_force_median",
            "peak_force_median_delta",
            "baseline_success_rate_source",
            "residual_success_rate_source",
        ],
    )
    _write_csv(
        output_root / "paired_screening_family_summary.csv",
        screening_family_rows,
        [
            "scene",
            "trajectory_family",
            "episodes",
            "baseline_success_rate",
            "residual_success_rate",
            "success_rate_delta",
            "baseline_peak_force_mean",
            "residual_peak_force_mean",
            "peak_force_delta",
            "baseline_peak_force_median",
            "residual_peak_force_median",
            "peak_force_median_delta",
        ],
    )

    _write_csv(
        output_root / "paired_screening_episode_metrics.csv",
        screening_episode_rows,
        sorted({key for row in screening_episode_rows for key in row.keys()}),
    )
    _write_csv(
        output_root / "paired_screening_family_episode_metrics.csv",
        screening_family_episode_rows,
        sorted({key for row in screening_family_episode_rows for key in row.keys()}),
    )

    _plot_label_distribution(label_payloads, output_root / "label_distribution_overview")
    _plot_collection_build_dashboard(scene_summary_rows, composition_rows, output_root / "collection_build_overview")
    _plot_training_curves(training_history_rows, training_summary_rows, output_root / "training_results_overview")
    _plot_paired_screening(screening_scene_rows, output_root / "paired_screening_overview")
    _plot_paired_screening_metric(
        screening_scene_rows,
        output_root / "paired_screening_success_rate",
        base_key="baseline_success_rate",
        resid_key="residual_success_rate",
        ylabel="Success rate",
        ylim=(0.0, 1.05),
    )
    _plot_paired_screening_metric(
        screening_scene_rows,
        output_root / "paired_screening_mean_force",
        base_key="baseline_peak_force_mean",
        resid_key="residual_peak_force_mean",
        ylabel="Mean max force (N)",
    )
    _plot_paired_screening_metric(
        screening_scene_rows,
        output_root / "paired_screening_median_force",
        base_key="baseline_peak_force_median",
        resid_key="residual_peak_force_median",
        ylabel="Median max force (N)",
    )

    manifest = {
        "root": str(root),
        "output_root": str(output_root),
        "scenes": [row["scene"] for row in scene_summary_rows],
        "files": {
            "collection_build_summary": str(output_root / "collection_build_summary.csv"),
            "collection_build_label_distribution": str(output_root / "collection_build_label_distribution.csv"),
            "collection_build_composition": str(output_root / "collection_build_composition.csv"),
            "training_results_summary": str(output_root / "training_results_summary.csv"),
            "training_dim_metrics": str(output_root / "training_dim_metrics.csv"),
            "training_history": str(output_root / "training_history.csv"),
            "paired_screening_scene_summary": str(output_root / "paired_screening_scene_summary.csv"),
            "paired_screening_family_summary": str(output_root / "paired_screening_family_summary.csv"),
            "paired_screening_episode_metrics": str(output_root / "paired_screening_episode_metrics.csv"),
            "paired_screening_family_episode_metrics": str(output_root / "paired_screening_family_episode_metrics.csv"),
            "label_distribution_overview": {
                "png": str(output_root / "label_distribution_overview.png"),
                "svg": str(output_root / "label_distribution_overview.svg"),
                "pdf": str(output_root / "label_distribution_overview.pdf"),
            },
            "collection_build_overview": {
                "png": str(output_root / "collection_build_overview.png"),
                "svg": str(output_root / "collection_build_overview.svg"),
                "pdf": str(output_root / "collection_build_overview.pdf"),
            },
            "training_results_overview": {
                "png": str(output_root / "training_results_overview.png"),
                "svg": str(output_root / "training_results_overview.svg"),
                "pdf": str(output_root / "training_results_overview.pdf"),
            },
            "paired_screening_overview": {
                "png": str(output_root / "paired_screening_overview.png"),
                "svg": str(output_root / "paired_screening_overview.svg"),
                "pdf": str(output_root / "paired_screening_overview.pdf"),
            },
            "paired_screening_success_rate": {
                "png": str(output_root / "paired_screening_success_rate.png"),
                "svg": str(output_root / "paired_screening_success_rate.svg"),
                "pdf": str(output_root / "paired_screening_success_rate.pdf"),
            },
            "paired_screening_mean_force": {
                "png": str(output_root / "paired_screening_mean_force.png"),
                "svg": str(output_root / "paired_screening_mean_force.svg"),
                "pdf": str(output_root / "paired_screening_mean_force.pdf"),
            },
            "paired_screening_median_force": {
                "png": str(output_root / "paired_screening_median_force.png"),
                "svg": str(output_root / "paired_screening_median_force.svg"),
                "pdf": str(output_root / "paired_screening_median_force.pdf"),
            },
        },
    }
    _write_json(output_root / "evaluation_package_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an evaluation data package from the Track A artifacts.")
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete_v2_160_40_success_only",
        help="Artifact root containing the scene folders and summary outputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory to write the evaluation package into.",
    )
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    output_root = (args.output_root or (root / "evaluation_summary_v1")).expanduser().resolve()
    manifest = build_package(root, output_root)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
