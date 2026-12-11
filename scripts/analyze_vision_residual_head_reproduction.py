from __future__ import annotations

import argparse
import inspect
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.vision_residual_dataset import load_vision_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.vision_residual_stiffness import load_image_only_residual_bc_policy  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "vision_head_v2_reproduction"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _safe_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    if values.size == 0:
        return np.zeros(values.shape[1] if values.ndim > 1 else 1, dtype=np.float32)
    return np.mean(values, axis=axis)


def _safe_std(values: np.ndarray, axis: int = 0) -> np.ndarray:
    if values.size == 0:
        return np.zeros(values.shape[1] if values.ndim > 1 else 1, dtype=np.float32)
    return np.std(values, axis=axis)


def _encode_policy_features(policy, rgb_images: np.ndarray, *, batch_size: int) -> np.ndarray:
    encode_fn = policy.encoder.encode
    accepts_batch_size = "batch_size" in inspect.signature(encode_fn).parameters
    encoded_batches: list[np.ndarray] = []
    for start in range(0, rgb_images.shape[0], batch_size):
        stop = min(start + batch_size, rgb_images.shape[0])
        if accepts_batch_size:
            encoded = encode_fn(rgb_images[start:stop], batch_size=batch_size)
        else:
            encoded = encode_fn(rgb_images[start:stop])
        if hasattr(encoded, "detach"):
            encoded = encoded.detach().cpu().numpy()
        encoded_batches.append(np.asarray(encoded, dtype=np.float32))
    return np.concatenate(encoded_batches, axis=0)


def _predict_policy(policy, features: np.ndarray) -> np.ndarray:
    import torch

    head = policy.head
    head.eval()
    outputs: list[np.ndarray] = []
    batch_size = 256
    for start in range(0, features.shape[0], batch_size):
        stop = min(start + batch_size, features.shape[0])
        x = np.asarray(features[start:stop], dtype=np.float32)
        x_norm = (x - policy.x_mean) / policy.x_std
        with torch.no_grad():
            pred = head(torch.as_tensor(x_norm, dtype=torch.float32)).detach().cpu().numpy()
        pred = np.asarray(pred, dtype=np.float32) * policy.y_std + policy.y_mean
        outputs.append(pred)
    return np.concatenate(outputs, axis=0)


def _bounded_residual(raw: np.ndarray, bound: float) -> np.ndarray:
    return bound * np.tanh(raw / max(bound, 1e-12))


def _long_rows(
    *,
    sample_indices: np.ndarray,
    labels: np.ndarray,
    predictions: np.ndarray,
    baseline: np.ndarray,
    active_names: tuple[str, ...],
    contact: np.ndarray,
    phase_id: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row_index, sample_index in enumerate(sample_indices):
        for dim_index, name in enumerate(active_names):
            row = {
                "sample_index": int(sample_index),
                "active_name": str(name),
                "dim_index": int(dim_index),
                "label": float(labels[row_index, dim_index]),
                "prediction": float(predictions[row_index, dim_index]),
                "baseline": float(baseline[dim_index]),
                "error": float(predictions[row_index, dim_index] - labels[row_index, dim_index]),
                "contact": int(contact[row_index]),
            }
            if phase_id is not None:
                row["phase_id"] = int(phase_id[row_index])
            rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _maybe_write_curve_png(path: Path, labels: np.ndarray, predictions: np.ndarray, baseline: np.ndarray, active_names: tuple[str, ...]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return False

    dims = labels.shape[1]
    fig, axes = plt.subplots(dims, 1, figsize=(12, max(3.5, 2.6 * dims)), sharex=True)
    if dims == 1:
        axes = [axes]
    x = np.arange(labels.shape[0])
    for dim_index, ax in enumerate(axes):
        ax.plot(x, labels[:, dim_index], label="label", linewidth=1.6)
        ax.plot(x, predictions[:, dim_index], label="prediction", linewidth=1.2)
        ax.axhline(float(baseline[dim_index]), color="black", linestyle="--", linewidth=1.0, label="baseline")
        ax.set_ylabel(str(active_names[dim_index]))
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("sample index")
    axes[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze how well a vision residual head reproduces its labels.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--scene", type=str, default=None)
    args = parser.parse_args(argv)

    dataset = load_vision_residual_dataset(args.dataset, input_mode="image_only", require_native_renderer=True)
    policy = load_image_only_residual_bc_policy(args.policy)
    if policy.input_mode != "image_only":
        raise ValueError(f"Expected image_only policy, observed {policy.input_mode!r}.")
    if dataset.rgb_images is None:
        raise ValueError("Dataset is missing rgb_images.")
    if dataset.residual_group_target is None:
        raise ValueError("Dataset is missing residual_group_target.")

    scene_name = args.scene or str(dataset.metadata.get("scene") or dataset.metadata.get("setting_id") or "vision")
    output_root = args.output_root / scene_name / args.policy.stem
    _ensure_dir(output_root)

    features = _encode_policy_features(policy, dataset.rgb_images, batch_size=args.batch_size)
    prediction_raw = _predict_policy(policy, features)
    label_raw = np.asarray(dataset.residual_group_target, dtype=np.float32)
    residual_bound = float(policy.base_spec.residual_bounds.max())
    prediction_bounded = _bounded_residual(prediction_raw, residual_bound)
    label_bounded = _bounded_residual(label_raw, residual_bound)
    baseline = np.zeros(label_raw.shape[1], dtype=np.float32)
    if dataset.phase_id is not None:
        phase_id = np.asarray(dataset.phase_id, dtype=int)
    else:
        phase_id = None
    if dataset.contact_force_world is not None:
        contact_force_norm = np.linalg.norm(dataset.contact_force_world, axis=1)
        contact_mask = contact_force_norm > 1e-6
    else:
        contact_mask = np.zeros(label_raw.shape[0], dtype=bool)

    insert_phase_mask = None
    if phase_id is not None:
        insert_phase_mask = (phase_id == 2) | (phase_id == 3)

    mae_all = np.mean(np.abs(prediction_bounded - label_bounded), axis=0)
    mae_contact = np.mean(np.abs(prediction_bounded[contact_mask] - label_bounded[contact_mask]), axis=0) if np.any(contact_mask) else np.full(label_raw.shape[1], np.nan)
    mae_insert = (
        np.mean(np.abs(prediction_bounded[insert_phase_mask] - label_bounded[insert_phase_mask]), axis=0)
        if insert_phase_mask is not None and np.any(insert_phase_mask)
        else None
    )
    sign_accuracy = np.mean(np.sign(prediction_bounded) == np.sign(label_bounded), axis=0)
    magnitude_ratio = float(np.mean(np.abs(prediction_bounded)) / max(np.mean(np.abs(label_bounded)), 1e-8))
    prediction_saturation_rate = float(np.mean(np.abs(prediction_bounded) >= 0.95 * residual_bound))
    per_dim_saturation = np.mean(np.abs(prediction_bounded) >= 0.95 * residual_bound, axis=0)

    rows = _long_rows(
        sample_indices=np.arange(label_raw.shape[0]),
        labels=label_bounded,
        predictions=prediction_bounded,
        baseline=baseline,
        active_names=tuple(str(name) for name in policy.base_spec.active_group_names),
        contact=contact_mask.astype(int),
        phase_id=phase_id,
    )
    _write_csv(output_root / "curve_long.csv", rows)

    curve_png_written = _maybe_write_curve_png(
        output_root / "curve.png",
        labels=label_bounded,
        predictions=prediction_bounded,
        baseline=baseline,
        active_names=tuple(str(name) for name in policy.base_spec.active_group_names),
    )

    summary = {
        "scene": scene_name,
        "dataset": str(args.dataset),
        "policy": str(args.policy),
        "head_type": policy.head_type,
        "head_hidden_dims": list(policy.hidden_dims),
        "residual_bound": residual_bound,
        "active_names": list(str(name) for name in policy.base_spec.active_group_names),
        "output_dim": int(label_raw.shape[1]),
        "all_sample_mae": mae_all.tolist(),
        "contact_only_mae": mae_contact.tolist() if np.any(contact_mask) else None,
        "insert_phase_mae": mae_insert.tolist() if mae_insert is not None else None,
        "per_dim_mae": mae_all.tolist(),
        "per_dim_sign_accuracy": sign_accuracy.tolist(),
        "prediction_label_magnitude_ratio": magnitude_ratio,
        "prediction_saturation_rate": prediction_saturation_rate,
        "prediction_saturation_rate_per_dim": per_dim_saturation.tolist(),
        "num_samples": int(label_raw.shape[0]),
        "num_contact_samples": int(np.sum(contact_mask)),
        "num_insert_samples": int(np.sum(insert_phase_mask)) if insert_phase_mask is not None else None,
        "curve_csv": str(output_root / "curve_long.csv"),
        "curve_png": str(output_root / "curve.png") if curve_png_written else None,
        "label_mean": _safe_mean(label_bounded).tolist(),
        "label_std": _safe_std(label_bounded).tolist(),
        "prediction_mean": _safe_mean(prediction_bounded).tolist(),
        "prediction_std": _safe_std(prediction_bounded).tolist(),
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
