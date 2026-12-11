from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.analysis.track_a_labels import load_dataset  # noqa: E402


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


def _shape(value: np.ndarray) -> list[int]:
    return [int(dim) for dim in np.asarray(value).shape]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect residual BC dataset keys, shapes, and key metadata fields.")
    parser.add_argument("path", type=Path, help="Dataset root, scene root, or eligible_residual_bc.npz path.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable text.")
    args = parser.parse_args(argv)

    record = load_dataset(args.path)
    arrays = record.arrays
    metadata = record.metadata
    image_keys = [
        key
        for key, value in arrays.items()
        if isinstance(value, np.ndarray) and value.ndim >= 4 and value.dtype == np.uint8
    ]
    payload = {
        "dataset_path": str(record.path),
        "scene": record.name,
        "npz_keys": sorted(arrays.keys()),
        "array_shapes": {key: _shape(value) for key, value in arrays.items()},
        "image_like_keys": image_keys,
        "metadata_fields": {
            "renderer_mode": metadata.get("renderer_mode"),
            "fallback_used": metadata.get("fallback_used"),
            "training_data_valid": metadata.get("training_data_valid"),
            "training_data_valid_reason": metadata.get("training_data_valid_reason"),
            "label_projection": metadata.get("label_projection"),
            "primary_supervision_target": metadata.get("primary_supervision_target"),
            "primary_target_space": metadata.get("primary_target_space"),
            "physical_stiffness_matrix_target_role": metadata.get("physical_stiffness_matrix_target_role"),
            "label_k_range_role": metadata.get("label_k_range_role"),
            "contact_gate_applied": metadata.get("contact_gate_applied"),
            "free_space_residual_policy": metadata.get("free_space_residual_policy"),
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
            "residual_group_target_neutral": metadata.get("residual_group_target_neutral"),
            "selected_score_names": metadata.get("selected_score_names"),
            "selected_K_norm_range": metadata.get("selected_K_norm_range"),
            "selected_K_norm_neutral": metadata.get("selected_K_norm_neutral"),
            "force_sectorization_used": metadata.get("force_sectorization_used"),
            "sectorization": metadata.get("sectorization"),
            "sector_polar_bins": metadata.get("sector_polar_bins"),
            "sector_azimuth_bins": metadata.get("sector_azimuth_bins"),
            "num_force_sectors": metadata.get("num_force_sectors"),
            "sector_magnitude_percentile": metadata.get("sector_magnitude_percentile"),
            "task_state_shape": _shape(arrays["task_state"]) if "task_state" in arrays else None,
            "task_state_6d_shape": _shape(arrays["task_state_6d"]) if "task_state_6d" in arrays else None,
            "privileged_task_state_6d_shape": _shape(arrays["privileged_task_state_6d"]) if "privileged_task_state_6d" in arrays else None,
            "residual_group_target_shape": _shape(arrays["residual_group_target"]) if "residual_group_target" in arrays else None,
        },
    }

    if args.json:
        print(json.dumps(_json_ready(payload), indent=2, sort_keys=True))
        return 0

    print(f"dataset_path: {payload['dataset_path']}")
    print(f"scene: {payload['scene']}")
    print(f"npz_keys: {payload['npz_keys']}")
    print(f"image_like_keys: {payload['image_like_keys']}")
    print(f"task_state_shape: {payload['metadata_fields']['task_state_shape']}")
    print(f"task_state_6d_shape: {payload['metadata_fields']['task_state_6d_shape']}")
    print(f"privileged_task_state_6d_shape: {payload['metadata_fields']['privileged_task_state_6d_shape']}")
    print(f"residual_group_target_shape: {payload['metadata_fields']['residual_group_target_shape']}")
    print("metadata_fields:")
    for key, value in payload["metadata_fields"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
