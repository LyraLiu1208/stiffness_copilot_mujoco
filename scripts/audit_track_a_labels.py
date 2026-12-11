from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.analysis.track_a_labels import (  # noqa: E402
    compute_legacy_comparison,
    summarize_root,
    summarize_root_comparison,
    write_csv,
    write_json,
)


def _flatten_scene_row(row: dict) -> dict:
    flat = {
        "scene": row["scene"],
        "dataset_path": row["dataset_path"],
        "renderer_mode": row.get("renderer_mode"),
        "fallback_used": row.get("fallback_used"),
        "training_data_valid": row.get("training_data_valid"),
        "training_data_valid_reason": row.get("training_data_valid_reason"),
        "force_sectorization_used": row.get("force_sectorization_used"),
        "sectorization": row.get("sectorization"),
        "sector_polar_bins": row.get("sector_polar_bins"),
        "sector_azimuth_bins": row.get("sector_azimuth_bins"),
        "num_force_sectors": row.get("num_force_sectors"),
        "sector_magnitude_percentile": row.get("sector_magnitude_percentile"),
        "label_projection": row["label_projection"],
        "residual_bound": row["residual_bound"],
        "baseline_k": row["baseline_k"],
        "diagnostic_k_min": row["diagnostic_k_min"],
        "diagnostic_k_max": row["diagnostic_k_max"],
        "residual_dim": row["residual_dim"],
        "residual_min": row["residual_min"],
        "residual_max": row["residual_max"],
        "residual_mean": row["residual_mean"],
        "residual_std": row["residual_std"],
        "residual_saturation_rate": row["residual_saturation_rate"],
        "positive_residual_fraction": row["positive_residual_fraction"],
        "negative_residual_fraction": row["negative_residual_fraction"],
        "near_zero_residual_fraction": row["near_zero_residual_fraction"],
        "near_zero_threshold": row["near_zero_threshold"],
        "diagnostic_physical_eig_min": row["diagnostic_physical_eig_min"],
        "diagnostic_physical_eig_max": row["diagnostic_physical_eig_max"],
        "diagnostic_physical_eig_mean": row["diagnostic_physical_eig_mean"],
        "spd_valid_fraction": row["spd_valid_fraction"],
        "contact_residual_mean": row["contact_residual_mean"],
        "noncontact_residual_mean": row["noncontact_residual_mean"],
        "high_force_residual_mean": row["high_force_residual_mean"],
        "high_force_threshold": row["high_force_threshold"],
        "label_projection_matches_residual_first": row["semantic_checks"]["residual_first_semantics"],
        "output_dims_ok": row["semantic_checks"]["output_dims_ok"],
        "residual_within_bounds": row["semantic_checks"]["residual_within_bounds"],
        "positive_residuals_present": row["semantic_checks"]["positive_residuals_present"],
        "negative_residuals_present": row["semantic_checks"]["negative_residuals_present"],
        "diagnostic_eig_can_exceed_600": row["semantic_checks"]["diagnostic_eig_can_exceed_600"],
        "legacy_full_range_primary_path_used": row["semantic_checks"]["legacy_full_range_primary_path_used"],
        "primary_supervision_target": row["primary_supervision_target"],
        "primary_target_space": row["primary_target_space"],
        "residual_to_physical_semantics": row["residual_to_physical_semantics"],
        "physical_stiffness_matrix_target_role": row.get("physical_stiffness_matrix_target_role"),
        "label_k_range_role": row.get("label_k_range_role"),
        "label_k_min": row["label_k_min"],
        "label_k_max": row["label_k_max"],
        "label_k_min_deprecated": row["label_k_min_deprecated"],
        "label_k_max_deprecated": row["label_k_max_deprecated"],
    }
    star = row.get("star_specific")
    flat["l21_min"] = None
    flat["l21_max"] = None
    flat["l21_mean"] = None
    flat["l21_std"] = None
    flat["l21_saturation_rate"] = None
    if star:
        flat["l21_min"] = star["l21_min"]
        flat["l21_max"] = star["l21_max"]
        flat["l21_mean"] = star["l21_mean"]
        flat["l21_std"] = star["l21_std"]
        flat["l21_saturation_rate"] = star["l21_saturation_rate"]
    return flat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit residual-first Track A labels.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, default=None, help="Optional legacy dataset root for comparison output.")
    args = parser.parse_args(argv)

    _, scene_rows = summarize_root(args.input_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    csv_rows = [_flatten_scene_row(row) for row in scene_rows]
    csv_fields = list(csv_rows[0].keys()) if csv_rows else [
        "scene",
        "dataset_path",
        "renderer_mode",
        "fallback_used",
        "training_data_valid",
        "training_data_valid_reason",
        "force_sectorization_used",
        "sectorization",
        "sector_polar_bins",
        "sector_azimuth_bins",
        "num_force_sectors",
        "sector_magnitude_percentile",
        "label_projection",
        "residual_bound",
        "baseline_k",
        "diagnostic_k_min",
        "diagnostic_k_max",
        "residual_dim",
        "residual_min",
        "residual_max",
        "residual_mean",
        "residual_std",
        "residual_saturation_rate",
        "positive_residual_fraction",
        "negative_residual_fraction",
        "near_zero_residual_fraction",
        "near_zero_threshold",
        "diagnostic_physical_eig_min",
        "diagnostic_physical_eig_max",
        "diagnostic_physical_eig_mean",
        "spd_valid_fraction",
        "contact_residual_mean",
        "noncontact_residual_mean",
        "high_force_residual_mean",
        "high_force_threshold",
        "label_projection_matches_residual_first",
        "output_dims_ok",
        "residual_within_bounds",
        "positive_residuals_present",
        "negative_residuals_present",
        "diagnostic_eig_can_exceed_600",
        "legacy_full_range_primary_path_used",
        "primary_supervision_target",
        "primary_target_space",
        "residual_to_physical_semantics",
        "physical_stiffness_matrix_target_role",
        "label_k_range_role",
        "label_k_min",
        "label_k_max",
        "label_k_min_deprecated",
        "label_k_max_deprecated",
        "l21_min",
        "l21_max",
        "l21_mean",
        "l21_std",
        "l21_saturation_rate",
    ]
    write_csv(args.output_root / "scene_summary.csv", csv_rows, csv_fields)

    residual_distribution_summary = {
        "input_root": str(args.input_root),
        "near_zero_threshold_fraction_of_residual_bound": 0.10,
        "scenes": {
            row["scene"]: {
                "label_projection": row["label_projection"],
                "residual_bound": row["residual_bound"],
                "baseline_k": row["baseline_k"],
                "diagnostic_k_min": row["diagnostic_k_min"],
                "diagnostic_k_max": row["diagnostic_k_max"],
                "residual_distribution": row["residual_distribution"],
                "residual_saturation_rate": row["residual_saturation_rate"],
                "positive_residual_fraction": row["positive_residual_fraction"],
                "negative_residual_fraction": row["negative_residual_fraction"],
                "near_zero_residual_fraction": row["near_zero_residual_fraction"],
                "near_zero_threshold": row["near_zero_threshold"],
                "contact_residual_mean": row["contact_residual_mean"],
                "noncontact_residual_mean": row["noncontact_residual_mean"],
                "high_force_residual_mean": row["high_force_residual_mean"],
                "high_force_threshold": row["high_force_threshold"],
                "star_specific": row["star_specific"],
            }
            for row in scene_rows
        },
    }
    physical_diagnostic_summary = {
        "input_root": str(args.input_root),
        "scenes": {
            row["scene"]: {
                "diagnostic_physical_eig_min": row["diagnostic_physical_eig_min"],
                "diagnostic_physical_eig_max": row["diagnostic_physical_eig_max"],
                "diagnostic_physical_eig_mean": row["diagnostic_physical_eig_mean"],
                "spd_valid_fraction": row["spd_valid_fraction"],
                "physical_diagnostic_distribution": row["physical_diagnostic_distribution"],
                "star_specific": row["star_specific"],
            }
            for row in scene_rows
        },
    }

    if args.legacy_root is not None:
        legacy_comparison_summary = summarize_root_comparison(args.legacy_root, args.input_root)
    else:
        legacy_comparison_summary = {
            "legacy_root": None,
            "new_root": str(args.input_root),
            "note": "legacy comparison not requested in this audit run.",
            "scenes": {},
            "scene_rows": [],
        }

    write_json(args.output_root / "residual_distribution_summary.json", residual_distribution_summary)
    write_json(args.output_root / "physical_diagnostic_summary.json", physical_diagnostic_summary)
    write_json(args.output_root / "legacy_comparison_summary.json", legacy_comparison_summary)
    write_json(
        args.output_root / "scene_checks.json",
        {
            "input_root": str(args.input_root),
            "scene_count": len(scene_rows),
            "rows": scene_rows,
        },
    )

    print(f"wrote audit outputs to: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
