from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.analysis.track_a_labels import (  # noqa: E402
    summarize_root_comparison,
    write_csv,
    write_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare residual-first labels against the legacy Track A projection.")
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = summarize_root_comparison(args.legacy_root, args.new_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_json(args.output_root / "legacy_comparison_summary.json", summary)
    rows = []
    for scene, row in summary["scenes"].items():
        rows.append(
            {
                "scene": scene,
                "old_residual_min": row["old_residual_min"],
                "old_residual_max": row["old_residual_max"],
                "old_residual_mean": row["old_residual_mean"],
                "old_residual_std": row["old_residual_std"],
                "new_residual_min": row["new_residual_min"],
                "new_residual_max": row["new_residual_max"],
                "new_residual_mean": row["new_residual_mean"],
                "new_residual_std": row["new_residual_std"],
                "old_saturation_rate": row["old_saturation_rate"],
                "new_saturation_rate": row["new_saturation_rate"],
                "old_positive_fraction": row["old_positive_fraction"],
                "old_negative_fraction": row["old_negative_fraction"],
                "new_positive_fraction": row["new_positive_fraction"],
                "new_negative_fraction": row["new_negative_fraction"],
                "correlation_old_new": row["correlation_old_new"],
                "mean_absolute_difference": row["mean_absolute_difference"],
                "contact_phase_difference": row["contact_phase_difference"],
                "high_force_phase_difference": row["high_force_phase_difference"],
                "contact_phase_mean_absolute_difference": row["contact_phase_mean_absolute_difference"],
                "high_force_phase_mean_absolute_difference": row["high_force_phase_mean_absolute_difference"],
                "high_force_threshold": row["high_force_threshold"],
            }
        )
    if rows:
        write_csv(
            args.output_root / "comparison_scene_summary.csv",
            rows,
            list(rows[0].keys()),
        )
    print(f"wrote comparison outputs to: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
