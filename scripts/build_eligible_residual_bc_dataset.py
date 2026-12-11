from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    build_eligible_residual_dataset_from_raw,
)
from stiffness_copilot_mujoco.learning.residual_label_projection import (  # noqa: E402
    LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2,
    LABEL_PROJECTION_LEGACY,
    LABEL_PROJECTION_RESIDUAL_FIRST,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build eligible residual-BC labels from a raw collection artifact without rerunning MuJoCo."
    )
    parser.add_argument("raw_dataset", type=Path, help="Path to raw_collection.npz or a collection root directory.")
    parser.add_argument("--output", type=Path, default=None, help="Output eligible_residual_bc.npz path.")
    parser.add_argument("--label-neighbors", type=int, default=32)
    parser.add_argument("--knn-block-size", type=int, default=1024)
    parser.add_argument(
        "--label-projection",
        choices=(LABEL_PROJECTION_RESIDUAL_FIRST, LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2, LABEL_PROJECTION_LEGACY),
        default=LABEL_PROJECTION_RESIDUAL_FIRST,
    )
    parser.add_argument("--label-k-min", type=float, default=300.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--label-k-max", type=float, default=600.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--baseline-k", type=float, default=600.0)
    parser.add_argument("--diagnostic-k-min", type=float, default=300.0)
    parser.add_argument("--diagnostic-k-max", type=float, default=900.0)
    parser.add_argument("--residual-bound", type=float, default=None)
    parser.add_argument("--l21-coupling-percentile", type=float, default=95.0)
    parser.add_argument("--contact-gate-low", type=float, default=1.0)
    parser.add_argument("--contact-gate-high", type=float, default=10.0)
    parser.add_argument("--neutral-contact-threshold", type=float, default=10.0)
    parser.add_argument("--min-calibration-samples", type=int, default=8)
    args = parser.parse_args(argv)

    output = args.output or (args.raw_dataset.parent / "eligible_residual_bc.npz")
    result = build_eligible_residual_dataset_from_raw(
        args.raw_dataset,
        output_path=output,
        label_neighbors=args.label_neighbors,
        knn_block_size=args.knn_block_size,
        label_projection=args.label_projection,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        residual_bound=args.residual_bound,
        baseline_k=args.baseline_k,
        diagnostic_k_min=args.diagnostic_k_min,
        diagnostic_k_max=args.diagnostic_k_max,
        l21_coupling_percentile=args.l21_coupling_percentile,
        contact_gate_low=args.contact_gate_low,
        contact_gate_high=args.contact_gate_high,
        neutral_contact_threshold=args.neutral_contact_threshold,
        min_calibration_samples=args.min_calibration_samples,
    )
    print(f"wrote: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
