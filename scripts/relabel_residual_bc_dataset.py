from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_dataset import DEFAULT_OUTPUT_ROOT, relabel_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_label_projection import (  # noqa: E402
    LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2,
    LABEL_PROJECTION_LEGACY,
    LABEL_PROJECTION_RESIDUAL_FIRST,
)


def _token(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p").replace("-", "m")


def default_output_for(
    input_path: Path,
    *,
    label_projection: str,
    label_k_min: float | None,
    label_k_max: float | None,
    residual_bound: float | None,
) -> Path:
    if input_path.is_dir():
        candidate = input_path / "eligible_residual_bc.npz"
        if not candidate.exists():
            raise FileNotFoundError(f"{input_path} is a directory but does not contain eligible_residual_bc.npz.")
        input_path = candidate
    with np.load(input_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    scene = metadata.get("scene", "unknown")
    setting_id = metadata.get("setting_id") or metadata.get("difficulty", "unknown")
    episodes = metadata.get("num_episodes", "unknown")
    seed = metadata.get("seed", "unknown")
    bound = residual_bound
    if bound is None:
        spec = metadata.get("base_stiffness_spec", {})
        bounds = spec.get("residual_bounds", [None])
        bound = bounds[0]
    if label_projection == LABEL_PROJECTION_LEGACY:
        suffix = f"legacy_k{_token(float(label_k_min))}_{_token(float(label_k_max))}_b{_token(float(bound))}"
    elif label_projection == LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2:
        suffix = f"contact_gated_centered_v2_b{_token(float(bound))}"
    else:
        suffix = f"residual_first_b{_token(float(bound))}"
    return DEFAULT_OUTPUT_ROOT / "residual_first_relabels" / f"{scene}_{setting_id}_{episodes}ep_{suffix}_seed{seed}_residual_bc.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relabel a residual BC dataset without rerunning MuJoCo rollouts.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--label-projection",
        choices=(LABEL_PROJECTION_RESIDUAL_FIRST, LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2, LABEL_PROJECTION_LEGACY),
        default=LABEL_PROJECTION_RESIDUAL_FIRST,
    )
    parser.add_argument("--label-k-min", type=float, default=None, help="Required only with legacy projection.")
    parser.add_argument("--label-k-max", type=float, default=None, help="Required only with legacy projection.")
    parser.add_argument("--residual-bound", type=float, default=None)
    parser.add_argument("--baseline-k", type=float, default=600.0)
    parser.add_argument("--diagnostic-k-min", type=float, default=300.0)
    parser.add_argument("--diagnostic-k-max", type=float, default=900.0)
    parser.add_argument("--l21-coupling-percentile", type=float, default=95.0)
    parser.add_argument("--contact-gate-low", type=float, default=1.0)
    parser.add_argument("--contact-gate-high", type=float, default=10.0)
    parser.add_argument("--neutral-contact-threshold", type=float, default=10.0)
    parser.add_argument("--min-calibration-samples", type=int, default=8)
    args = parser.parse_args(argv)
    if args.label_projection == LABEL_PROJECTION_LEGACY and (args.label_k_min is None or args.label_k_max is None):
        raise ValueError("--label-k-min and --label-k-max are required with legacy projection.")

    dataset_path = args.dataset
    if dataset_path.is_dir():
        candidate = dataset_path / "eligible_residual_bc.npz"
        if not candidate.exists():
            raise FileNotFoundError(f"{dataset_path} is a directory but does not contain eligible_residual_bc.npz.")
        dataset_path = candidate
    output = args.output or default_output_for(
        dataset_path,
        label_projection=args.label_projection,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        residual_bound=args.residual_bound,
    )
    result = relabel_residual_dataset(
        dataset_path,
        output,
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
