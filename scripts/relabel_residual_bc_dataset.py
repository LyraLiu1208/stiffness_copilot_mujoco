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


def _token(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p").replace("-", "m")


def default_output_for(input_path: Path, *, label_k_min: float, label_k_max: float, residual_bound: float | None) -> Path:
    with np.load(input_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    scene = metadata.get("scene", "unknown")
    difficulty = metadata.get("difficulty", "unknown")
    episodes = metadata.get("num_episodes", "unknown")
    seed = metadata.get("seed", "unknown")
    bound = residual_bound
    if bound is None:
        spec = metadata.get("base_stiffness_spec", {})
        bounds = spec.get("residual_bounds", [None])
        bound = bounds[0]
    suffix = f"k{_token(label_k_min)}_{_token(label_k_max)}_b{_token(float(bound))}"
    return DEFAULT_OUTPUT_ROOT / "label_bound_sweep" / f"{scene}_{difficulty}_{episodes}ep_{suffix}_seed{seed}_residual_bc.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relabel a residual BC dataset without rerunning MuJoCo rollouts.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--label-k-min", type=float, required=True)
    parser.add_argument("--label-k-max", type=float, required=True)
    parser.add_argument("--residual-bound", type=float, default=None)
    args = parser.parse_args(argv)

    output = args.output or default_output_for(
        args.dataset,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        residual_bound=args.residual_bound,
    )
    result = relabel_residual_dataset(
        args.dataset,
        output,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        residual_bound=args.residual_bound,
    )
    print(f"wrote: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
