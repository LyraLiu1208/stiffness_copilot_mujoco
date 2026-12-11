from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.visualization.live_fixed_baseline import view_fixed_stiffness_baseline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View a live MuJoCo rollout for a fixed stiffness baseline.")
    parser.add_argument("--baseline", choices=("low", "high"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--xy-offset", type=float, nargs=2, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--print-every", type=int, default=250)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--gain-config", type=Path, default=None)
    args = parser.parse_args(argv)

    xy_offset = None if args.xy_offset is None else np.asarray(args.xy_offset, dtype=float)
    view_fixed_stiffness_baseline(
        baseline=args.baseline,
        seed=args.seed,
        xy_offset=xy_offset,
        duration=args.duration,
        print_every=args.print_every,
        config_path=args.config,
        gain_config_path=args.gain_config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

