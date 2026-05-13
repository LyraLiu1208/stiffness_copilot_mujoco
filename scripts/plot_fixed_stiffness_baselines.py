from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.plots import plot_fixed_stiffness_baselines  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot per-baseline fixed-stiffness evaluation summaries.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)

    output_paths = plot_fixed_stiffness_baselines(args.run_dir)
    print(f"wrote_plots={len(output_paths)}")
    for path in output_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

