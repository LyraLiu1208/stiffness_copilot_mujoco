from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.phase4_schema import validate_phase4_trace_arrays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Phase 4 fixed-impedance validation run.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)

    summary_path = args.run_dir / "summary.jsonl"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    checked = 0
    with summary_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            summary = json.loads(line)
            case_name = summary["case_name"]
            npz_path = args.run_dir / f"{case_name}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing trace for summary line {line_no}: {npz_path}")
            with np.load(npz_path) as arrays:
                validate_phase4_trace_arrays(dict(arrays), summary)
            checked += 1

    if checked == 0:
        raise ValueError(f"No Phase 4 traces found in {summary_path}")
    print(f"phase4_schema_ok cases={checked} run_dir={args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
