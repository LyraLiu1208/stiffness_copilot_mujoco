from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.schema import validate_episode_arrays


def validate_run(run_dir: Path) -> None:
    summary_path = run_dir / "summary.jsonl"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    rows = [json.loads(line) for line in summary_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No summary rows found in {summary_path}")

    for row in rows:
        episode_file = row.get("episode_file")
        if not episode_file:
            raise ValueError(f"Summary row is missing episode_file: {row}")
        episode_path = run_dir / episode_file
        if not episode_path.exists():
            raise FileNotFoundError(f"Missing episode file: {episode_path}")
        with np.load(episode_path) as data:
            arrays = {key: data[key] for key in ("obs", "u_ref", "info", "phase", "time")}
        validate_episode_arrays(arrays, row)

    print(f"schema_ok episodes={len(rows)} run_dir={run_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Phase 3 scripted dataset schema.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    validate_run(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
