from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "phase4_validation"
DEFAULT_OFFSETS = ("0.000", "0.012", "0.014", "0.016")
DEFAULT_PROFILES = ("soft", "nominal", "stiff")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 fixed-impedance gain sensitivity validation.")
    parser.add_argument("--run-prefix", default=None)
    parser.add_argument("--profile", action="append", choices=DEFAULT_PROFILES)
    parser.add_argument("--offset-sweep", nargs="+", default=list(DEFAULT_OFFSETS))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--print-every", type=int, default=0)
    args = parser.parse_args(argv)

    profiles = tuple(args.profile) if args.profile else DEFAULT_PROFILES
    run_prefix = args.run_prefix or datetime.now().strftime("phase4_gain_sweep_%Y%m%d_%H%M%S")
    python = sys.executable
    run_dirs = []

    for profile in profiles:
        run_id = f"{run_prefix}_{profile}"
        command = [
            python,
            str(ROOT / "scripts" / "run_fixed_impedance_contact_validation.py"),
            "--run-id",
            run_id,
            "--output-root",
            str(args.output_root),
            "--gain-profile",
            profile,
            "--offset-sweep",
            *[str(offset) for offset in args.offset_sweep],
            "--print-every",
            str(args.print_every),
        ]
        subprocess.run(command, check=True, cwd=ROOT)
        run_dir = args.output_root / run_id
        subprocess.run([python, str(ROOT / "scripts" / "check_phase4_validation_schema.py"), str(run_dir)], check=True, cwd=ROOT)
        subprocess.run([python, str(ROOT / "scripts" / "analyze_phase4_validation.py"), str(run_dir)], check=True, cwd=ROOT)
        run_dirs.append(run_dir)

    print("phase4_gain_sweep_ok")
    for run_dir in run_dirs:
        print(f"  {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
