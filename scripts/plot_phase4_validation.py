from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.phase4_schema import VALIDATION_PHASES, validate_phase4_trace_arrays


IMPEDANCE_MAX_TORQUE_COL = 56
IMPEDANCE_SATURATION_COL = 57


def _load_rows(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "summary.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_run(run_dir: Path, *, max_cases: int | None) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(run_dir / ".cache"))
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plotting. Use an Anaconda Python with matplotlib.") from exc

    rows = _load_rows(run_dir)
    if max_cases is not None:
        rows = rows[:max_cases]

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    offset_norms = []
    final_depths = []
    max_normals = []
    contact_flags = []

    for row in rows:
        case_name = str(row["case_name"])
        with np.load(run_dir / f"{case_name}.npz") as data:
            arrays = dict(data)
        validate_phase4_trace_arrays(arrays, row)

        time = arrays["time"]
        info = arrays["info"]
        impedance = arrays["impedance"]
        phase = arrays["phase"]

        depth = info[:, 0]
        lateral = info[:, 1]
        normal = info[:, 6]
        max_torque = impedance[:, IMPEDANCE_MAX_TORQUE_COL]
        saturation = impedance[:, IMPEDANCE_SATURATION_COL]
        offset_norm = float(np.linalg.norm(np.asarray(row["xy_offset"], dtype=float)))

        offset_norms.append(offset_norm)
        final_depths.append(float(row["final_depth"]))
        max_normals.append(float(row["max_normal_force"]))
        contact_flags.append(bool(row["hole_contact_detected"]))

        fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
        fig.suptitle(
            f"case={case_name} gain={row.get('gain_profile', 'unknown')} offset={offset_norm:.3f}m contact={row['hole_contact_detected']}",
            fontsize=11,
        )
        axes[0].plot(time, depth)
        axes[0].axhline(0.03, color="0.5", linestyle="--", linewidth=1)
        axes[0].set_ylabel("depth [m]")

        axes[1].plot(time, lateral)
        axes[1].set_ylabel("lateral [m]")

        axes[2].plot(time, normal)
        axes[2].set_ylabel("normal [N]")

        axes[3].plot(time, max_torque)
        axes[3].step(time, saturation * max(max_torque.max(), 1.0), where="post", alpha=0.35, label="saturation")
        axes[3].set_ylabel("max tau [Nm]")
        axes[3].legend(loc="upper right")

        axes[4].step(time, phase, where="post")
        axes[4].set_yticks(range(len(VALIDATION_PHASES)))
        axes[4].set_yticklabels(VALIDATION_PHASES)
        axes[4].set_ylabel("phase")
        axes[4].set_xlabel("time [s]")

        onset_step = int(row.get("contact_onset_step", -1))
        jam_step = int(row.get("jam_onset_step", -1))
        for axis in axes:
            if 0 <= onset_step < len(time):
                axis.axvline(time[onset_step], color="tab:red", linestyle=":", linewidth=1)
            if 0 <= jam_step < len(time):
                axis.axvline(time[jam_step], color="tab:purple", linestyle="--", linewidth=1)
            axis.grid(True, alpha=0.25)

        fig.tight_layout()
        fig.savefig(plots_dir / f"{case_name}_timeseries.png", dpi=150)
        plt.close(fig)

    if rows:
        order = np.argsort(offset_norms)
        offsets = np.asarray(offset_norms)[order]
        depths = np.asarray(final_depths)[order]
        normals = np.asarray(max_normals)[order]
        contacts = np.asarray(contact_flags, dtype=float)[order]

        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
        gain_profiles = sorted({str(row.get("gain_profile", "unknown")) for row in rows})
        fig.suptitle(f"Phase 4 offset sweep summary ({', '.join(gain_profiles)})", fontsize=11)
        axes[0].plot(offsets, depths, marker="o")
        axes[0].axhline(0.03, color="0.5", linestyle="--", linewidth=1)
        axes[0].set_ylabel("final depth [m]")
        axes[1].plot(offsets, normals, marker="o")
        axes[1].set_ylabel("max normal [N]")
        axes[2].step(offsets, contacts, where="mid")
        axes[2].set_ylabel("hole contact")
        axes[2].set_xlabel("lateral offset norm [m]")
        for axis in axes:
            axis.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "offset_sweep_summary.png", dpi=150)
        plt.close(fig)

    print(f"wrote plots: {plots_dir}")
    return plots_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Phase 4 fixed-impedance validation traces.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args(argv)
    plot_run(args.run_dir, max_cases=args.max_cases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
