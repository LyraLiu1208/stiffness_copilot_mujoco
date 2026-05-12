from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


PHASE_NAMES = ("approach", "align", "descend", "insert", "done")


def _load_rows(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "summary.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def _phase_name(phase_id: int) -> str:
    if 0 <= phase_id < len(PHASE_NAMES):
        return PHASE_NAMES[phase_id]
    return f"unknown_{phase_id}"


def _selected_rows(rows: list[dict], max_episodes: int) -> list[dict]:
    selected: list[dict] = []
    seen_scenarios: set[str] = set()
    for row in rows:
        scenario = str(row["scenario"])
        if scenario not in seen_scenarios:
            selected.append(row)
            seen_scenarios.add(scenario)
        if len(selected) >= max_episodes:
            return selected
    for row in rows:
        if row not in selected:
            selected.append(row)
        if len(selected) >= max_episodes:
            break
    return selected


def plot_run(run_dir: Path, *, max_episodes: int) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(run_dir / ".cache"))
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plotting. Install it or use an Anaconda Python with matplotlib.") from exc

    rows = _selected_rows(_load_rows(run_dir), max_episodes)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    for row in rows:
        data = np.load(run_dir / row["episode_file"])
        time = data["time"]
        info = data["info"]
        phase = data["phase"]
        depth = info[:, 0]
        lateral = info[:, 1]
        normal_force = info[:, 6]
        contact_state = info[:, 8]

        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        fig.suptitle(
            f"episode={row['episode_id']} scenario={row['scenario']} failure={row['failure_mode']}",
            fontsize=11,
        )
        axes[0].plot(time, depth)
        axes[0].axhline(0.03, color="0.5", linestyle="--", linewidth=1)
        axes[0].set_ylabel("depth [m]")

        axes[1].plot(time, lateral)
        axes[1].set_ylabel("lateral [m]")

        axes[2].plot(time, normal_force)
        axes[2].set_ylabel("force proxy [N]")

        axes[3].step(time, phase, where="post", label="phase")
        axes[3].step(time, contact_state, where="post", label="contact", alpha=0.7)
        axes[3].set_yticks(range(len(PHASE_NAMES)))
        axes[3].set_yticklabels(PHASE_NAMES)
        axes[3].set_ylabel("phase/contact")
        axes[3].set_xlabel("time [s]")
        axes[3].legend(loc="upper left")

        onset_step = int(row.get("contact_onset_step", -1))
        jam_step = int(row.get("jam_onset_step", -1))
        for axis in axes:
            if 0 <= onset_step < len(time):
                axis.axvline(time[onset_step], color="tab:red", linestyle=":", linewidth=1)
            if 0 <= jam_step < len(time):
                axis.axvline(time[jam_step], color="tab:purple", linestyle="--", linewidth=1)
            axis.grid(True, alpha=0.25)

        fig.tight_layout()
        output = plots_dir / f"episode_{int(row['episode_id']):04d}_timeseries.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)

    print(f"wrote plots: {plots_dir}")
    return plots_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Phase 3 scripted run time-series.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--max-episodes", type=int, default=6)
    args = parser.parse_args(argv)
    plot_run(args.run_dir, max_episodes=args.max_episodes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
