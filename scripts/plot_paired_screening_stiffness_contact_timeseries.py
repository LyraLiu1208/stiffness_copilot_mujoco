from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

MPLCONFIGDIR = Path("/private/tmp/matplotlib-cache")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
XDG_CACHE_HOME = Path("/private/tmp/.cache")
XDG_CACHE_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_HOME))

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT

PALETTE = {
    "baseline": "#5B6472",
    "residual": "#1F77B4",
    "contact": "#F5E4C6",
    "grid": "#C8CDD5",
    "success_box": "#CBD5E1",
    "success_fill": "#F8FAFC",
    "fail_box": "#FCA5A5",
    "fail_fill": "#FEF2F2",
}


@dataclass(frozen=True)
class EpisodeChoice:
    row: dict[str, str]


def apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
            "grid.color": "#6b7280",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot paired-screening baseline vs residual stiffness and contact-force "
            "time series for any number of episodes."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="screening_index.csv or the directory containing it.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=None,
        help="Output stem without extension. Defaults to output/figures/paired_screening_stiffness_contact_timeseries/<run_name>_stiffness_contact_timeseries.",
    )
    parser.add_argument(
        "--episode-ids",
        type=int,
        nargs="*",
        default=None,
        help="Optional explicit episode ids to plot, in the order given.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on the number of episodes to plot after filtering.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional figure title override.",
    )
    parser.add_argument(
        "--save-tiff",
        action="store_true",
        help="Also export a TIFF image.",
    )
    return parser.parse_args(argv)


def resolve_screening_index(input_path: Path) -> Path:
    if input_path.is_file():
        return input_path
    candidate = input_path / "screening_index.csv"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find screening_index.csv under {input_path}")


def load_rows(screening_index: Path) -> list[dict[str, str]]:
    with screening_index.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_rows(
    rows: list[dict[str, str]],
    episode_ids: list[int] | None,
    max_episodes: int | None,
) -> list[dict[str, str]]:
    if episode_ids:
        lookup = {int(row["episode_id"]): row for row in rows}
        selected = [lookup[eid] for eid in episode_ids if eid in lookup]
    else:
        selected = rows
    if max_episodes is not None:
        selected = selected[: max(0, int(max_episodes))]
    if not selected:
        raise ValueError("No episodes selected for plotting.")
    return selected


def load_trace(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def force_norm(row: dict[str, object]) -> float:
    vec = np.asarray(row["contact_force_world"], dtype=float)
    return float(np.linalg.norm(vec))


def select_stiffness_matrix(trace_row: dict[str, object]) -> np.ndarray:
    for key in (
        "stiffness_matrix_command",
        "stiffness_matrix_after_smoothing",
        "stiffness_matrix_target",
        "stiffness_matrix_after_residual",
        "stiffness_matrix_raw_before_smoothing",
    ):
        if key in trace_row:
            return np.asarray(trace_row[key], dtype=float)
    if "stiffness_x" in trace_row and "stiffness_y" in trace_row:
        x = float(trace_row["stiffness_x"])
        y = float(trace_row["stiffness_y"])
        z = float(trace_row.get("stiffness_z", 0.0))
        return np.array([[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]], dtype=float)
    raise KeyError("No stiffness matrix field found in trace row.")


def diagonal_xy(trace: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    matrices = np.asarray([select_stiffness_matrix(row) for row in trace], dtype=float)
    return t, matrices[:, 0, 0], matrices[:, 1, 1]


def force_series(trace: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    force = np.asarray([force_norm(row) for row in trace], dtype=float)
    return t, force


def rolling_mean(values: np.ndarray, window: int = 21) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    window = max(1, int(window))
    if window == 1:
        return values.copy()
    kernel = np.ones(window, dtype=float) / float(window)
    pad_left = window // 2
    pad_right = window - pad_left - 1
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_traces_for_row(row: dict[str, str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    baseline_path = WORKSPACE / row["baseline_trace_path"]
    residual_path = WORKSPACE / row["residual_trace_path"]
    return load_trace(baseline_path), load_trace(residual_path)


def choose_output_stem(screening_index: Path, output_stem: Path | None) -> Path:
    if output_stem is not None:
        return output_stem.expanduser().resolve()
    run_name = screening_index.parent.name
    out_dir = ROOT / "output" / "figures" / "paired_screening_stiffness_contact_timeseries"
    return out_dir / f"{run_name}_stiffness_contact_timeseries"


def export_figure(fig: plt.Figure, output_stem: Path, save_tiff: bool) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    if save_tiff:
        fig.savefig(output_stem.with_suffix(".tiff"), dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_publication_style()

    screening_index = resolve_screening_index(args.input_path.expanduser().resolve())
    rows = load_rows(screening_index)
    selected_rows = select_rows(rows, args.episode_ids, args.max_episodes)
    output_stem = choose_output_stem(screening_index, args.output_stem)

    episode_choices = [EpisodeChoice(row=row) for row in selected_rows]
    nrows = len(episode_choices)

    # Load all traces first to set common axes.
    traces = []
    x_max = 0.0
    k_min = float("inf")
    k_max = float("-inf")
    f_max = float("-inf")

    for choice in episode_choices:
        baseline_trace, residual_trace = load_traces_for_row(choice.row)
        traces.append((baseline_trace, residual_trace))

        baseline_t_k, baseline_kx, _ = diagonal_xy(baseline_trace)
        residual_t_k, residual_kx, residual_ky = diagonal_xy(residual_trace)
        baseline_t_f, baseline_force = force_series(baseline_trace)
        residual_t_f, residual_force = force_series(residual_trace)

        x_max = max(
            x_max,
            float(baseline_t_k[-1]),
            float(residual_t_k[-1]),
            float(baseline_t_f[-1]),
            float(residual_t_f[-1]),
        )
        k_min = min(k_min, float(np.min(baseline_kx)), float(np.min(residual_kx)), float(np.min(residual_ky)))
        k_max = max(k_max, float(np.max(baseline_kx)), float(np.max(residual_kx)), float(np.max(residual_ky)))
        f_max = max(f_max, float(np.max(baseline_force)), float(np.max(residual_force)))

    fig_h = max(4.6, 2.05 * nrows + 1.55)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(10.4, fig_h),
        sharex=True,
        sharey="col",
        constrained_layout=False,
    )
    if nrows == 1:
        axes = np.array([axes])

    for row_idx, (choice, (baseline_trace, residual_trace)) in enumerate(zip(episode_choices, traces)):
        ax_k = axes[row_idx, 0]
        ax_f = axes[row_idx, 1]

        baseline_t_k, baseline_kx, _ = diagonal_xy(baseline_trace)
        residual_t_k, residual_kx, residual_ky = diagonal_xy(residual_trace)
        baseline_t_f, baseline_force = force_series(baseline_trace)
        residual_t_f, residual_force = force_series(residual_trace)

        residual_force_s = rolling_mean(residual_force, window=21)

        baseline_contact = np.asarray([bool(row.get("contact_state", False)) for row in baseline_trace], dtype=bool)
        residual_contact = np.asarray([bool(row.get("contact_state", False)) for row in residual_trace], dtype=bool)
        contact_mask = baseline_contact | residual_contact
        if np.any(contact_mask):
            first_idx = np.flatnonzero(contact_mask)[0]
            last_idx = np.flatnonzero(contact_mask)[-1]
            contact_start = min(
                float(baseline_t_f[np.flatnonzero(baseline_contact)[0]]) if np.any(baseline_contact) else float(residual_t_f[np.flatnonzero(residual_contact)[0]]),
                float(residual_t_f[np.flatnonzero(residual_contact)[0]]) if np.any(residual_contact) else float(baseline_t_f[np.flatnonzero(baseline_contact)[0]]),
            )
            contact_end = max(
                float(baseline_t_f[np.flatnonzero(baseline_contact)[-1]]) if np.any(baseline_contact) else float(residual_t_f[np.flatnonzero(residual_contact)[-1]]),
                float(residual_t_f[np.flatnonzero(residual_contact)[-1]]) if np.any(residual_contact) else float(baseline_t_f[np.flatnonzero(baseline_contact)[-1]]),
            )
        else:
            contact_start = 0.0
            contact_end = x_max

        x_start = 0.0
        x_end = x_max
        y_force = max(10.0, f_max * 1.18)
        k_pad = max(15.0, 0.12 * max(1.0, k_max - k_min))

        for ax in (ax_k, ax_f):
            ax.axvspan(contact_start, contact_end, color=PALETTE["contact"], alpha=0.25, lw=0)
            ax.grid(True, alpha=0.18, color=PALETTE["grid"], linewidth=0.6)
            ax.tick_params(axis="both", labelsize=7.2)
            ax.set_xlim(x_start, x_end)

        ax_k.plot(baseline_t_k, baseline_kx, color=PALETTE["baseline"], lw=1.3, alpha=0.98, label="Baseline")
        ax_k.plot(residual_t_k, residual_kx, color=PALETTE["residual"], lw=1.6, alpha=0.98, label="Residual x")
        ax_k.plot(residual_t_k, residual_ky, color=PALETTE["residual"], lw=1.6, ls="--", alpha=0.88, label="Residual y")
        ax_k.set_ylim(k_min - k_pad, k_max + k_pad)
        ax_k.set_ylabel("Stiffness (N/m)", fontsize=8.2)

        ax_f.plot(residual_t_f, residual_force_s, color="#D95F02", lw=1.6, alpha=0.98, label="Residual")
        ax_f.set_ylim(0.0, y_force)
        ax_f.set_ylabel("Contact force |F| (N)", fontsize=8.2)

        baseline_max = float(choice.row.get("baseline_raw_max_force", "nan"))
        residual_max = float(choice.row.get("residual_raw_max_force", "nan"))
        row_title = (
            f"Episode {choice.row['episode_order']} · {choice.row['trajectory_family']} · "
            f"success={choice.row['baseline_success']} · peak {baseline_max:.1f} -> {residual_max:.1f} N"
        )
        label_box = dict(
            boxstyle="round,pad=0.2",
            facecolor=PALETTE["success_fill"] if choice.row.get("residual_success", "True").lower() == "true" else PALETTE["fail_fill"],
            edgecolor=PALETTE["success_box"] if choice.row.get("residual_success", "True").lower() == "true" else PALETTE["fail_box"],
            linewidth=0.7,
        )
        ax_k.text(
            0.02,
            0.08,
            row_title,
            transform=ax_k.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            bbox=label_box,
        )
        if choice.row.get("residual_success", "True").lower() != "true":
            ax_f.text(
                0.98,
                0.92,
                "failure",
                transform=ax_f.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="#b91c1c",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor=PALETTE["fail_fill"],
                    edgecolor=PALETTE["fail_box"],
                    linewidth=0.7,
                ),
            )

    axes[0, 0].set_title("Stiffness time series")
    axes[0, 1].set_title("Contact force time series")
    for col in range(2):
        axes[-1, col].set_xlabel("Time (s)")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.4, label="Baseline"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.4, label="Residual stiffness x"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.4, ls="--", label="Residual stiffness y"),
        Line2D([0], [0], color="#D95F02", lw=1.4, label="Contact force |F|"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
        columnspacing=1.5,
        handlelength=2.5,
    )

    scene = selected_rows[0].get("scenario_id", "circle")
    title = args.title or f"Latest {scene} paired screening: baseline reference, residual stiffness, and contact force"
    fig.suptitle(title, y=0.99, fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.89,
        bottom=0.14,
        hspace=0.48,
        wspace=0.2,
    )

    export_figure(fig, output_stem, args.save_tiff)
    plt.close(fig)
    print(str(output_stem))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
