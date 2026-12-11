from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from math import sqrt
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

PALETTE = {
    "baseline": "#4b5563",
    "residual": "#1f77b4",
    "force": "#d95f02",
    "success_box": "#cbd5e1",
    "success_fill": "#f8fafc",
    "fail_box": "#fca5a5",
    "fail_fill": "#fef2f2",
}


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
            "Plot residual-BC stiffness and contact-force time series for any number "
            "of episodes in a dataset directory."
        )
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Directory containing eligible_residual_bc.npz and episodes.csv.",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=None,
        help="Output path stem without extension. Defaults to output/figures/<dataset_name>_stiffness_contact_timeseries.",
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
        help="Also save a TIFF export. Disabled by default for speed.",
    )
    return parser.parse_args(argv)


def load_episodes_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def force_magnitude(force_xyz: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(force_xyz.astype(float) ** 2, axis=1))


def diag_xy(matrix_series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return matrix_series[:, 0, 0], matrix_series[:, 1, 1]


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", length=3, width=0.8, pad=2)
    ax.set_axisbelow(True)


def pick_array_key(arrays: dict[str, np.ndarray], keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in arrays:
            return key
    raise KeyError(f"Missing all candidate keys: {keys}")


def load_dataset(dataset_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, object], list[dict[str, str]]]:
    npz_path = dataset_dir / "eligible_residual_bc.npz"
    episodes_csv = dataset_dir / "episodes.csv"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {npz_path}")
    if not episodes_csv.exists():
        raise FileNotFoundError(f"Missing episodes CSV: {episodes_csv}")

    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}

    episodes = load_episodes_csv(episodes_csv)
    return arrays, metadata, episodes


def select_episode_ids(
    arrays: dict[str, np.ndarray],
    episode_ids_arg: list[int] | None,
    max_episodes: int | None,
) -> list[int]:
    available = [int(eid) for eid in np.unique(arrays["episode_id"])]
    if episode_ids_arg:
        selected = [eid for eid in episode_ids_arg if eid in available]
    else:
        selected = available
    if max_episodes is not None:
        selected = selected[: max(0, int(max_episodes))]
    if not selected:
        raise ValueError("No episodes selected for plotting.")
    return selected


def build_episode_lookup(episodes: list[dict[str, str]]) -> dict[int, dict[str, str]]:
    lookup: dict[int, dict[str, str]] = {}
    for row in episodes:
        lookup[int(row["episode_id"])] = row
    return lookup


def export_figure(fig: plt.Figure, output_stem: Path, save_tiff: bool) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    if save_tiff:
        fig.savefig(output_stem.with_suffix(".tiff"), dpi=300, bbox_inches="tight")


def plot_timeseries(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, object],
    episodes: list[dict[str, str]],
    selected_episode_ids: list[int],
    output_stem: Path,
    title: str | None,
    save_tiff: bool,
) -> Path:
    stiffness_key = pick_array_key(
        arrays,
        ("physical_stiffness_matrix_target", "stiffness_matrix_target"),
    )
    base_key = pick_array_key(arrays, ("base_stiffness_matrix",))

    episode_lookup = build_episode_lookup(episodes)

    episode_index_map: dict[int, np.ndarray] = {}
    for eid in selected_episode_ids:
        episode_index_map[eid] = np.flatnonzero(np.asarray(arrays["episode_id"], dtype=int) == eid)
        if episode_index_map[eid].size == 0:
            raise ValueError(f"Episode id {eid} was requested but is absent from the dataset.")

    all_k = []
    all_force = []
    for eid in selected_episode_ids:
        idx = episode_index_map[eid]
        stiffness = np.asarray(arrays[stiffness_key], dtype=float)[idx]
        force = force_magnitude(np.asarray(arrays["contact_force_world"], dtype=float)[idx])
        kx, ky = diag_xy(stiffness)
        all_k.extend([kx, ky])
        all_force.append(force)

    base_ref = float(np.asarray(arrays[base_key], dtype=float)[0, 0])
    k_min = min(float(np.min(x)) for x in all_k + [np.asarray([base_ref], dtype=float)])
    k_max = max(float(np.max(x)) for x in all_k + [np.asarray([base_ref], dtype=float)])
    f_max = max(float(np.max(x)) for x in all_force)

    nrows = len(selected_episode_ids)
    fig_h = max(4.6, 2.05 * nrows + 1.55)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(10.4, fig_h),
        sharex="col",
        sharey="col",
        constrained_layout=False,
    )
    if nrows == 1:
        axes = np.array([axes])

    for row, eid in enumerate(selected_episode_ids):
        idx = episode_index_map[eid]
        idx = idx[np.argsort(np.asarray(arrays["sample_step"], dtype=int)[idx])]

        t = np.asarray(arrays["timestamp"], dtype=float)[idx]
        t = t - t[0]
        stiffness = np.asarray(arrays[stiffness_key], dtype=float)[idx]
        kx, ky = diag_xy(stiffness)
        force = force_magnitude(np.asarray(arrays["contact_force_world"], dtype=float)[idx])

        ep = episode_lookup.get(eid, {})
        traj = ep.get("trajectory_family", f"episode_{eid}")
        success_str = ep.get("success", str(bool(np.asarray(arrays.get("episode_success", []))[eid]) if "episode_success" in arrays and eid < len(arrays["episode_success"]) else True))
        success = str(success_str).strip().lower() == "true"
        sampled_max_force = ep.get("sampled_max_force")
        if sampled_max_force is None and "episode_sampled_max_normal_force" in arrays:
            sampled_max_force = float(np.asarray(arrays["episode_sampled_max_normal_force"], dtype=float)[eid])
        sampled_max_force_text = f"{float(sampled_max_force):.2f}" if sampled_max_force is not None and str(sampled_max_force) != "nan" else "n/a"

        row_title = f"Episode {eid} · {traj} · success={success_str} · sampled max {sampled_max_force_text} N"

        ax_k = axes[row, 0]
        ax_f = axes[row, 1]

        ax_k.plot(t, np.full_like(t, base_ref), color=PALETTE["baseline"], lw=1.2, label="Baseline reference")
        ax_k.plot(t, kx, color=PALETTE["residual"], lw=1.35, label="Residual stiffness x")
        ax_k.plot(t, ky, color=PALETTE["residual"], lw=1.35, ls="--", alpha=0.85, label="Residual stiffness y")
        ax_f.plot(t, force, color=PALETTE["force"], lw=1.35, label="Contact force |F|")

        label_box = dict(
            boxstyle="round,pad=0.2",
            facecolor=PALETTE["success_fill"] if success else PALETTE["fail_fill"],
            edgecolor=PALETTE["success_box"] if success else PALETTE["fail_box"],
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

        if not success:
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

        style_axes(ax_k)
        style_axes(ax_f)
        ax_k.set_ylim(max(0.0, k_min * 0.92), k_max * 1.04)
        ax_f.set_ylim(0.0, max(1.0, f_max * 1.18))

    axes[0, 0].set_title("Stiffness time series")
    axes[0, 1].set_title("Contact force time series")

    for row in range(nrows):
        axes[row, 0].set_ylabel("Stiffness (N/m)")
        axes[row, 1].set_ylabel("Contact force |F| (N)")

    for col in range(2):
        axes[-1, col].set_xlabel("Time (s)")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.4, label="Baseline reference"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.4, label="Residual stiffness x"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.4, ls="--", label="Residual stiffness y"),
        Line2D([0], [0], color=PALETTE["force"], lw=1.4, label="Contact force |F|"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.015),
        columnspacing=1.5,
        handlelength=2.5,
    )

    scene_name = str(metadata.get("scene", "dataset"))
    fig_title = title or f"{scene_name}: baseline reference, residual stiffness, and contact force"
    fig.suptitle(fig_title, y=0.99, fontsize=10.5, fontweight="bold")

    fig.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.89,
        bottom=0.14,
        hspace=0.48,
        wspace=0.2,
    )

    export_figure(fig, output_stem, save_tiff)
    plt.close(fig)
    return output_stem


def default_output_stem(dataset_dir: Path) -> Path:
    out_dir = ROOT / "output" / "figures" / "residual_bc_stiffness_contact_timeseries"
    return out_dir / f"{dataset_dir.name}_stiffness_contact_timeseries"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_publication_style()

    dataset_dir = args.dataset_dir.expanduser().resolve()
    arrays, metadata, episodes = load_dataset(dataset_dir)
    selected_episode_ids = select_episode_ids(arrays, args.episode_ids, args.max_episodes)
    output_stem = args.output_stem.expanduser().resolve() if args.output_stem else default_output_stem(dataset_dir)

    title = args.title
    if title is None:
        scene_name = str(metadata.get("scene", dataset_dir.name))
        title = f"Latest {scene_name} run: baseline reference, residual stiffness, and contact force"

    export_stem = plot_timeseries(
        arrays=arrays,
        metadata=metadata,
        episodes=episodes,
        selected_episode_ids=selected_episode_ids,
        output_stem=output_stem,
        title=title,
        save_tiff=args.save_tiff,
    )
    print(str(export_stem))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
