from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/matplotlib-cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


PALETTE = {
    "x": "#0F4D92",
    "x_fill": "#AFC6E8",
    "y": "#42949E",
    "y_fill": "#BFE2E4",
    "z": "#B64342",
    "z_fill": "#E7B7B4",
    "baseline": "#767676",
    "contact": "#CFCECE",
    "title": "#111827",
}

SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
SCENE_TITLES = {
    "circle": "a  Circle",
    "polygon_circle_logic_v1": "b  Polygon",
    "star_circle_logic_v1": "c  Star",
}


@dataclass(frozen=True)
class SceneData:
    scene: str
    path: Path
    metadata: dict[str, object]
    arrays: dict[str, np.ndarray]
    episode_indices: dict[int, np.ndarray]
    episode_ids: np.ndarray
    normalized_progress: np.ndarray
    contact_mask: np.ndarray
    baseline_values: dict[str, float]
    series_values: dict[str, np.ndarray]
    delta_values: dict[str, np.ndarray]
    summary: dict[str, float]


def _apply_publication_style() -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["font.size"] = 8
    mpl.rcParams["axes.spines.right"] = False
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.linewidth"] = 0.9
    mpl.rcParams["legend.frameon"] = False


def _choose_best_candidate(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No matching eligible_residual_bc.npz files were found.")

    def score(path: Path) -> tuple[int, int, float, str]:
        rel = path.as_posix()
        contains_runs = 1 if "/_runs/" in rel else 0
        depth = len(path.parts)
        mtime = path.stat().st_mtime
        return (contains_runs, depth, -mtime, rel)

    return min(candidates, key=score)


def _discover_path(root: Path, scene_key: str, filename: str) -> Path:
    if root.is_file():
        if root.name == filename and scene_key in root.as_posix():
            return root
        raise FileNotFoundError(f"Explicit path does not match {scene_key!r} / {filename!r}: {root}")

    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    candidates = []
    for path in root.rglob(filename):
        try:
            rel = path.relative_to(root)
        except Exception:
            continue
        if len(rel.parts) >= 2 and rel.parts[0] == scene_key:
            candidates.append(path)
    return _choose_best_candidate(candidates)


def _episode_groups(episode_ids: np.ndarray) -> dict[int, np.ndarray]:
    groups: dict[int, np.ndarray] = {}
    for episode_id in np.unique(episode_ids):
        groups[int(episode_id)] = np.flatnonzero(episode_ids == episode_id)
    return groups


def _load_scene(scene: str, path: Path) -> SceneData:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))

    episode_ids = np.asarray(arrays["episode_id"], dtype=int)
    episode_indices = _episode_groups(episode_ids)
    timestamps = np.asarray(arrays["timestamp"], dtype=float)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5

    base_matrix = np.asarray(metadata["base_stiffness_spec"]["base_matrix"], dtype=float)
    base_diag = np.diag(base_matrix)

    target = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    diag = np.diagonal(target, axis1=1, axis2=2)

    normalized_progress = np.zeros_like(timestamps, dtype=float)
    for idx in episode_indices.values():
        t = timestamps[idx]
        denom = max(float(t[-1] - t[0]), 1e-9)
        normalized_progress[idx] = (t - t[0]) / denom

    grid = np.linspace(0.0, 1.0, 120)
    values: dict[str, list[np.ndarray]] = {"Kx": [], "Ky": [], "Kz": []}
    contact_rows: list[np.ndarray] = []
    for idx in episode_indices.values():
        prog = normalized_progress[idx]
        order = np.argsort(prog)
        prog = prog[order]
        diag_ep = diag[idx][order]
        values["Kx"].append(np.interp(grid, prog, diag_ep[:, 0]))
        values["Ky"].append(np.interp(grid, prog, diag_ep[:, 1]))
        values["Kz"].append(np.interp(grid, prog, diag_ep[:, 2]))
        contact_rows.append(np.interp(grid, prog, contact_mask[idx][order].astype(float)))

    series_values = {key: np.vstack(series) for key, series in values.items()}
    delta_values = {
        "Kx": series_values["Kx"] - base_diag[0],
        "Ky": series_values["Ky"] - base_diag[1],
        "Kz": series_values["Kz"] - base_diag[2],
    }
    contact_grid = np.vstack(contact_rows)

    baseline_values = {
        "baseline_x": float(base_diag[0]),
        "baseline_y": float(base_diag[1]),
        "baseline_z": float(base_diag[2]),
    }

    summary = {
        "episode_count": int(len(episode_indices)),
        "sample_count": int(len(episode_ids)),
        "contact_fraction": float(np.mean(contact_mask)),
        "Kx_median_start": float(np.median(series_values["Kx"][:, 0])),
        "Kx_median_end": float(np.median(series_values["Kx"][:, -1])),
        "Ky_median_start": float(np.median(series_values["Ky"][:, 0])),
        "Ky_median_end": float(np.median(series_values["Ky"][:, -1])),
        "Kz_median_start": float(np.median(series_values["Kz"][:, 0])),
        "Kz_median_end": float(np.median(series_values["Kz"][:, -1])),
        "contact_grid_mean": float(np.mean(contact_grid)),
    }

    return SceneData(
        scene=scene,
        path=path,
        metadata=metadata,
        arrays=arrays,
        episode_indices=episode_indices,
        episode_ids=episode_ids,
        normalized_progress=normalized_progress,
        contact_mask=contact_mask,
        baseline_values=baseline_values,
        series_values=series_values,
        delta_values=delta_values,
        summary=summary,
    )


def _band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    q25 = np.percentile(values, 25.0, axis=0)
    q75 = np.percentile(values, 75.0, axis=0)
    return median, q25, q75


def _plot_scene(ax: plt.Axes, data: SceneData, *, scene: str, title: str, plot_delta: bool) -> None:
    grid = np.linspace(0.0, 1.0, data.series_values["Kx"].shape[1])
    contact = np.median(
        np.vstack(
            [
                np.interp(grid, data.normalized_progress[idx], data.contact_mask[idx].astype(float))
                for idx in data.episode_indices.values()
            ]
        ),
        axis=0,
    )
    if np.any(contact > 0.5):
        ax.fill_between(grid, 0, 1, where=contact > 0.5, color=PALETTE["contact"], alpha=0.20, transform=ax.get_xaxis_transform())

    line_specs = [
        ("Kx", "x", "x_fill"),
        ("Ky", "y", "y_fill"),
        ("Kz", "z", "z_fill"),
    ]
    for key, line_key, fill_key in line_specs:
        values = data.delta_values[key] if plot_delta else data.series_values[key]
        median, q25, q75 = _band_stats(values)
        ax.fill_between(grid, q25, q75, color=PALETTE[fill_key], alpha=0.38, linewidth=0)
        ax.plot(grid, median, color=PALETTE[line_key], lw=2.0, label=f"{key[-1]} axis")

    if plot_delta:
        ax.axhline(0.0, color=PALETTE["baseline"], ls="--", lw=1.3, label="Baseline")
        all_delta = np.concatenate([
            data.delta_values["Kx"].ravel(),
            data.delta_values["Ky"].ravel(),
            data.delta_values["Kz"].ravel(),
        ])
        limit = float(np.percentile(np.abs(all_delta), 97.5))
        limit = max(limit, 5.0)
        ax.set_ylim(-1.08 * limit, 1.08 * limit)
        y_label = "Δ Stiffness relative to baseline (N/m)"
    else:
        ax.axhline(data.baseline_values["baseline_x"], color=PALETTE["baseline"], ls="--", lw=1.3, label="Baseline (x)")
        ax.axhline(data.baseline_values["baseline_y"], color=PALETTE["baseline"], ls=":", lw=1.3, label="Baseline (y)")
        ax.axhline(data.baseline_values["baseline_z"], color=PALETTE["baseline"], ls="-.", lw=1.3, label="Baseline (z)")
        y_label = "Stiffness (N/m)"

    ax.set_xlim(0.0, 1.0)
    ax.set_ylabel(y_label)
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
    ax.grid(True, alpha=0.18)
    ax.tick_params(axis="both", labelsize=7.8)


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot baseline vs residual stiffness on x/y/z axes for the balanced collection.")
    parser.add_argument(
        "--collection-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete_v6_6d_balanced_120_40",
        help="Root directory containing the eligible_residual_bc.npz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "track_a_k_curve_figure_v6_6d_balanced_120_40_xyz",
        help="Directory for exported figures and summary JSON.",
    )
    parser.add_argument(
        "--figure-title",
        type=str,
        default="Stiffness of Baseline vs Residual Label on XYZ Axes",
        help="Overall title printed above the three panels.",
    )
    parser.add_argument(
        "--plot-delta",
        action="store_true",
        help="Plot per-axis deviation from the baseline instead of absolute stiffness.",
    )
    args = parser.parse_args(argv)

    _apply_publication_style()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    collection_root = args.collection_root.expanduser().resolve()
    scene_paths = {scene: _discover_path(collection_root, scene, "eligible_residual_bc.npz") for scene in SCENE_ORDER}
    scenes = {scene: _load_scene(scene, path) for scene, path in scene_paths.items()}

    fig, axes = plt.subplots(3, 1, figsize=(9.6, 8.8), sharex=True)
    for ax, scene in zip(axes, SCENE_ORDER, strict=True):
        _plot_scene(ax, scenes[scene], scene=scene, title=SCENE_TITLES[scene], plot_delta=args.plot_delta)

    axes[2].set_xlabel("Normalized episode progress")

    legend_handles = [
        Line2D([0], [0], color=PALETTE["x"], lw=2.0, label="x axis"),
        Line2D([0], [0], color=PALETTE["y"], lw=2.0, label="y axis"),
        Line2D([0], [0], color=PALETTE["z"], lw=2.0, label="z axis"),
        Line2D([0], [0], color=PALETTE["contact"], lw=6, alpha=0.35, label="Contact window"),
    ]
    if args.plot_delta:
        legend_handles.insert(3, Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls="--", label="Baseline"))
    else:
        legend_handles[3:3] = [
            Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls="--", label="Baseline (x)"),
            Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls=":", label="Baseline (y)"),
            Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls="-.", label="Baseline (z)"),
        ]
    axes[0].legend(handles=legend_handles, loc="upper right", fontsize=7.0, ncol=2)

    fig.suptitle(args.figure_title, fontsize=11.0, fontweight="bold", y=0.985)
    fig.text(0.09, 0.938, "Balanced collection", fontsize=8.4, fontweight="bold", color=PALETTE["title"])
    footer_text = "Each panel shows the median and interquartile band for Kx, Ky, and Kz across normalized episode progress."
    if args.plot_delta:
        footer_text = "Each panel shows Kx, Ky, and Kz as deviations from the scene baseline across normalized episode progress."
    fig.text(0.08, 0.015, footer_text, fontsize=7.0, color="#4B5563")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.07, hspace=0.30)

    summary = {scene: data.summary | {"baseline": data.baseline_values, "path": str(data.path)} for scene, data in scenes.items()}
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _save_figure(fig, output_dir / "track_a_k_curve_figure_xyz")
    plt.close(fig)

    print(f"wrote_figure={output_dir / 'track_a_k_curve_figure_xyz.svg'}")
    print(f"wrote_summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
