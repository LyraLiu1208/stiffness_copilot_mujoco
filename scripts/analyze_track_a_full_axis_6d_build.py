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


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_TITLES = {
    "circle": "a  Circle",
    "polygon_circle_logic_v1": "b  Polygon",
    "star_circle_logic_v1": "c  Star",
}

DIM_COLORS = {
    "alpha1": "#0F4D92",
    "alpha2": "#42949E",
    "alpha3": "#B64342",
    "l21": "#D49A00",
    "l31": "#6C5B7B",
    "l32": "#5B8E7D",
}

FALLBACK_DIM_COLORS = ["#0F4D92", "#42949E", "#B64342", "#D49A00", "#6C5B7B", "#5B8E7D"]

PALETTE = {
    "baseline": "#767676",
    "contact": "#CFCECE",
    "title": "#111827",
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
    dim_names: list[str]
    series_values: dict[str, np.ndarray]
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


def _band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    q25 = np.percentile(values, 25.0, axis=0)
    q75 = np.percentile(values, 75.0, axis=0)
    return median, q25, q75


def _load_scene(scene: str, path: Path, *, plot_space: str) -> SceneData:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))

    episode_ids = np.asarray(arrays["episode_id"], dtype=int)
    episode_indices = _episode_groups(episode_ids)
    timestamps = np.asarray(arrays["timestamp"], dtype=float)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5

    base_spec = metadata.get("base_stiffness_spec", {})
    dim_names = list(base_spec.get("param_names") or base_spec.get("active_group_names") or [])
    if len(dim_names) != 6:
        dim_names = [f"dim_{idx + 1}" for idx in range(6)]

    if plot_space == "physical":
        target_key = "physical_stiffness_matrix_target"
        target_matrix = np.asarray(arrays[target_key], dtype=float)
        if target_matrix.ndim != 3 or target_matrix.shape[1:] != (3, 3):
            raise ValueError(f"{path} physical_stiffness_matrix_target must have shape [N, 3, 3], observed {target_matrix.shape}.")
        target = np.diagonal(target_matrix, axis1=1, axis2=2)
        dim_names = ["Kx", "Ky", "Kz"]
    elif plot_space == "residual":
        target_key = "residual_group_target"
        target = np.asarray(arrays[target_key], dtype=float)
        if target.ndim != 2 or target.shape[1] != 6:
            raise ValueError(f"{path} residual_group_target must have shape [N, 6], observed {target.shape}.")
    else:
        raise ValueError(f"Unsupported plot_space: {plot_space}")

    normalized_progress = np.zeros_like(timestamps, dtype=float)
    for idx in episode_indices.values():
        t = timestamps[idx]
        denom = max(float(t[-1] - t[0]), 1e-9)
        normalized_progress[idx] = (t - t[0]) / denom

    grid = np.linspace(0.0, 1.0, 120)
    series: dict[str, list[np.ndarray]] = {name: [] for name in dim_names}
    contact_rows: list[np.ndarray] = []
    for idx in episode_indices.values():
        prog = normalized_progress[idx]
        order = np.argsort(prog)
        prog = prog[order]
        target_ep = target[idx][order]
        for dim_idx, name in enumerate(dim_names):
            if plot_space == "physical":
                series[name].append(np.interp(grid, prog, target_ep[:, dim_idx]))
            else:
                series[name].append(np.interp(grid, prog, target_ep[:, dim_idx]))
        contact_rows.append(np.interp(grid, prog, contact_mask[idx][order].astype(float)))

    series_values = {key: np.vstack(value) for key, value in series.items()}
    contact_grid = np.vstack(contact_rows)
    if plot_space == "physical":
        base_diag = np.diag(np.asarray(base_spec.get("base_matrix"), dtype=float))
        bound = float(np.max(np.abs(series_values[dim_names[0]] - base_diag[0])))
        free_mask = ~contact_mask
        contact_mean_abs = np.mean(np.abs(target[contact_mask] - base_diag[None, :]), axis=0) if np.any(contact_mask) else np.zeros(3)
        free_mean_abs = np.mean(np.abs(target[free_mask] - base_diag[None, :]), axis=0) if np.any(free_mask) else np.zeros(3)
    else:
        residual_bounds = np.asarray(base_spec.get("residual_bounds", [0.35] * 6), dtype=float).reshape(-1)
        bound = float(np.max(residual_bounds)) if residual_bounds.size else 0.35
        free_mask = ~contact_mask
        contact_mean_abs = np.mean(np.abs(target[contact_mask]), axis=0) if np.any(contact_mask) else np.zeros(6)
        free_mean_abs = np.mean(np.abs(target[free_mask]), axis=0) if np.any(free_mask) else np.zeros(6)

    summary = {
        "episode_count": int(len(episode_indices)),
        "sample_count": int(len(episode_ids)),
        "contact_fraction": float(np.mean(contact_mask)),
        "residual_bound": float(bound),
        "contact_grid_mean": float(np.mean(contact_grid)),
        "contact_mean_abs_l1": float(np.mean(contact_mean_abs)),
        "free_mean_abs_l1": float(np.mean(free_mean_abs)),
    }

    for dim_idx, name in enumerate(dim_names):
        summary[f"{name}_contact_mean_abs"] = float(contact_mean_abs[dim_idx])
        summary[f"{name}_free_mean_abs"] = float(free_mean_abs[dim_idx])
        summary[f"{name}_median_contact"] = float(np.median(target[contact_mask, dim_idx])) if np.any(contact_mask) else 0.0
        summary[f"{name}_median_free"] = float(np.median(target[free_mask, dim_idx])) if np.any(free_mask) else 0.0

    return SceneData(
        scene=scene,
        path=path,
        metadata=metadata,
        arrays=arrays,
        episode_indices=episode_indices,
        episode_ids=episode_ids,
        normalized_progress=normalized_progress,
        contact_mask=contact_mask,
        dim_names=dim_names,
        series_values=series_values,
        summary=summary,
    )


def _plot_scene(ax: plt.Axes, data: SceneData, *, title: str, plot_space: str) -> None:
    grid = np.linspace(0.0, 1.0, next(iter(data.series_values.values())).shape[1])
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
        ax.fill_between(
            grid,
            0,
            1,
            where=contact > 0.5,
            color=PALETTE["contact"],
            alpha=0.22,
            transform=ax.get_xaxis_transform(),
        )

    for dim_name in data.dim_names:
        median, q25, q75 = _band_stats(data.series_values[dim_name])
        dim_idx = data.dim_names.index(dim_name)
        color = DIM_COLORS.get(dim_name, FALLBACK_DIM_COLORS[dim_idx % len(FALLBACK_DIM_COLORS)])
        ax.fill_between(grid, q25, q75, color=color, alpha=0.15, linewidth=0)
        ax.plot(grid, median, color=color, lw=1.8, label=dim_name)

    if plot_space == "physical":
        base_diag = np.diag(np.asarray(data.metadata["base_stiffness_spec"]["base_matrix"], dtype=float))
        ax.axhline(base_diag[0], color=PALETTE["baseline"], ls="--", lw=1.3, label="Baseline x")
        ax.axhline(base_diag[1], color=PALETTE["baseline"], ls=":", lw=1.3, label="Baseline y")
        ax.axhline(base_diag[2], color=PALETTE["baseline"], ls="-.", lw=1.3, label="Baseline z")
        y_min = min(np.min(data.series_values["Kx"]), np.min(data.series_values["Ky"]), np.min(data.series_values["Kz"]), base_diag.min())
        y_max = max(np.max(data.series_values["Kx"]), np.max(data.series_values["Ky"]), np.max(data.series_values["Kz"]), base_diag.max())
        pad = 0.06 * max(y_max - y_min, 1.0)
        ax.set_ylim(y_min - pad, y_max + pad)
    else:
        ax.axhline(0.0, color=PALETTE["baseline"], ls="--", lw=1.3, label="baseline / zero")
        bound = float(data.summary["residual_bound"])
        ax.set_ylim(-1.08 * bound, 1.08 * bound)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylabel("Stiffness (N/m)" if plot_space == "physical" else "Residual target value")
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
    ax.grid(True, alpha=0.18)
    ax.tick_params(axis="both", labelsize=7.8)


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot 6D residual build results for the balanced collection.")
    parser.add_argument(
        "--collection-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete_v6_6d_full_axis_v1",
        help="Root directory containing the eligible_residual_bc.npz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "track_a_full_axis_6d_build_v1",
        help="Directory for exported figures and summary JSON.",
    )
    parser.add_argument(
        "--figure-title",
        type=str,
        default="Full-axis 6D residual build on baseline-centered target space",
        help="Overall title printed above the three panels.",
    )
    parser.add_argument(
        "--plot-space",
        type=str,
        default="residual",
        choices=("residual", "physical"),
        help="Plot the 6D residual target or the reconstructed physical XYZ stiffness.",
    )
    args = parser.parse_args(argv)

    _apply_publication_style()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    collection_root = args.collection_root.expanduser().resolve()
    scene_paths = {scene: _discover_path(collection_root, scene, "eligible_residual_bc.npz") for scene in SCENE_ORDER}
    scenes = {scene: _load_scene(scene, path, plot_space=args.plot_space) for scene, path in scene_paths.items()}

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.2), sharex=True, sharey=True)
    for ax, scene in zip(axes, SCENE_ORDER, strict=True):
        _plot_scene(ax, scenes[scene], title=SCENE_TITLES[scene], plot_space=args.plot_space)

    axes[2].set_xlabel("Normalized episode progress")

    legend_handles = [
        Line2D([0], [0], color=DIM_COLORS.get(name, FALLBACK_DIM_COLORS[idx % len(FALLBACK_DIM_COLORS)]), lw=2.0, label=name)
        for idx, name in enumerate(next(iter(scenes.values())).dim_names)
    ]
    legend_handles.extend(
        [
            Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls="--", label="Baseline x" if args.plot_space == "physical" else "Baseline / zero"),
            Line2D([0], [0], color=PALETTE["contact"], lw=6, alpha=0.35, label="Contact window"),
        ]
    )
    axes[0].legend(handles=legend_handles, loc="upper right", fontsize=7.0, ncol=2)

    fig.suptitle(args.figure_title, fontsize=11.0, fontweight="bold", y=0.985)
    fig.text(0.09, 0.938, "Balanced 120_40 build", fontsize=8.4, fontweight="bold", color=PALETTE["title"])
    fig.text(
        0.08,
        0.015,
        "Each panel shows the median and interquartile band of the 6D target across normalized episode progress."
        if args.plot_space == "residual"
        else "Each panel shows the reconstructed physical stiffness along x/y/z across normalized episode progress.",
        fontsize=7.0,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.07, hspace=0.30)

    summary = {scene: data.summary | {"path": str(data.path)} for scene, data in scenes.items()}
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _save_figure(fig, output_dir / "track_a_full_axis_6d_build")
    plt.close(fig)

    print(f"wrote_figure={output_dir / 'track_a_full_axis_6d_build.svg'}")
    print(f"wrote_summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
