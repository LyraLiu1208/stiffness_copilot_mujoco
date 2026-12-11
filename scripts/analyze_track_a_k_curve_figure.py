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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_light": "#AFC6E8",
    "teal": "#42949E",
    "teal_light": "#BFE2E4",
    "red_strong": "#B64342",
    "red_light": "#E7B7B4",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
}

SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}

AXIS_INFO = {
    "circle": {
        "title": "a  Circle",
        "series": [
            ("K_lat", "Average lateral stiffness", PALETTE["blue_main"], PALETTE["blue_light"])
        ],
        "baseline": [("baseline", "baseline", PALETTE["neutral_mid"])],
        "summary_axis": "K_lat",
    },
    "polygon_circle_logic_v1": {
        "title": "b  Polygon",
        "series": [
            ("Kx", "Stiffness along x-axis", PALETTE["blue_main"], PALETTE["blue_light"]),
            ("Ky", "Stiffness along y-axis", PALETTE["teal"], PALETTE["teal_light"]),
        ],
        "baseline": [
            ("baseline_x", "Baseline stiffness (x-axis)", PALETTE["neutral_mid"]),
            ("baseline_y", "Baseline stiffness (y-axis)", PALETTE["neutral_mid"]),
        ],
        "summary_axis": "Kx/Ky",
    },
    "star_circle_logic_v1": {
        "title": "c  Star",
        "series": [
            ("Kx", "Stiffness along x-axis", PALETTE["blue_main"], PALETTE["blue_light"]),
            ("Ky", "Stiffness along y-axis", PALETTE["red_strong"], PALETTE["red_light"]),
        ],
        "baseline": [
            ("baseline_x", "Baseline stiffness (x-axis)", PALETTE["neutral_mid"]),
            ("baseline_y", "Baseline stiffness (y-axis)", PALETTE["neutral_mid"]),
        ],
        "summary_axis": "Kx/Ky",
    },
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
    summary: dict[str, float]


def _choose_best_candidate(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No matching data files found.")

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
        if scene_key in path.parts:
            candidates.append(path)
    return _choose_best_candidate(candidates)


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


def _episode_groups(episode_ids: np.ndarray) -> dict[int, np.ndarray]:
    groups: dict[int, np.ndarray] = {}
    for episode_id in np.unique(episode_ids):
        groups[int(episode_id)] = np.flatnonzero(episode_ids == episode_id)
    return groups


def _load_scene(scene: str, path: Path) -> SceneData:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found for {scene!r}: {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))

    episode_ids = np.asarray(arrays["episode_id"], dtype=int)
    episode_indices = _episode_groups(episode_ids)
    timestamps = np.asarray(arrays["timestamp"], dtype=float)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5

    base_matrix = np.asarray(metadata["base_stiffness_spec"]["base_matrix"], dtype=float)
    base_diag = np.diag(base_matrix)

    physical = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    diag = np.diagonal(physical, axis1=1, axis2=2)

    normalized_progress = np.zeros_like(timestamps, dtype=float)
    for idx in episode_indices.values():
        t = timestamps[idx]
        denom = max(float(t[-1] - t[0]), 1e-9)
        normalized_progress[idx] = (t - t[0]) / denom

    grid = np.linspace(0.0, 1.0, 120)
    values: dict[str, list[np.ndarray]] = {"Kx": [], "Ky": [], "K_lat": []}
    contact_rows: list[np.ndarray] = []
    for idx in episode_indices.values():
        prog = normalized_progress[idx]
        order = np.argsort(prog)
        prog = prog[order]
        diag_ep = diag[idx][order]
        values["Kx"].append(np.interp(grid, prog, diag_ep[:, 0]))
        values["Ky"].append(np.interp(grid, prog, diag_ep[:, 1]))
        values["K_lat"].append(np.interp(grid, prog, 0.5 * (diag_ep[:, 0] + diag_ep[:, 1])))
        contact_rows.append(np.interp(grid, prog, contact_mask[idx][order].astype(float)))

    series_values = {key: np.vstack(series) for key, series in values.items()}
    contact_grid = np.vstack(contact_rows)

    baseline_values = {
        "baseline": float(0.5 * (base_diag[0] + base_diag[1])),
        "baseline_x": float(base_diag[0]),
        "baseline_y": float(base_diag[1]),
    }

    summary = {
        "episode_count": int(len(episode_indices)),
        "sample_count": int(len(episode_ids)),
        "contact_fraction": float(np.mean(contact_mask)),
        "K_lat_median_start": float(np.median(series_values["K_lat"][:, 0])),
        "K_lat_median_end": float(np.median(series_values["K_lat"][:, -1])),
        "Kx_median_start": float(np.median(series_values["Kx"][:, 0])),
        "Kx_median_end": float(np.median(series_values["Kx"][:, -1])),
        "Ky_median_start": float(np.median(series_values["Ky"][:, 0])),
        "Ky_median_end": float(np.median(series_values["Ky"][:, -1])),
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
        summary=summary,
    )


def _band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    q25 = np.percentile(values, 25.0, axis=0)
    q75 = np.percentile(values, 75.0, axis=0)
    return median, q25, q75


def _plot_scene(ax, data: SceneData, *, scene: str, title: str) -> None:
    spec = AXIS_INFO[scene]
    grid = np.linspace(0.0, 1.0, data.series_values["Kx"].shape[1])
    contact = np.median(np.vstack([
        np.interp(grid, data.normalized_progress[idx], data.contact_mask[idx].astype(float))
        for idx in data.episode_indices.values()
    ]), axis=0)
    if np.any(contact > 0.5):
        contact_mask = contact > 0.5
        ax.fill_between(grid, 0, 1, where=contact_mask, color=PALETTE["neutral_light"], alpha=0.20, transform=ax.get_xaxis_transform())

    for key, label, color, fill in spec["series"]:
        median, q25, q75 = _band_stats(data.series_values[key])
        ax.fill_between(grid, q25, q75, color=fill, alpha=0.45, linewidth=0)
        ax.plot(grid, median, color=color, lw=2.0, label=label)

    for key, label, color in spec["baseline"]:
        ax.axhline(data.baseline_values[key], color=color, ls="--", lw=1.5, label=label)

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Normalized episode progress")
    ax.set_ylabel("Stiffness (N/m)")
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
    ax.grid(True, alpha=0.18)


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Track A controller K-curve comparison against baseline.")
    parser.add_argument(
        "--collection-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete_v2_160_40_success_only_contact_rich_v1",
        help="Root directory to search for eligible_residual_bc.npz collection datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "track_a_k_curve_figure_contact_rich_v1",
        help="Directory for the exported figure and summary JSON.",
    )
    parser.add_argument(
        "--figure-title",
        type=str,
        default="Stiffness of Baseline vs Residual Label on Contact-Rich Success-Only Collection",
        help="Overall title printed above the three panels.",
    )
    args = parser.parse_args(argv)

    _apply_publication_style()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    collection_root = args.collection_root.expanduser().resolve()
    scene_paths = {
        scene: _discover_path(collection_root, scene, "eligible_residual_bc.npz")
        for scene in SCENE_ORDER
    }
    scenes = {scene: _load_scene(scene, path) for scene, path in scene_paths.items()}

    fig, axes = plt.subplots(3, 1, figsize=(9.4, 8.8), sharex=True)
    for ax, scene in zip(axes, SCENE_ORDER, strict=True):
        _plot_scene(ax, scenes[scene], scene=scene, title=AXIS_INFO[scene]["title"])

    axes[0].legend(loc="upper right", fontsize=7.2, ncol=2)
    axes[1].legend(loc="upper right", fontsize=7.2, ncol=2)
    axes[2].legend(loc="upper right", fontsize=7.2, ncol=2)

    fig.suptitle(
        args.figure_title,
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.07, hspace=0.28)

    summary = {scene: data.summary | {"baseline": data.baseline_values} for scene, data in scenes.items()}
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _save_figure(fig, output_dir / "track_a_k_curve_figure")
    plt.close(fig)

    print(f"wrote_figure={output_dir / 'track_a_k_curve_figure.svg'}")
    print(f"wrote_summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
