from __future__ import annotations

import argparse
import csv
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

SCENE_COLORS = {
    "circle": {"primary": PALETTE["blue_main"], "fill": PALETTE["blue_light"]},
    "polygon_circle_logic_v1": {"x": PALETTE["blue_main"], "x_fill": PALETTE["blue_light"], "y": PALETTE["teal"], "y_fill": PALETTE["teal_light"]},
    "star_circle_logic_v1": {"x": PALETTE["blue_main"], "x_fill": PALETTE["blue_light"], "y": PALETTE["red_strong"], "y_fill": PALETTE["red_light"]},
}


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    collection_path: Path
    paired_path: Path


@dataclass(frozen=True)
class CollectionSceneData:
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


@dataclass(frozen=True)
class PairedSceneData:
    scene: str
    path: Path
    rows: list[dict[str, str]]
    baseline_series: dict[str, np.ndarray]
    residual_series: dict[str, np.ndarray]
    baseline_contact: np.ndarray
    residual_contact: np.ndarray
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


def _episode_groups(episode_ids: np.ndarray) -> dict[int, np.ndarray]:
    groups: dict[int, np.ndarray] = {}
    for episode_id in np.unique(episode_ids):
        groups[int(episode_id)] = np.flatnonzero(episode_ids == episode_id)
    return groups


def _parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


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


def _load_collection_scene(scene: str, path: Path) -> CollectionSceneData:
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

    return CollectionSceneData(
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


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_policy_series(trace: list[dict[str, object]], scene: str) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    contact = np.asarray([bool(row["contact_state"]) for row in trace], dtype=bool)
    matrix = np.asarray([np.asarray(row["stiffness_matrix_command"], dtype=float) for row in trace], dtype=float)
    diag = np.diagonal(matrix, axis1=1, axis2=2)

    if scene == "circle":
        return t, {"K_lat": 0.5 * (diag[:, 0] + diag[:, 1])}, contact
    return t, {"Kx": diag[:, 0], "Ky": diag[:, 1]}, contact


def _load_paired_scene(scene: str, screening_index: Path, *, max_episodes: int | None = None) -> PairedSceneData:
    with screening_index.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if max_episodes is not None:
        rows = rows[:max_episodes]

    baseline_series: dict[str, list[np.ndarray]] = {}
    residual_series: dict[str, list[np.ndarray]] = {}
    baseline_contact_rows: list[np.ndarray] = []
    residual_contact_rows: list[np.ndarray] = []
    contact_union_rows: list[np.ndarray] = []

    for row in rows:
        baseline_path = ROOT / row["baseline_trace_path"]
        residual_path = ROOT / row["residual_trace_path"]
        baseline_trace = _load_jsonl(baseline_path)
        residual_trace = _load_jsonl(residual_path)

        baseline_t, baseline_values, baseline_contact = _extract_policy_series(baseline_trace, scene)
        residual_t, residual_values, residual_contact = _extract_policy_series(residual_trace, scene)

        grid = np.linspace(0.0, 1.0, 120)
        baseline_prog = (baseline_t - baseline_t[0]) / max(float(baseline_t[-1] - baseline_t[0]), 1e-9)
        residual_prog = (residual_t - residual_t[0]) / max(float(residual_t[-1] - residual_t[0]), 1e-9)

        for key, values in baseline_values.items():
            baseline_series.setdefault(key, []).append(np.interp(grid, baseline_prog, values))
        for key, values in residual_values.items():
            residual_series.setdefault(key, []).append(np.interp(grid, residual_prog, values))

        baseline_contact_rows.append(np.interp(grid, baseline_prog, baseline_contact.astype(float)))
        residual_contact_rows.append(np.interp(grid, residual_prog, residual_contact.astype(float)))
        contact_union_rows.append(np.maximum(baseline_contact_rows[-1], residual_contact_rows[-1]))

    baseline_series_arr = {key: np.vstack(series) for key, series in baseline_series.items()}
    residual_series_arr = {key: np.vstack(series) for key, series in residual_series.items()}
    baseline_contact = np.vstack(baseline_contact_rows) if baseline_contact_rows else np.zeros((0, 120), dtype=float)
    residual_contact = np.vstack(residual_contact_rows) if residual_contact_rows else np.zeros((0, 120), dtype=float)
    contact_union = np.vstack(contact_union_rows) if contact_union_rows else np.zeros((0, 120), dtype=float)

    summary = {
        "episode_count": int(len(rows)),
        "baseline_success_count": int(sum(_parse_bool(row.get("baseline_success", False)) for row in rows)),
        "residual_success_count": int(sum(_parse_bool(row.get("residual_success", False)) for row in rows)),
        "baseline_contact_fraction": float(np.mean(baseline_contact)) if baseline_contact.size else 0.0,
        "residual_contact_fraction": float(np.mean(residual_contact)) if residual_contact.size else 0.0,
        "contact_union_fraction": float(np.mean(contact_union)) if contact_union.size else 0.0,
    }

    return PairedSceneData(
        scene=scene,
        path=screening_index,
        rows=rows,
        baseline_series=baseline_series_arr,
        residual_series=residual_series_arr,
        baseline_contact=baseline_contact,
        residual_contact=residual_contact,
        summary=summary,
    )


def _band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    q25 = np.percentile(values, 25.0, axis=0)
    q75 = np.percentile(values, 75.0, axis=0)
    return median, q25, q75


def _contact_mean(contact: np.ndarray) -> np.ndarray:
    if contact.size == 0:
        return np.zeros(120, dtype=float)
    return np.mean(contact, axis=0)


def _plot_collection_scene(ax: plt.Axes, data: CollectionSceneData, *, scene: str, title: str) -> None:
    colors = SCENE_COLORS[scene]
    grid = np.linspace(0.0, 1.0, data.series_values["Kx"].shape[1])
    contact = _contact_mean(np.vstack([
        np.interp(grid, data.normalized_progress[idx], data.contact_mask[idx].astype(float))
        for idx in data.episode_indices.values()
    ]))
    if np.any(contact > 0.5):
        ax.fill_between(
            grid,
            0,
            1,
            where=contact > 0.5,
            color=PALETTE["neutral_light"],
            alpha=0.20,
            transform=ax.get_xaxis_transform(),
        )

    if scene == "circle":
        median, q25, q75 = _band_stats(data.series_values["K_lat"])
        ax.fill_between(grid, q25, q75, color=colors["fill"], alpha=0.45, linewidth=0)
        ax.plot(grid, median, color=colors["primary"], lw=2.0, label="Stiffness label")
        ax.axhline(data.baseline_values["baseline"], color=PALETTE["neutral_mid"], ls="--", lw=1.5, label="Baseline")
    else:
        median_x, q25_x, q75_x = _band_stats(data.series_values["Kx"])
        median_y, q25_y, q75_y = _band_stats(data.series_values["Ky"])
        ax.fill_between(grid, q25_x, q75_x, color=SCENE_COLORS[scene]["x_fill"], alpha=0.40, linewidth=0)
        ax.fill_between(grid, q25_y, q75_y, color=SCENE_COLORS[scene]["y_fill"], alpha=0.35, linewidth=0)
        ax.plot(grid, median_x, color=SCENE_COLORS[scene]["x"], lw=2.0, label="Stiffness label (x)")
        ax.plot(grid, median_y, color=SCENE_COLORS[scene]["y"], lw=2.0, label="Stiffness label (y)")
        ax.axhline(data.baseline_values["baseline_x"], color=PALETTE["neutral_mid"], ls="--", lw=1.3, label="Baseline (x)")
        ax.axhline(data.baseline_values["baseline_y"], color=PALETTE["neutral_mid"], ls=":", lw=1.3, label="Baseline (y)")

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Normalized episode progress")
    ax.set_ylabel("Stiffness (N/m)")
    if title:
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
    ax.grid(True, alpha=0.18)
    ax.tick_params(axis="both", labelsize=7.8)


def _plot_paired_scene(axs: list[plt.Axes], data: PairedSceneData, *, scene: str, title: str) -> None:
    colors = SCENE_COLORS[scene]
    grid = np.linspace(0.0, 1.0, next(iter(data.baseline_series.values())).shape[1] if data.baseline_series else 120)
    contact = _contact_mean(np.maximum(data.baseline_contact, data.residual_contact))

    axes = axs
    if np.any(contact > 0.5):
        for ax in axes:
            ax.fill_between(
                grid,
                0,
                1,
                where=contact > 0.5,
                color=PALETTE["neutral_light"],
                alpha=0.20,
                transform=ax.get_xaxis_transform(),
            )

    if scene == "circle":
        ax = axes[0]
        baseline = data.baseline_series["K_lat"]
        residual = data.residual_series["K_lat"]
        baseline_m, baseline_q25, baseline_q75 = _band_stats(baseline)
        residual_m, residual_q25, residual_q75 = _band_stats(residual)
        ax.fill_between(grid, baseline_q25, baseline_q75, color=PALETTE["neutral_light"], alpha=0.45, linewidth=0)
        ax.fill_between(grid, residual_q25, residual_q75, color=colors["fill"], alpha=0.40, linewidth=0)
        ax.plot(grid, baseline_m, color=PALETTE["neutral_mid"], ls="--", lw=1.5, label="Baseline policy")
        ax.plot(grid, residual_m, color=colors["primary"], lw=2.0, label="Residual policy")
        ax.set_ylabel("K_lat (N/m)")
        if title:
            ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Normalized episode progress")
        ax.grid(True, alpha=0.18)
        ax.tick_params(axis="both", labelsize=7.8)
    else:
        labels = ["Kx", "Ky"]
        for ax, key, fill_key, line_key, label in [
            (axes[0], "Kx", "x_fill", "x", "Kx"),
            (axes[1], "Ky", "y_fill", "y", "Ky"),
        ]:
            baseline = data.baseline_series[key]
            residual = data.residual_series[key]
            baseline_m, baseline_q25, baseline_q75 = _band_stats(baseline)
            residual_m, residual_q25, residual_q75 = _band_stats(residual)
            ax.fill_between(grid, baseline_q25, baseline_q75, color=PALETTE["neutral_light"], alpha=0.40, linewidth=0)
            ax.fill_between(grid, residual_q25, residual_q75, color=colors[fill_key], alpha=0.38, linewidth=0)
            ax.plot(grid, baseline_m, color=PALETTE["neutral_mid"], ls="--", lw=1.4, label="Baseline policy")
            ax.plot(grid, residual_m, color=colors[line_key], lw=2.0, label="Residual policy")
            ax.set_ylabel(f"{label} (N/m)")
            ax.set_xlim(0.0, 1.0)
            ax.grid(True, alpha=0.18)
            ax.tick_params(axis="both", labelsize=7.8)
        if title:
            axes[0].set_title(title, loc="left", fontsize=9.2, fontweight="bold")
        axes[1].set_xlabel("Normalized episode progress")
        axes[0].set_xlabel("")
        axes[0].tick_params(labelbottom=False)


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def _scene_output_stem(output_dir: Path, mode: str, scene: str) -> Path:
    return output_dir / mode / f"{scene}_{mode}_k_curve"


def _scene_layout(mode: str, scene: str) -> tuple[plt.Figure, list[plt.Axes]]:
    if mode == "collection" or scene == "circle":
        fig, ax = plt.subplots(1, 1, figsize=(6.6, 4.4))
        return fig, [ax]
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 5.9), sharex=True)
    return fig, list(axes)


def _write_scene_figure(
    *,
    mode: str,
    scene: str,
    label: str,
    collection: CollectionSceneData | None,
    paired: PairedSceneData | None,
    output_dir: Path,
    show_title: bool,
) -> dict[str, object]:
    fig, axes = _scene_layout(mode, scene)
    if mode == "collection":
        assert collection is not None
        _plot_collection_scene(axes[0], collection, scene=scene, title="")
        handles = axes[0].get_legend_handles_labels()
        if handles[0]:
            axes[0].legend(loc="upper right", fontsize=7.2, ncol=2)
        summary = collection.summary | {"path": str(collection.path)}
    else:
        assert paired is not None
        _plot_paired_scene(axes, paired, scene=scene, title="")
        if scene == "circle":
            axes[0].legend(loc="upper right", fontsize=7.2, ncol=2)
        else:
            axes[0].legend(loc="upper right", fontsize=7.2, ncol=2)
            axes[1].legend(loc="upper right", fontsize=7.2, ncol=2)
        summary = paired.summary | {"path": str(paired.path)}

    if show_title:
        fig.suptitle(
            f"{label} scene: {'baseline vs stiffness label' if mode == 'collection' else 'baseline vs residual policy'}",
            fontsize=10.8,
            fontweight="bold",
            y=0.985,
        )
        fig.subplots_adjust(left=0.10, right=0.97, top=0.89, bottom=0.10, hspace=0.18)
    else:
        fig.subplots_adjust(left=0.10, right=0.97, top=0.96, bottom=0.10, hspace=0.14)

    stem = _scene_output_stem(output_dir, mode, scene)
    stem.parent.mkdir(parents=True, exist_ok=True)
    _save_figure(fig, stem)
    plt.close(fig)
    return {"scene": scene, "mode": mode, "output_stem": str(stem), "summary": summary}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Track-A style K-curve figures for collection and paired screening.")
    parser.add_argument(
        "--collection-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete",
        help="Root directory to search for eligible_residual_bc.npz collection datasets.",
    )
    parser.add_argument(
        "--paired-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete",
        help="Root directory to search for screening_index.csv paired screening datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "track_a_k_curve_suite",
        help="Directory for exported figures and JSON summaries.",
    )
    parser.add_argument(
        "--mode",
        choices=("collection", "paired", "both"),
        default="both",
        help="Which figure family to generate.",
    )
    parser.add_argument(
        "--paired-max-episodes",
        type=int,
        default=None,
        help="Optional cap on paired screening episodes per scene.",
    )
    parser.add_argument(
        "--no-title",
        action="store_true",
        help="Omit the figure suptitle for paper-ready exports.",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        choices=SCENE_ORDER,
        default=list(SCENE_ORDER),
        help="Scenes to plot.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    _apply_publication_style()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_specs = [
        SceneSpec(
            key=scene,
            label=SCENE_LABELS[scene],
            collection_path=_discover_path(args.collection_root.expanduser().resolve(), scene, "eligible_residual_bc.npz"),
            paired_path=_discover_path(args.paired_root.expanduser().resolve(), scene, "screening_index.csv"),
        )
        for scene in args.scenes
    ]

    manifests: list[dict[str, object]] = []
    collection_data: dict[str, CollectionSceneData] = {}
    paired_data: dict[str, PairedSceneData] = {}

    if args.mode in {"collection", "both"}:
        for spec in scene_specs:
            collection_data[spec.key] = _load_collection_scene(spec.key, spec.collection_path)
            manifests.append(
                _write_scene_figure(
                    mode="collection",
                    scene=spec.key,
                    label=spec.label,
                    collection=collection_data[spec.key],
                    paired=None,
                    output_dir=output_dir,
                    show_title=not args.no_title,
                )
            )

    if args.mode in {"paired", "both"}:
        for spec in scene_specs:
            paired_data[spec.key] = _load_paired_scene(spec.key, spec.paired_path, max_episodes=args.paired_max_episodes)
            manifests.append(
                _write_scene_figure(
                    mode="paired",
                    scene=spec.key,
                    label=spec.label,
                    collection=None,
                    paired=paired_data[spec.key],
                    output_dir=output_dir,
                    show_title=not args.no_title,
                )
            )

    manifest_path = output_dir / "track_a_k_curve_suite_manifest.json"
    manifest_payload = {
        "mode": args.mode,
        "collection_root": str(args.collection_root.expanduser().resolve()),
        "paired_root": str(args.paired_root.expanduser().resolve()),
        "scenes": [spec.key for spec in scene_specs],
        "figures": manifests,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote_manifest={manifest_path}")
    for entry in manifests:
        print(f"wrote_figure={entry['output_stem']}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
