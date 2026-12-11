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
    "baseline": "#5B6472",
    "residual": "#1F77B4",
    "contact": "#F5E4C6",
    "grid": "#C8CDD5",
    "title": "#111827",
    "success_box": "#D1FAE5",
    "success_edge": "#10B981",
    "fail_box": "#FEE2E2",
    "fail_edge": "#EF4444",
}

SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}

SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    screening_index: Path


@dataclass(frozen=True)
class EpisodeTrace:
    row: dict[str, str]
    baseline_t: np.ndarray
    baseline_force: np.ndarray
    baseline_contact: np.ndarray
    residual_t: np.ndarray
    residual_force: np.ndarray
    residual_contact: np.ndarray


def _apply_publication_style() -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["font.size"] = 8
    mpl.rcParams["axes.spines.right"] = False
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.linewidth"] = 0.8
    mpl.rcParams["legend.frameon"] = False


def _parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _choose_best_candidate(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No matching screening_index.csv files were found.")

    def score(path: Path) -> tuple[int, int, float, str]:
        rel = path.as_posix()
        in_runs = 1 if "/_runs/" in rel else 0
        depth = len(path.parts)
        mtime = path.stat().st_mtime
        return (in_runs, depth, -mtime, rel)

    return min(candidates, key=score)


def _discover_screening_index(root: Path, scene_key: str) -> Path:
    if root.is_file():
        if root.name == "screening_index.csv" and scene_key in root.as_posix():
            return root
        raise FileNotFoundError(f"Explicit path does not match {scene_key!r}: {root}")

    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    candidates = [
        path
        for path in root.rglob("screening_index.csv")
        if scene_key in path.as_posix()
    ]
    return _choose_best_candidate(candidates)


def _load_rows(screening_index: Path) -> list[dict[str, str]]:
    with screening_index.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _select_rows(
    rows: list[dict[str, str]],
    episode_ids: list[int] | None,
    max_episodes: int | None,
) -> list[dict[str, str]]:
    if episode_ids is not None and len(episode_ids) > 0:
        lookup = {int(row["episode_id"]): row for row in rows}
        selected = [lookup[eid] for eid in episode_ids if eid in lookup]
    else:
        selected = list(rows)
    if max_episodes is not None:
        selected = selected[: max(0, int(max_episodes))]
    if not selected:
        raise ValueError("No episodes selected for plotting.")
    return selected


def _load_trace(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _force_norm(row: dict[str, object]) -> float:
    if "normal_force" in row:
        try:
            return float(row["normal_force"])
        except (TypeError, ValueError):
            pass
    vec = np.asarray(row["contact_force_world"], dtype=float)
    return float(np.linalg.norm(vec))


def _extract_force_series(trace: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    force = np.asarray([_force_norm(row) for row in trace], dtype=float)
    contact = np.asarray([bool(row["contact_state"]) for row in trace], dtype=bool)
    return t, force, contact


def _rolling_mean(values: np.ndarray, window: int = 21) -> np.ndarray:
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


def _contact_window(
    baseline_contact: np.ndarray,
    residual_contact: np.ndarray,
    baseline_t: np.ndarray,
    residual_t: np.ndarray,
) -> tuple[float, float]:
    union = baseline_contact | residual_contact
    if not np.any(union):
        return 0.0, max(float(baseline_t[-1]), float(residual_t[-1]))
    baseline_idx = np.flatnonzero(baseline_contact)
    residual_idx = np.flatnonzero(residual_contact)
    first = min(
        float(baseline_t[baseline_idx[0]]) if baseline_idx.size else float(residual_t[residual_idx[0]]),
        float(residual_t[residual_idx[0]]) if residual_idx.size else float(baseline_t[baseline_idx[0]]),
    )
    last = max(
        float(baseline_t[baseline_idx[-1]]) if baseline_idx.size else float(residual_t[residual_idx[-1]]),
        float(residual_t[residual_idx[-1]]) if residual_idx.size else float(baseline_t[baseline_idx[-1]]),
    )
    return first, last


def _format_row_title(row: dict[str, str]) -> str:
    baseline_max = float(row.get("baseline_raw_max_force", "nan"))
    residual_max = float(row.get("residual_raw_max_force", "nan"))
    baseline_state = "OK" if _parse_bool(row.get("baseline_success", False)) else "FAIL"
    residual_state = "OK" if _parse_bool(row.get("residual_success", False)) else "FAIL"
    return (
        f"Episode {row['episode_order']} · {row['trajectory_family']} · "
        f"B {baseline_state} / R {residual_state} · "
        f"{baseline_max:.1f} -> {residual_max:.1f} N"
    )


def _state_box(success: bool) -> dict[str, object]:
    return {
        "boxstyle": "round,pad=0.22",
        "facecolor": PALETTE["success_box"] if success else PALETTE["fail_box"],
        "edgecolor": PALETTE["success_edge"] if success else PALETTE["fail_edge"],
        "linewidth": 0.8,
    }


def _load_episode_trace(row: dict[str, str]) -> EpisodeTrace:
    baseline_path = ROOT / row["baseline_trace_path"]
    residual_path = ROOT / row["residual_trace_path"]
    baseline_trace = _load_trace(baseline_path)
    residual_trace = _load_trace(residual_path)
    baseline_t, baseline_force, baseline_contact = _extract_force_series(baseline_trace)
    residual_t, residual_force, residual_contact = _extract_force_series(residual_trace)
    return EpisodeTrace(
        row=row,
        baseline_t=baseline_t,
        baseline_force=baseline_force,
        baseline_contact=baseline_contact,
        residual_t=residual_t,
        residual_force=residual_force,
        residual_contact=residual_contact,
    )


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def _plot_scene(scene: str, label: str, screening_index: Path, selected_rows: list[dict[str, str]], output_dir: Path) -> dict[str, object]:
    traces = [_load_episode_trace(row) for row in selected_rows]
    x_max = 0.0
    f_max = 0.0
    for trace in traces:
        x_max = max(x_max, float(trace.baseline_t[-1]), float(trace.residual_t[-1]))
        f_max = max(f_max, float(np.max(trace.baseline_force)), float(np.max(trace.residual_force)))

    nrows = len(traces)
    fig_h = max(4.6, 2.0 * nrows + 1.55)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=1,
        figsize=(10.1, fig_h),
        sharex=True,
        sharey=False,
        constrained_layout=False,
    )
    if nrows == 1:
        axes = np.asarray([axes])

    for row_idx, trace in enumerate(traces):
        ax = axes[row_idx]
        baseline_force_s = _rolling_mean(trace.baseline_force, window=21)
        residual_force_s = _rolling_mean(trace.residual_force, window=21)
        row_y_max = max(
            10.0,
            float(np.max(trace.baseline_force)),
            float(np.max(trace.residual_force)),
        ) * 1.18
        contact_start, contact_end = _contact_window(
            trace.baseline_contact,
            trace.residual_contact,
            trace.baseline_t,
            trace.residual_t,
        )
        ax.axvspan(contact_start, contact_end, color=PALETTE["contact"], alpha=0.25, lw=0)
        ax.plot(trace.baseline_t, baseline_force_s, color=PALETTE["baseline"], lw=1.25, ls="--", alpha=0.95, label="Baseline")
        ax.plot(trace.residual_t, residual_force_s, color=PALETTE["residual"], lw=1.55, alpha=0.98, label="Residual")
        baseline_success = _parse_bool(trace.row.get("baseline_success", False))
        residual_success = _parse_bool(trace.row.get("residual_success", False))
        ax.plot(
            trace.baseline_t[-1],
            baseline_force_s[-1],
            marker="o" if baseline_success else "x",
            markersize=4.5,
            color=PALETTE["baseline"],
            lw=0,
            zorder=5,
        )
        ax.plot(
            trace.residual_t[-1],
            residual_force_s[-1],
            marker="o" if residual_success else "x",
            markersize=4.5,
            color=PALETTE["residual"],
            lw=0,
            zorder=5,
        )
        ax.set_xlim(0.0, x_max)
        ax.set_ylim(0.0, row_y_max)
        ax.grid(True, alpha=0.18, color=PALETTE["grid"], linewidth=0.6)
        ax.tick_params(axis="both", labelsize=7.4)
        ax.set_ylabel("Contact force |F| (N)", fontsize=8.1)
        ax.text(
            0.02,
            0.08,
            _format_row_title(trace.row),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["title"],
        )
        ax.text(
            0.985,
            0.90,
            f"B {'OK' if baseline_success else 'FAIL'}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            bbox=_state_box(baseline_success),
        )
        ax.text(
            0.985,
            0.73,
            f"R {'OK' if residual_success else 'FAIL'}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            bbox=_state_box(residual_success),
        )
        if row_idx == nrows - 1:
            ax.set_xlabel("Time (s)", fontsize=8.1)
        else:
            ax.tick_params(labelbottom=False)

    fig.suptitle(
        f"{label}: baseline vs residual contact force",
        fontsize=10.8,
        fontweight="bold",
        y=0.987,
    )
    fig.text(0.10, 0.938, f"{scene.split('_')[0].capitalize()} scene", fontsize=8.4, fontweight="bold", color=PALETTE["title"])
    legend_handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.25, ls="--", label="Baseline"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.55, label="Residual"),
        Line2D([0], [0], color=PALETTE["contact"], lw=6, alpha=0.35, label="Contact window"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["success_edge"], markeredgecolor=PALETTE["success_edge"], markersize=6, label="Success"),
        Line2D([0], [0], marker="x", color=PALETTE["fail_edge"], linestyle="None", markersize=6, label="Failure"),
    ]
    fig.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(0.985, 0.967), fontsize=7.2, frameon=False, ncol=3)
    fig.text(
        0.08,
        0.015,
        "Rows are shown in screening order unless episode ids are explicitly selected.",
        fontsize=7.0,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.07, hspace=0.34)

    output_stem = output_dir / scene / f"{scene}_paired_contact_force_timeseries"
    _save_figure(fig, output_stem)
    plt.close(fig)

    episode_payload = []
    for trace in traces:
        episode_payload.append(
            {
                "episode_order": int(trace.row["episode_order"]),
                "episode_id": trace.row["episode_id"],
                "episode_spec_id": trace.row["episode_spec_id"],
                "trajectory_family": trace.row["trajectory_family"],
                "baseline_raw_max_force": float(trace.row["baseline_raw_max_force"]),
                "residual_raw_max_force": float(trace.row["residual_raw_max_force"]),
            }
        )

    return {
        "scene": scene,
        "label": label,
        "screening_index": str(screening_index),
        "output_stem": str(output_stem),
        "episode_count": len(traces),
        "episodes": episode_payload,
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot paired screening baseline vs residual contact force time series for any number of episodes.")
    parser.add_argument(
        "--screening-root",
        type=Path,
        default=ROOT / "artifacts" / "v2_complete",
        help="Root directory to search for the latest screening_index.csv per scene.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "paired_screening_force_timeseries_suite",
        help="Directory for the exported figures and summary JSON.",
    )
    parser.add_argument(
        "--scene",
        choices=SCENE_ORDER,
        nargs="+",
        default=list(SCENE_ORDER),
        help="Scenes to plot.",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    _apply_publication_style()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifests: list[dict[str, object]] = []
    for scene in args.scene:
        screening_index = _discover_screening_index(args.screening_root.expanduser().resolve(), scene)
        rows = _load_rows(screening_index)
        selected_rows = _select_rows(rows, args.episode_ids, args.max_episodes)
        manifests.append(
            _plot_scene(
                scene=scene,
                label=SCENE_LABELS[scene],
                screening_index=screening_index,
                selected_rows=selected_rows,
                output_dir=output_dir,
            )
        )

    manifest_path = output_dir / "paired_screening_force_timeseries_suite_manifest.json"
    manifest_payload = {
        "screening_root": str(args.screening_root.expanduser().resolve()),
        "scenes": list(args.scene),
        "episode_ids": args.episode_ids,
        "max_episodes": args.max_episodes,
        "figures": manifests,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote_manifest={manifest_path}")
    for entry in manifests:
        print(f"wrote_figure={entry['output_stem']}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
