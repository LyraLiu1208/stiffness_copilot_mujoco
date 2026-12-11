from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
(ROOT / ".mplconfig").mkdir(parents=True, exist_ok=True)
(ROOT / ".cache").mkdir(parents=True, exist_ok=True)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}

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


@dataclass(frozen=True)
class EpisodeTrace:
    episode_id: int
    episode_spec_id: str
    trajectory_family: str
    baseline_success: bool
    residual_success: bool
    baseline_raw_max_force: float
    residual_raw_max_force: float
    baseline_t: np.ndarray
    baseline_force: np.ndarray
    baseline_contact: np.ndarray
    residual_t: np.ndarray
    residual_force: np.ndarray
    residual_contact: np.ndarray


def apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
            "grid.color": PALETTE["grid"],
        }
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot paired-screening baseline vs residual contact-force time series for the first N episodes of each scene."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Root directory containing the paired_screening_raw_v2 scene folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory for the exported figures and summary JSON.",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=20,
        help="Keep episodes with episode_id in [0, limit-1]. Default: 20.",
    )
    parser.add_argument(
        "--scene",
        choices=SCENE_ORDER,
        nargs="+",
        default=list(SCENE_ORDER),
        help="Scenes to plot.",
    )
    return parser.parse_args(argv)


def _force_norm(row: dict[str, object]) -> float:
    if "normal_force" in row:
        try:
            return float(row["normal_force"])
        except (TypeError, ValueError):
            pass
    vec = np.asarray(row["contact_force_world"], dtype=float)
    return float(np.linalg.norm(vec))


def _load_trace(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_force_series(trace: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    force = np.asarray([_force_norm(row) for row in trace], dtype=float)
    contact = np.asarray([bool(row.get("contact_state", row.get("in_contact", False))) for row in trace], dtype=bool)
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


def _state_box(success: bool) -> dict[str, object]:
    return {
        "boxstyle": "round,pad=0.22",
        "facecolor": PALETTE["success_box"] if success else PALETTE["fail_box"],
        "edgecolor": PALETTE["success_edge"] if success else PALETTE["fail_edge"],
        "linewidth": 0.8,
    }


def _load_episode_traces(scene_root: Path, episode_limit: int) -> list[EpisodeTrace]:
    manifests = sorted(scene_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {scene_root}")

    traces: list[EpisodeTrace] = []
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        if str(manifest.get("scenario_scene")) not in SCENE_LABELS:
            continue
        episode_id = int(manifest["episode_id"])
        if episode_id >= episode_limit:
            continue
        episode_dir = Path(str(manifest["episode_dir"]))
        if not episode_dir.is_absolute():
            episode_dir = ROOT / episode_dir
        baseline_manifest = dict(manifest["baseline"])
        residual_manifest = dict(manifest["residual"])
        baseline_trace_path = episode_dir / "baseline_trace.jsonl"
        residual_trace_path = episode_dir / "residual_trace.jsonl"
        baseline_trace = _load_trace(baseline_trace_path)
        residual_trace = _load_trace(residual_trace_path)
        baseline_t, baseline_force, baseline_contact = _extract_force_series(baseline_trace)
        residual_t, residual_force, residual_contact = _extract_force_series(residual_trace)
        traces.append(
            EpisodeTrace(
                episode_id=episode_id,
                episode_spec_id=str(manifest["episode_spec_id"]),
                trajectory_family=str(manifest["trajectory_family"]),
                baseline_success=bool(baseline_manifest.get("success", False)),
                residual_success=bool(residual_manifest.get("success", False)),
                baseline_raw_max_force=float(baseline_manifest.get("raw_max_force", float("nan"))),
                residual_raw_max_force=float(residual_manifest.get("raw_max_force", float("nan"))),
                baseline_t=baseline_t,
                baseline_force=baseline_force,
                baseline_contact=baseline_contact,
                residual_t=residual_t,
                residual_force=residual_force,
                residual_contact=residual_contact,
            )
        )
    traces.sort(key=lambda item: item.episode_id)
    return traces


def _format_row_title(trace: EpisodeTrace) -> str:
    baseline_state = "OK" if trace.baseline_success else "FAIL"
    residual_state = "OK" if trace.residual_success else "FAIL"
    return (
        f"Episode {trace.episode_id} · {trace.trajectory_family} · "
        f"B {baseline_state} / R {residual_state} · "
        f"{trace.baseline_raw_max_force:.1f} -> {trace.residual_raw_max_force:.1f} N"
    )


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def _plot_scene(scene: str, traces: list[EpisodeTrace], output_root: Path, episode_limit: int) -> dict[str, Any]:
    x_max = 0.0
    for trace in traces:
        x_max = max(x_max, float(trace.baseline_t[-1]), float(trace.residual_t[-1]))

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
        row_y_max = max(10.0, float(np.max(trace.baseline_force)), float(np.max(trace.residual_force))) * 1.18
        contact_start, contact_end = _contact_window(
            trace.baseline_contact,
            trace.residual_contact,
            trace.baseline_t,
            trace.residual_t,
        )

        ax.axvspan(contact_start, contact_end, color=PALETTE["contact"], alpha=0.25, lw=0)
        ax.plot(
            trace.baseline_t,
            baseline_force_s,
            color=PALETTE["baseline"],
            lw=1.25,
            ls="--",
            alpha=0.95,
            label="Baseline",
        )
        ax.plot(
            trace.residual_t,
            residual_force_s,
            color=PALETTE["residual"],
            lw=1.55,
            alpha=0.98,
            label="Residual",
        )
        ax.plot(
            trace.baseline_t[-1],
            baseline_force_s[-1],
            marker="o" if trace.baseline_success else "x",
            markersize=4.5,
            color=PALETTE["baseline"],
            lw=0,
            zorder=5,
        )
        ax.plot(
            trace.residual_t[-1],
            residual_force_s[-1],
            marker="o" if trace.residual_success else "x",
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
            _format_row_title(trace),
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
            f"B {'OK' if trace.baseline_success else 'FAIL'}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            bbox=_state_box(trace.baseline_success),
        )
        ax.text(
            0.985,
            0.73,
            f"R {'OK' if trace.residual_success else 'FAIL'}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            bbox=_state_box(trace.residual_success),
        )
        if row_idx == nrows - 1:
            ax.set_xlabel("Time (s)", fontsize=8.1)
        else:
            ax.tick_params(labelbottom=False)

    label = SCENE_LABELS[scene]
    fig.suptitle(
        f"{label}: baseline vs residual contact force",
        fontsize=10.8,
        fontweight="bold",
        y=0.987,
    )
    fig.text(0.10, 0.938, f"{label} scene", fontsize=8.4, fontweight="bold", color=PALETTE["title"])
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
        f"Rows are the first {episode_limit} episodes in screening order for this scene.",
        fontsize=7.0,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.07, hspace=0.34)

    output_stem = output_root / scene / f"{scene}_paired_contact_force_timeseries_first{episode_limit}"
    _save_figure(fig, output_stem)
    plt.close(fig)

    return {
        "scene": scene,
        "label": label,
        "output_stem": str(output_stem),
        "episode_count": len(traces),
        "episodes": [
            {
                "episode_id": trace.episode_id,
                "episode_spec_id": trace.episode_spec_id,
                "trajectory_family": trace.trajectory_family,
                "baseline_success": trace.baseline_success,
                "residual_success": trace.residual_success,
                "baseline_raw_max_force": trace.baseline_raw_max_force,
                "residual_raw_max_force": trace.residual_raw_max_force,
            }
            for trace in traces
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_publication_style()

    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    figures: list[dict[str, Any]] = []
    for scene in args.scene:
        scene_root = input_root / scene
        traces = _load_episode_traces(scene_root, int(args.episode_limit))
        if not traces:
            raise ValueError(f"No episodes selected for scene {scene!r} under {scene_root}")
        figures.append(_plot_scene(scene, traces, output_root, int(args.episode_limit)))

    manifest_path = output_root / "paired_screening_force_timeseries_first20_manifest.json"
    manifest_payload = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "episode_limit": int(args.episode_limit),
        "scenes": list(args.scene),
        "figures": figures,
    }
    write_json(manifest_path, manifest_payload)

    print(f"wrote_manifest={manifest_path}")
    for entry in figures:
        print(f"wrote_figure={entry['output_stem']}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
