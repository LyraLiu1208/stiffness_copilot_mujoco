from __future__ import annotations

import argparse
import csv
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
    "baseline_fill": "#D5DBE3",
    "residual": "#1F77B4",
    "residual_fill": "#CFE0F5",
    "improved": "#2B8A3E",
    "worsened": "#C2410C",
    "grid": "#CBD5E1",
    "title": "#111827",
    "neutral": "#6B7280",
}


@dataclass(frozen=True)
class EpisodeSummary:
    scene: str
    episode_id: int
    episode_spec_id: str
    trajectory_family: str
    baseline_success: bool
    residual_success: bool
    baseline_raw_max_force: float
    residual_raw_max_force: float
    baseline_final_depth: float
    residual_final_depth: float
    baseline_termination_reason: str
    residual_termination_reason: str

    @property
    def delta_raw_max_force(self) -> float:
        return self.residual_raw_max_force - self.baseline_raw_max_force

    @property
    def improved_force(self) -> bool:
        return self.delta_raw_max_force <= 0.0

    @property
    def force_category(self) -> str:
        return "improved" if self.improved_force else "worsened"

    @property
    def outcome_category(self) -> str:
        if self.baseline_success and self.residual_success:
            return "B succ / R succ"
        if self.baseline_success and not self.residual_success:
            return "B succ / R fail"
        if not self.baseline_success and self.residual_success:
            return "B fail / R succ"
        return "B fail / R fail"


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
            "axes.linewidth": 0.9,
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


def write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_ready(value) for key, value in row.items()})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract and analyze the first N paired-screening episodes from the "
            "current raw run without waiting for the full screening to finish."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Root directory that contains the paired_screening_raw_v2 scene folders.",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=20,
        help="Keep episodes with episode_id in [0, limit-1]. Default: 20.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory where the summary table and figure will be written.",
    )
    return parser.parse_args(argv)


def _load_first_n_summaries(input_root: Path, episode_limit: int) -> dict[str, list[EpisodeSummary]]:
    manifests = sorted(input_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {input_root}")

    grouped: dict[str, list[EpisodeSummary]] = {scene: [] for scene in SCENE_ORDER}
    for manifest_path in manifests:
        if "paired_screening_raw_v2" not in manifest_path.as_posix():
            continue
        manifest = read_json(manifest_path)
        scene = str(manifest.get("scenario_scene"))
        if scene not in grouped:
            continue
        episode_id = int(manifest["episode_id"])
        if episode_id >= episode_limit:
            continue
        baseline = dict(manifest["baseline"])
        residual = dict(manifest["residual"])
        grouped[scene].append(
            EpisodeSummary(
                scene=scene,
                episode_id=episode_id,
                episode_spec_id=str(manifest["episode_spec_id"]),
                trajectory_family=str(manifest["trajectory_family"]),
                baseline_success=bool(baseline.get("success", False)),
                residual_success=bool(residual.get("success", False)),
                baseline_raw_max_force=float(baseline.get("raw_max_force", float("nan"))),
                residual_raw_max_force=float(residual.get("raw_max_force", float("nan"))),
                baseline_final_depth=float(baseline.get("final_depth", float("nan"))),
                residual_final_depth=float(residual.get("final_depth", float("nan"))),
                baseline_termination_reason=str(baseline.get("termination_reason", "")),
                residual_termination_reason=str(residual.get("termination_reason", "")),
            )
        )

    for scene in grouped:
        grouped[scene].sort(key=lambda item: item.episode_id)
    return grouped


def _scene_stats(rows: list[EpisodeSummary]) -> dict[str, Any]:
    if not rows:
        return {
            "episodes": 0,
            "baseline_success_count": 0,
            "residual_success_count": 0,
            "force_improved_count": 0,
            "force_worsened_count": 0,
            "mean_baseline_raw_max_force": None,
            "mean_residual_raw_max_force": None,
            "mean_delta_raw_max_force": None,
        }

    baseline_success_count = sum(int(row.baseline_success) for row in rows)
    residual_success_count = sum(int(row.residual_success) for row in rows)
    force_improved_count = sum(int(row.improved_force) for row in rows)
    force_worsened_count = len(rows) - force_improved_count
    baseline_force = np.asarray([row.baseline_raw_max_force for row in rows], dtype=float)
    residual_force = np.asarray([row.residual_raw_max_force for row in rows], dtype=float)
    delta_force = residual_force - baseline_force
    return {
        "episodes": int(len(rows)),
        "baseline_success_count": int(baseline_success_count),
        "residual_success_count": int(residual_success_count),
        "force_improved_count": int(force_improved_count),
        "force_worsened_count": int(force_worsened_count),
        "mean_baseline_raw_max_force": float(np.mean(baseline_force)),
        "mean_residual_raw_max_force": float(np.mean(residual_force)),
        "mean_delta_raw_max_force": float(np.mean(delta_force)),
        "median_delta_raw_max_force": float(np.median(delta_force)),
    }


def _summary_rows(grouped: dict[str, list[EpisodeSummary]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scene in SCENE_ORDER:
        for item in grouped.get(scene, []):
            rows.append(
                {
                    "scene": scene,
                    "scene_label": SCENE_LABELS[scene],
                    "episode_id": item.episode_id,
                    "episode_spec_id": item.episode_spec_id,
                    "trajectory_family": item.trajectory_family,
                    "baseline_success": item.baseline_success,
                    "residual_success": item.residual_success,
                    "baseline_raw_max_force": item.baseline_raw_max_force,
                    "residual_raw_max_force": item.residual_raw_max_force,
                    "delta_raw_max_force": item.delta_raw_max_force,
                    "improved_force": item.improved_force,
                    "outcome_category": item.outcome_category,
                    "force_category": item.force_category,
                    "baseline_final_depth": item.baseline_final_depth,
                    "residual_final_depth": item.residual_final_depth,
                    "baseline_termination_reason": item.baseline_termination_reason,
                    "residual_termination_reason": item.residual_termination_reason,
                }
            )
    return rows


def _plot_scene(ax_line: plt.Axes, ax_scatter: plt.Axes, scene: str, rows: list[EpisodeSummary]) -> None:
    label = SCENE_LABELS[scene]
    episode_ids = np.asarray([row.episode_id for row in rows], dtype=float)
    baseline_force = np.asarray([row.baseline_raw_max_force for row in rows], dtype=float)
    residual_force = np.asarray([row.residual_raw_max_force for row in rows], dtype=float)
    delta_force = residual_force - baseline_force

    if episode_ids.size == 0:
        ax_line.set_axis_off()
        ax_scatter.set_axis_off()
        return

    y_min = float(np.min(np.concatenate([baseline_force, residual_force])))
    y_max = float(np.max(np.concatenate([baseline_force, residual_force])))
    y_pad = max(5.0, 0.1 * max(1.0, y_max - y_min))

    ax_line.plot(
        episode_ids,
        baseline_force,
        color=PALETTE["baseline"],
        lw=1.3,
        alpha=0.9,
        marker="o",
        ms=3.8,
        mfc="white",
        mec=PALETTE["baseline"],
        mew=0.9,
        label="Baseline",
    )
    ax_line.plot(
        episode_ids,
        residual_force,
        color=PALETTE["residual"],
        lw=1.4,
        alpha=0.95,
        marker="s",
        ms=3.8,
        mfc="white",
        mec=PALETTE["residual"],
        mew=0.9,
        label="Residual policy",
    )

    for row in rows:
        line_color = PALETTE["improved"] if row.improved_force else PALETTE["worsened"]
        ax_line.vlines(
            row.episode_id,
            row.baseline_raw_max_force,
            row.residual_raw_max_force,
            color=line_color,
            alpha=0.25,
            lw=0.9,
            zorder=0,
        )
        ax_line.scatter(
            row.episode_id,
            row.baseline_raw_max_force,
            s=34,
            marker="o",
            facecolor=PALETTE["baseline_fill"] if row.baseline_success else "white",
            edgecolor=PALETTE["baseline"],
            linewidth=0.9,
            zorder=3,
        )
        ax_line.scatter(
            row.episode_id,
            row.residual_raw_max_force,
            s=36,
            marker="s",
            facecolor=PALETTE["residual_fill"] if row.residual_success else "white",
            edgecolor=PALETTE["residual"],
            linewidth=0.9,
            zorder=4,
        )

    ax_line.set_xlim(-0.5, float(episode_ids.max()) + 0.5)
    ax_line.set_ylim(y_min - y_pad, y_max + y_pad)
    ax_line.set_xticks(episode_ids.astype(int))
    ax_line.set_xlabel("Episode id", fontsize=8.2)
    ax_line.set_ylabel("Raw max force (N)", fontsize=8.2)
    ax_line.set_title(
        (
            f"{label} | first {len(rows)} episodes\n"
            f"B succ {sum(int(r.baseline_success) for r in rows)}/{len(rows)} | "
            f"R succ {sum(int(r.residual_success) for r in rows)}/{len(rows)} | "
            f"force improved {sum(int(r.improved_force) for r in rows)}/{len(rows)}"
        ),
        loc="left",
        fontsize=9.0,
        pad=5.0,
    )

    categories = {
        "B succ / R succ": {"color": "#2563EB", "marker": "o"},
        "B succ / R fail": {"color": "#F59E0B", "marker": "o"},
        "B fail / R succ": {"color": "#0F766E", "marker": "s"},
        "B fail / R fail": {"color": "#DC2626", "marker": "s"},
    }
    for row in rows:
        spec = categories[row.outcome_category]
        ax_scatter.scatter(
            row.baseline_raw_max_force,
            row.residual_raw_max_force,
            s=40,
            marker=spec["marker"],
            facecolor=spec["color"],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.92,
        )

    combined = np.concatenate([baseline_force, residual_force])
    c_min = float(np.min(combined))
    c_max = float(np.max(combined))
    c_pad = max(5.0, 0.1 * max(1.0, c_max - c_min))
    ax_scatter.plot(
        [c_min - c_pad, c_max + c_pad],
        [c_min - c_pad, c_max + c_pad],
        color=PALETTE["neutral"],
        lw=1.0,
        ls="--",
        alpha=0.8,
    )
    ax_scatter.set_xlim(c_min - c_pad, c_max + c_pad)
    ax_scatter.set_ylim(c_min - c_pad, c_max + c_pad)
    ax_scatter.set_xlabel("Baseline raw max force (N)", fontsize=8.2)
    ax_scatter.set_ylabel("Residual raw max force (N)", fontsize=8.2)
    ax_scatter.set_title(f"{label} | paired force reduction", loc="left", fontsize=9.0, pad=5.0)

    text = (
        f"mean ΔF = {np.mean(delta_force):.1f} N\n"
        f"median ΔF = {np.median(delta_force):.1f} N\n"
        f"improved = {sum(int(r.improved_force) for r in rows)}/{len(rows)}"
    )
    ax_scatter.text(
        0.03,
        0.97,
        text,
        transform=ax_scatter.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "white",
            "edgecolor": PALETTE["grid"],
            "linewidth": 0.8,
        },
    )


def _figure_legend(fig: plt.Figure) -> None:
    handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, marker="o", mfc="white", mec=PALETTE["baseline"], mew=0.9, label="Baseline series"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.4, marker="s", mfc="white", mec=PALETTE["residual"], mew=0.9, label="Residual policy series"),
        Line2D([0], [0], color=PALETTE["improved"], lw=1.2, label="Residual force <= baseline"),
        Line2D([0], [0], color=PALETTE["worsened"], lw=1.2, label="Residual force > baseline"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563EB", markeredgecolor="white", markersize=6, label="B succ / R succ"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F59E0B", markeredgecolor="white", markersize=6, label="B succ / R fail"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#0F766E", markeredgecolor="white", markersize=6, label="B fail / R succ"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#DC2626", markeredgecolor="white", markersize=6, label="B fail / R fail"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=4,
        fontsize=7.1,
        frameon=False,
        handletextpad=0.6,
        columnspacing=1.2,
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_publication_style()

    grouped = _load_first_n_summaries(args.input_root.expanduser().resolve(), int(args.episode_limit))
    summary_rows = _summary_rows(grouped)

    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    csv_path = output_root / "paired_screening_first20_episode_summary.csv"
    json_path = output_root / "paired_screening_first20_scene_summary.json"
    figure_stem = output_root / "paired_screening_first20_peak_force_summary"

    write_csv(
        csv_path,
        summary_rows,
        fieldnames=[
            "scene",
            "scene_label",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "baseline_success",
            "residual_success",
            "baseline_raw_max_force",
            "residual_raw_max_force",
            "delta_raw_max_force",
            "improved_force",
            "outcome_category",
            "force_category",
            "baseline_final_depth",
            "residual_final_depth",
            "baseline_termination_reason",
            "residual_termination_reason",
        ],
    )

    scene_summary = {
        "episode_limit": int(args.episode_limit),
        "input_root": str(args.input_root.expanduser().resolve()),
        "scenes": {
            scene: {
                "scene_label": SCENE_LABELS[scene],
                **_scene_stats(rows),
            }
            for scene, rows in grouped.items()
        },
    }
    write_json(json_path, scene_summary)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(13.8, 10.8),
        constrained_layout=False,
    )

    for row_idx, scene in enumerate(SCENE_ORDER):
        _plot_scene(axes[row_idx, 0], axes[row_idx, 1], scene, grouped.get(scene, []))

    fig.suptitle(
        "Paired screening: first 20 episodes per scene\n"
        "Baseline vs residual policy peak contact force",
        fontsize=12.0,
        y=0.99,
        color=PALETTE["title"],
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.91, bottom=0.12, hspace=0.42, wspace=0.24)
    _figure_legend(fig)
    fig.text(
        0.5,
        0.03,
        "Filled marker = success; open marker = fail.  Scatter colors encode the four baseline/residual success combinations.",
        ha="center",
        va="center",
        fontsize=7.5,
        color=PALETTE["neutral"],
    )
    save_figure(fig, figure_stem)
    plt.close(fig)

    print(f"wrote: {csv_path}")
    print(f"wrote: {json_path}")
    print(f"wrote: {figure_stem.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
