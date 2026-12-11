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

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stiffness_copilot_mujoco.evaluation.force_metrics import (  # noqa: E402
    ForceMetricThresholds,
    compute_force_metrics,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402


PALETTE = {
    "baseline": "#777777",
    "baseline_light": "#D3D3D3",
    "residual": "#1F5AA6",
    "residual_light": "#C8D9F0",
    "success": "#2B6CB0",
    "failure": "#E6E6E6",
    "dark_text": "#2A2A2A",
    "grid": "#E8E8E8",
}

SCENES = (
    ("circle", "Circle", 17),
    ("polygon_circle_logic_v1", "Polygon", None),
    ("star_circle_logic_v1", "Star", None),
)

DEFAULT_RAW_ROOTS = {
    "circle": ROOT
    / "artifacts/v2_complete/circle/paired_screening_raw/circle/circle_calibrated_v1_paired_raw_20ep_seed7201_circle_policy",
    "polygon_circle_logic_v1": ROOT
    / "artifacts/v2_complete/polygon/paired_screening_raw/polygon_circle_logic_v1/polygon_circle_logic_v1_paired_raw_20ep_seed7202_polygon_policy",
    "star_circle_logic_v1": ROOT
    / "artifacts/v2_complete/star/paired_screening_raw/star_circle_logic_v1/star_circle_logic_v1_paired_raw_20ep_seed7203_star_policy",
}

SUCCESS_DEPTH_THRESHOLD = 0.95 * RolloutConfig().insert_depth


def _apply_style() -> None:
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
        }
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, set):
        return sorted(_json_ready(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_ready(value) for key, value in row.items()})


def _completion_time_seconds(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        depth = row.get("depth")
        time_value = row.get("time")
        if depth is None or time_value is None:
            continue
        if float(depth) >= SUCCESS_DEPTH_THRESHOLD:
            return float(time_value)
    return None


@dataclass(frozen=True)
class EpisodeRecord:
    scene: str
    scene_label: str
    episode_id: int
    episode_spec_id: str
    episode_dir: Path
    baseline_manifest: dict[str, Any]
    residual_manifest: dict[str, Any]
    baseline_trace: list[dict[str, Any]]
    residual_trace: list[dict[str, Any]]
    baseline_trace_path: Path
    residual_trace_path: Path


def _load_episode_records(raw_root: Path) -> list[EpisodeRecord]:
    manifests = sorted(raw_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {raw_root}")

    records: list[EpisodeRecord] = []
    for manifest_path in manifests:
        manifest = _read_json(manifest_path)
        episode_dir = Path(manifest["episode_dir"])
        records.append(
            EpisodeRecord(
                scene=str(manifest["scenario_scene"]),
                scene_label=str(manifest["scenario_scene"]),
                episode_id=int(manifest["episode_id"]),
                episode_spec_id=str(manifest["episode_spec_id"]),
                episode_dir=episode_dir,
                baseline_manifest=dict(manifest["baseline"]),
                residual_manifest=dict(manifest["residual"]),
                baseline_trace=_read_jsonl(episode_dir / "baseline_trace.jsonl"),
                residual_trace=_read_jsonl(episode_dir / "residual_trace.jsonl"),
                baseline_trace_path=episode_dir / "baseline_trace.jsonl",
                residual_trace_path=episode_dir / "residual_trace.jsonl",
            )
        )
    return records


def _force_trace(rows: list[dict[str, Any]]) -> tuple[list[float], list[bool]]:
    forces = [float(row.get("normal_force", 0.0)) for row in rows]
    contacts = [bool(row.get("contact_state", row.get("in_contact", False))) for row in rows]
    return forces, contacts


def _scene_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_force = np.asarray([float(row["baseline_filtered_peak_force"]) for row in rows], dtype=float)
    residual_force = np.asarray([float(row["residual_filtered_peak_force"]) for row in rows], dtype=float)
    baseline_time = np.asarray([float(row["baseline_completion_time_s"]) for row in rows if row.get("baseline_completion_time_s") is not None], dtype=float)
    residual_time = np.asarray([float(row["residual_completion_time_s"]) for row in rows if row.get("residual_completion_time_s") is not None], dtype=float)
    return {
        "episodes": int(len(rows)),
        "baseline_success_rate": float(np.mean([bool(row["baseline_success"]) for row in rows])) if rows else 0.0,
        "residual_success_rate": float(np.mean([bool(row["residual_success"]) for row in rows])) if rows else 0.0,
        "baseline_raw_max_force_mean": float(np.mean([float(row["baseline_raw_max_force"]) for row in rows])) if rows else 0.0,
        "residual_raw_max_force_mean": float(np.mean([float(row["residual_raw_max_force"]) for row in rows])) if rows else 0.0,
        "baseline_filtered_peak_force_mean": float(np.mean(baseline_force)) if baseline_force.size else 0.0,
        "residual_filtered_peak_force_mean": float(np.mean(residual_force)) if residual_force.size else 0.0,
        "baseline_completion_time_s_mean": float(np.mean(baseline_time)) if baseline_time.size else None,
        "residual_completion_time_s_mean": float(np.mean(residual_time)) if residual_time.size else None,
        "baseline_completion_time_s_count": int(baseline_time.size),
        "residual_completion_time_s_count": int(residual_time.size),
    }


def _episode_metrics(record: EpisodeRecord, thresholds: ForceMetricThresholds) -> dict[str, Any]:
    baseline_forces, baseline_contact = _force_trace(record.baseline_trace)
    residual_forces, residual_contact = _force_trace(record.residual_trace)
    baseline_metrics = compute_force_metrics(baseline_forces, contact_mask=baseline_contact, thresholds=thresholds)
    residual_metrics = compute_force_metrics(residual_forces, contact_mask=residual_contact, thresholds=thresholds)

    baseline_success = bool(record.baseline_manifest.get("depth_reached", False))
    residual_success = bool(record.residual_manifest.get("depth_reached", False))
    baseline_completion_time_s = _completion_time_seconds(record.baseline_trace) if baseline_success else None
    residual_completion_time_s = _completion_time_seconds(record.residual_trace) if residual_success else None

    return {
        "scene": record.scene,
        "episode_id": record.episode_id,
        "episode_spec_id": record.episode_spec_id,
        "baseline_success": baseline_success,
        "residual_success": residual_success,
        "baseline_low_force_success": bool(record.baseline_manifest.get("low_force_success", False)),
        "residual_low_force_success": bool(record.residual_manifest.get("low_force_success", False)),
        "baseline_raw_max_force": float(baseline_metrics["raw_max_force"] or 0.0),
        "residual_raw_max_force": float(residual_metrics["raw_max_force"] or 0.0),
        "baseline_filtered_peak_force": float(baseline_metrics["filtered_max_force_short_window"] or 0.0),
        "residual_filtered_peak_force": float(residual_metrics["filtered_max_force_short_window"] or 0.0),
        "baseline_completion_time_s": baseline_completion_time_s,
        "residual_completion_time_s": residual_completion_time_s,
        "baseline_trace_rows": len(record.baseline_trace),
        "residual_trace_rows": len(record.residual_trace),
        "baseline_trace_path": str(record.baseline_trace_path),
        "residual_trace_path": str(record.residual_trace_path),
        "baseline_catastrophic": bool(baseline_metrics["raw_max_force"] is not None and float(baseline_metrics["raw_max_force"]) >= thresholds.catastrophic_force_threshold),
        "residual_catastrophic": bool(residual_metrics["raw_max_force"] is not None and float(residual_metrics["raw_max_force"]) >= thresholds.catastrophic_force_threshold),
    }


def _paired_scatter(
    ax: plt.Axes,
    x: float,
    baseline_values: np.ndarray,
    residual_values: np.ndarray,
    *,
    baseline_color: str,
    residual_color: str,
    line_color: str,
    width: float = 0.18,
    point_size: float = 16.0,
    alpha: float = 0.58,
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)
    pair_count = min(baseline_values.size, residual_values.size)
    for idx in range(pair_count):
        ax.plot(
            [x - width, x + width],
            [baseline_values[idx], residual_values[idx]],
            color=line_color,
            alpha=0.18,
            linewidth=0.8,
            zorder=1,
        )

    if baseline_values.size:
        jitter = rng.uniform(-0.03, 0.03, size=baseline_values.size)
        ax.scatter(
            np.full(baseline_values.size, x - width) + jitter,
            baseline_values,
            s=point_size,
            color=baseline_color,
            alpha=alpha,
            zorder=3,
        )
    if residual_values.size:
        jitter = rng.uniform(-0.03, 0.03, size=residual_values.size)
        ax.scatter(
            np.full(residual_values.size, x + width) + jitter,
            residual_values,
            s=point_size,
            color=residual_color,
            alpha=alpha,
            zorder=3,
        )

    box = ax.boxplot(
        [baseline_values, residual_values],
        positions=[x - width, x + width],
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=PALETTE["dark_text"], linewidth=1.05),
        whiskerprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
        capprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
    )
    for patch, color in zip(box["boxes"], [baseline_color, residual_color], strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.18)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.0)


def _plot_box_strip_panel(
    ax: plt.Axes,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
    *,
    metric_key: str,
    ylabel: str,
    title: str | None = None,
    success_only: bool = False,
) -> None:
    positions = np.arange(len(scene_order), dtype=float)
    width = 0.18
    for idx, scene in enumerate(scene_order):
        rows = scene_rows.get(scene, [])
        if success_only:
            baseline = np.asarray(
                [float(row[f"baseline_{metric_key}"]) for row in rows if bool(row["baseline_success"])],
                dtype=float,
            )
            residual = np.asarray(
                [float(row[f"residual_{metric_key}"]) for row in rows if bool(row["residual_success"])],
                dtype=float,
            )
        else:
            baseline = np.asarray([float(row[f"baseline_{metric_key}"]) for row in rows], dtype=float)
            residual = np.asarray([float(row[f"residual_{metric_key}"]) for row in rows], dtype=float)

        box = ax.boxplot(
            [baseline, residual],
            positions=[positions[idx] - width, positions[idx] + width],
            widths=0.18,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=PALETTE["dark_text"], linewidth=1.05),
            whiskerprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
            capprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
        )
        for patch, color in zip(box["boxes"], [PALETTE["baseline"], PALETTE["residual"]], strict=False):
            patch.set_facecolor(color)
            patch.set_alpha(0.22)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.0)

        rng = np.random.default_rng(idx + 11)
        if baseline.size:
            jitter = rng.uniform(-0.03, 0.03, size=baseline.size)
            ax.scatter(
                np.full(baseline.size, positions[idx] - width) + jitter,
                baseline,
                s=17.0,
                color=PALETTE["baseline"],
                alpha=0.42,
                zorder=3,
            )
        if residual.size:
            jitter = rng.uniform(-0.03, 0.03, size=residual.size)
            ax.scatter(
                np.full(residual.size, positions[idx] + width) + jitter,
                residual,
                s=17.0,
                color=PALETTE["residual"],
                alpha=0.42,
                zorder=3,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([scene_labels[scene] for scene in scene_order])
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(values))
    if values.size == 1:
        return mean, 0.0
    sem = float(np.std(values, ddof=1) / np.sqrt(values.size))
    return mean, 1.96 * sem


def _plot_success_panel(
    ax: plt.Axes,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
    *,
    title: str | None = None,
) -> None:
    positions = np.arange(len(scene_order), dtype=float)
    bar_w = 0.28
    for idx, scene in enumerate(scene_order):
        rows = scene_rows.get(scene, [])
        for offset, label, success_key, color, light in (
            (-bar_w, "Baseline", "baseline_success", PALETTE["baseline"], PALETTE["baseline_light"]),
            (bar_w, "Residual", "residual_success", PALETTE["residual"], PALETTE["residual_light"]),
        ):
            values = np.asarray([bool(row[success_key]) for row in rows], dtype=float)
            total = float(values.size)
            success_count = float(np.sum(values))
            failure_count = total - success_count
            x = positions[idx] + offset
            ax.bar(x, failure_count / total if total else 0.0, width=0.23, color=light, edgecolor=color, linewidth=1.0, zorder=2)
            ax.bar(
                x,
                success_count / total if total else 0.0,
                bottom=failure_count / total if total else 0.0,
                width=0.23,
                color=color,
                alpha=0.84,
                edgecolor=color,
                linewidth=1.0,
                zorder=3,
            )
            ax.text(
                x,
                1.03,
                f"{int(success_count)}/{int(total)}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=PALETTE["dark_text"],
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([scene_labels[scene] for scene in scene_order])
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Success rate")
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_time_panel(
    ax: plt.Axes,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
    *,
    title: str | None = None,
) -> None:
    positions = np.arange(len(scene_order), dtype=float)
    width = 0.18
    for idx, scene in enumerate(scene_order):
        rows = scene_rows.get(scene, [])
        baseline = np.asarray([float(row["baseline_completion_time_s"]) for row in rows if row.get("baseline_completion_time_s") is not None], dtype=float)
        residual = np.asarray([float(row["residual_completion_time_s"]) for row in rows if row.get("residual_completion_time_s") is not None], dtype=float)
        base_mean, base_ci = _mean_ci(baseline)
        resid_mean, resid_ci = _mean_ci(residual)
        ax.errorbar(
            positions[idx] - width,
            base_mean,
            yerr=base_ci,
            fmt="o",
            color=PALETTE["baseline"],
            ecolor=PALETTE["baseline"],
            elinewidth=1.0,
            capsize=3.0,
            markersize=5.0,
            alpha=0.95,
            zorder=3,
        )
        ax.errorbar(
            positions[idx] + width,
            resid_mean,
            yerr=resid_ci,
            fmt="o",
            color=PALETTE["residual"],
            ecolor=PALETTE["residual"],
            elinewidth=1.0,
            capsize=3.0,
            markersize=5.0,
            alpha=0.95,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([scene_labels[scene] for scene in scene_order])
    ax.set_ylabel("Completion time (s)")
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _compute_scene_rows(records: list[EpisodeRecord], thresholds: ForceMetricThresholds, exclude_episode_ids: dict[str, set[int]]) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    episode_rows: list[dict[str, Any]] = []
    scene_rows: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.episode_id in exclude_episode_ids.get(record.scene, set()):
            continue
        episode_row = _episode_metrics(record, thresholds)
        episode_rows.append(episode_row)
        scene_rows.setdefault(record.scene, []).append(episode_row)
    scene_summary = {scene: _scene_summary(rows) for scene, rows in scene_rows.items()}
    return episode_rows, scene_rows, scene_summary


def _save_figure(fig: plt.Figure, prefix: Path, *, dpi: int = 600) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")


def _render_force_figure(
    output_prefix: Path,
    *,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
    success_only: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.93)
    _plot_box_strip_panel(
        ax,
        scene_rows,
        scene_order,
        scene_labels,
        metric_key="filtered_peak_force",
        ylabel="Peak force (N)",
        title=None,
        success_only=success_only,
    )
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["baseline"], markeredgecolor=PALETTE["baseline"], markersize=5.5, label="Baseline"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["residual"], markeredgecolor=PALETTE["residual"], markersize=5.5, label="Residual"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    _save_figure(fig, output_prefix)
    plt.close(fig)


def _render_success_figure(
    output_prefix: Path,
    *,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.93)
    _plot_success_panel(ax, scene_rows, scene_order, scene_labels, title=None)
    legend_handles = [
        plt.Line2D([0], [0], color=PALETTE["baseline"], lw=6, label="Baseline"),
        plt.Line2D([0], [0], color=PALETTE["residual"], lw=6, label="Residual"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    _save_figure(fig, output_prefix)
    plt.close(fig)


def _render_time_figure(
    output_prefix: Path,
    *,
    scene_rows: dict[str, list[dict[str, Any]]],
    scene_order: list[str],
    scene_labels: dict[str, str],
) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.93)
    _plot_time_panel(ax, scene_rows, scene_order, scene_labels, title=None)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["baseline"], markeredgecolor=PALETTE["baseline"], markersize=5.5, label="Baseline"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["residual"], markeredgecolor=PALETTE["residual"], markersize=5.5, label="Residual"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    _save_figure(fig, output_prefix)
    plt.close(fig)


def _parse_scene_root_args(scene_root_args: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in scene_root_args:
        if "=" not in item:
            raise ValueError(f"Invalid --scene-root value {item!r}; expected scene=path.")
        scene, path = item.split("=", 1)
        scene = scene.strip()
        if not scene:
            raise ValueError(f"Invalid --scene-root value {item!r}; scene name is empty.")
        parsed[scene] = Path(path.strip()).expanduser()
    return parsed


def _parse_exclude_args(exclude_args: list[str]) -> dict[str, set[int]]:
    parsed: dict[str, set[int]] = {}
    for item in exclude_args:
        if "=" in item:
            scene, value = item.split("=", 1)
        elif ":" in item:
            scene, value = item.split(":", 1)
        else:
            raise ValueError(f"Invalid --exclude-episode-id value {item!r}; expected scene=episode_id.")
        scene = scene.strip()
        if not scene:
            raise ValueError(f"Invalid --exclude-episode-id value {item!r}; scene name is empty.")
        parsed.setdefault(scene, set()).add(int(value.strip()))
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a publication figure comparing three paired-screening scenes.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/v2_complete/scene_comparison_three_scenes_split")
    parser.add_argument(
        "--scene-root",
        action="append",
        default=[],
        help="Override a scene raw root using scene=path. Repeat for each scene you want to override.",
    )
    parser.add_argument(
        "--exclude-episode-id",
        action="append",
        default=[],
        help="Exclude one episode using scene=episode_id. Repeat as needed.",
    )
    parser.add_argument(
        "--no-default-circle17-exclusion",
        action="store_true",
        help="Do not exclude circle episode 17 by default.",
    )
    parser.add_argument("--no-figure", action="store_true", help="Compute summaries only.")
    args = parser.parse_args(argv)

    _apply_style()

    thresholds = ForceMetricThresholds()
    scene_roots = dict(DEFAULT_RAW_ROOTS)
    scene_roots.update(_parse_scene_root_args(args.scene_root))
    exclude_episode_ids = {} if args.no_default_circle17_exclusion else {"circle": {17}}
    for scene, ids in _parse_exclude_args(args.exclude_episode_id).items():
        exclude_episode_ids.setdefault(scene, set()).update(ids)

    all_records: list[EpisodeRecord] = []
    for scene, _, _ in SCENES:
        raw_root = scene_roots[scene]
        if not raw_root.exists():
            raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
        all_records.extend(_load_episode_records(raw_root))

    episode_rows, scene_rows, scene_summary = _compute_scene_rows(all_records, thresholds, exclude_episode_ids)

    # Provide a compact summary table for traceability.
    summary_rows: list[dict[str, Any]] = []
    for scene, label, _ in SCENES:
        rows = scene_rows.get(scene, [])
        summary_rows.append(
            {
                "scene": scene,
                "scene_label": label,
                "episodes": len(rows),
                "baseline_success_rate": scene_summary.get(scene, {}).get("baseline_success_rate", 0.0),
                "residual_success_rate": scene_summary.get(scene, {}).get("residual_success_rate", 0.0),
                "baseline_peak_force_mean": scene_summary.get(scene, {}).get("baseline_filtered_peak_force_mean", 0.0),
                "residual_peak_force_mean": scene_summary.get(scene, {}).get("residual_filtered_peak_force_mean", 0.0),
                "baseline_completion_time_s_mean": scene_summary.get(scene, {}).get("baseline_completion_time_s_mean"),
                "residual_completion_time_s_mean": scene_summary.get(scene, {}).get("residual_completion_time_s_mean"),
            }
        )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_dir / "figure_summary.json",
        {
            "description": "Three-scene paired screening figure",
            "excluded_episode_ids": {key: sorted(value) for key, value in exclude_episode_ids.items()},
            "scene_roots": {key: str(value) for key, value in scene_roots.items()},
            "figure_outputs": {
                "a_peak_force_all": "a_peak_force_all",
                "a_peak_force_success_only": "a_peak_force_success_only",
                "b_success_rate": "b_success_rate",
                "c_completion_time": "c_completion_time",
            },
            "thresholds": {
                "catastrophic_force_threshold": thresholds.catastrophic_force_threshold,
                "low_force_success_threshold": thresholds.low_force_success_threshold,
                "short_window_steps": thresholds.short_window_steps,
                "long_window_steps": thresholds.long_window_steps,
                "success_depth_threshold": SUCCESS_DEPTH_THRESHOLD,
            },
            "scene_summary": scene_summary,
        },
    )
    _write_csv(
        output_dir / "episode_metrics.csv",
        episode_rows,
        fieldnames=[
            "scene",
            "episode_id",
            "episode_spec_id",
            "baseline_success",
            "residual_success",
            "baseline_low_force_success",
            "residual_low_force_success",
            "baseline_raw_max_force",
            "residual_raw_max_force",
            "baseline_filtered_peak_force",
            "residual_filtered_peak_force",
            "baseline_completion_time_s",
            "residual_completion_time_s",
            "baseline_trace_rows",
            "residual_trace_rows",
            "baseline_trace_path",
            "residual_trace_path",
            "baseline_catastrophic",
            "residual_catastrophic",
        ],
    )
    _write_csv(
        output_dir / "scene_summary.csv",
        summary_rows,
        fieldnames=[
            "scene",
            "scene_label",
            "episodes",
            "baseline_success_rate",
            "residual_success_rate",
            "baseline_peak_force_mean",
            "residual_peak_force_mean",
            "baseline_completion_time_s_mean",
            "residual_completion_time_s_mean",
        ],
    )

    if args.no_figure:
        return 0

    scene_order = [scene for scene, _, _ in SCENES]
    scene_labels = {scene: label for scene, label, _ in SCENES}

    _render_force_figure(
        output_dir / "a_peak_force_all",
        scene_rows=scene_rows,
        scene_order=scene_order,
        scene_labels=scene_labels,
        success_only=False,
    )
    _render_force_figure(
        output_dir / "a_peak_force_success_only",
        scene_rows=scene_rows,
        scene_order=scene_order,
        scene_labels=scene_labels,
        success_only=True,
    )
    _render_success_figure(
        output_dir / "b_success_rate",
        scene_rows=scene_rows,
        scene_order=scene_order,
        scene_labels=scene_labels,
    )
    _render_time_figure(
        output_dir / "c_completion_time",
        scene_rows=scene_rows,
        scene_order=scene_order,
        scene_labels=scene_labels,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
