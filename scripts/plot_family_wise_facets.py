from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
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


PALETTE = {
    "baseline": "#777777",
    "baseline_light": "#D3D3D3",
    "residual": "#1F5AA6",
    "residual_light": "#C8D9F0",
    "dark_text": "#2A2A2A",
    "grid": "#E8E8E8",
}

SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
FAMILY_ORDER = (
    "arc_approach_insertion",
    "decaying_spiral_insertion",
    "diagonal_insertion",
    "direct_insertion",
    "lateral_sweep_insertion",
)
FAMILY_LABELS = {
    "arc_approach_insertion": "Arc\napproach",
    "decaying_spiral_insertion": "Decaying\nspiral",
    "diagonal_insertion": "Diagonal",
    "direct_insertion": "Direct",
    "lateral_sweep_insertion": "Lateral\nsweep",
}
DEFAULT_EPISODE_SPECS = {
    "circle": ROOT / "artifacts/v2_complete/circle/episode_specs.jsonl",
    "polygon_circle_logic_v1": ROOT / "artifacts/v2_complete/polygon/episode_specs.jsonl",
    "star_circle_logic_v1": ROOT / "artifacts/v2_complete/star/episode_specs.jsonl",
}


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
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, set):
        return sorted(_json_ready(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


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


def _parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _read_episode_metrics(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def _read_scene_episode_metrics(scene_paths: dict[str, Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scene, path in scene_paths.items():
        for row in _read_episode_metrics(path):
            enriched = dict(row)
            enriched["scene"] = scene
            rows.append(enriched)
    return rows


def _read_episode_specs(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            mapping[str(payload["episode_spec_id"])] = str(payload["trajectory_family"])
    return mapping


def _parse_scene_path_args(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in values:
        if "=" in item:
            scene, value = item.split("=", 1)
        elif ":" in item:
            scene, value = item.split(":", 1)
        else:
            raise ValueError(f"Invalid scene path specification {item!r}; expected scene=path.")
        scene = scene.strip()
        value = value.strip()
        if not scene or not value:
            raise ValueError(f"Invalid scene path specification {item!r}; both scene and path are required.")
        parsed[scene] = Path(value).expanduser()
    return parsed


def _parse_scene_csv_args(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in values:
        if "=" in item:
            scene, value = item.split("=", 1)
        elif ":" in item:
            scene, value = item.split(":", 1)
        else:
            raise ValueError(f"Invalid scene CSV specification {item!r}; expected scene=path.")
        scene = scene.strip()
        value = value.strip()
        if not scene or not value:
            raise ValueError(f"Invalid scene CSV specification {item!r}; both scene and path are required.")
        parsed[scene] = Path(value).expanduser()
    return parsed


def _parse_exclude_args(values: list[str]) -> dict[str, set[int]]:
    parsed: dict[str, set[int]] = {}
    for item in values:
        if "=" in item:
            scene, value = item.split("=", 1)
        elif ":" in item:
            scene, value = item.split(":", 1)
        else:
            raise ValueError(f"Invalid exclude specification {item!r}; expected scene=episode_id.")
        scene = scene.strip()
        if not scene:
            raise ValueError(f"Invalid exclude specification {item!r}; scene name is empty.")
        parsed.setdefault(scene, set()).add(int(value.strip()))
    return parsed


def _metric_column_key(metric_key: str) -> str:
    if metric_key in {"filtered_peak_force", "filtered_max_force_short_window"}:
        return "filtered_max_force_short_window"
    if metric_key in {"raw_max_force", "raw_max"}:
        return "raw_max_force"
    if metric_key == "filtered_max_force_long_window":
        return "filtered_max_force_long_window"
    return metric_key


def _resolve_metric_value(row: dict[str, Any], metric_key: str, side: str) -> float:
    suffix = _metric_column_key(metric_key)
    candidates = [f"{side}_{suffix}"]
    if suffix == "filtered_max_force_short_window":
        candidates = [
            f"{side}_filtered_max_force_short_window",
            f"{side}_filtered_peak_force",
        ]
    elif suffix == "filtered_max_force_long_window":
        candidates = [f"{side}_filtered_max_force_long_window"]
    for key in candidates:
        if key in row and str(row[key]).strip() != "":
            return float(row[key])
    raise KeyError(f"Could not resolve metric {metric_key!r} for side {side!r}; tried {candidates}.")


def _wilson_interval(successes: int, total: int, *, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _scene_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {scene: [] for scene in SCENE_ORDER}
    for row in rows:
        grouped.setdefault(str(row["scene"]), []).append(row)
    return {scene: grouped.get(scene, []) for scene in SCENE_ORDER if grouped.get(scene)}


def _enrich_with_families(
    rows: list[dict[str, Any]],
    *,
    episode_specs_by_scene: dict[str, Path],
) -> list[dict[str, Any]]:
    spec_cache: dict[Path, dict[str, str]] = {}
    enriched: list[dict[str, Any]] = []
    for row in rows:
        scene = str(row["scene"])
        episode_spec_id = str(row["episode_spec_id"])
        if scene not in episode_specs_by_scene:
            raise KeyError(f"Missing episode specs for scene {scene!r}.")
        spec_path = episode_specs_by_scene[scene]
        if spec_path not in spec_cache:
            spec_cache[spec_path] = _read_episode_specs(spec_path)
        family = spec_cache[spec_path].get(episode_spec_id)
        if family is None:
            raise KeyError(f"Episode spec id {episode_spec_id!r} not found in {spec_path}.")
        enriched_row = dict(row)
        enriched_row["trajectory_family"] = family
        enriched.append(enriched_row)
    return enriched


def _family_summary(rows: list[dict[str, Any]], *, metric_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {family: [] for family in FAMILY_ORDER}
    for row in rows:
        grouped.setdefault(str(row["trajectory_family"]), []).append(row)

    summaries: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        fam_rows = grouped.get(family, [])
        if not fam_rows:
            continue
        baseline_values = np.asarray([_resolve_metric_value(r, metric_key, "baseline") for r in fam_rows], dtype=float)
        residual_values = np.asarray([_resolve_metric_value(r, metric_key, "residual") for r in fam_rows], dtype=float)
        baseline_successes = int(sum(_parse_bool(r["baseline_success"]) for r in fam_rows))
        residual_successes = int(sum(_parse_bool(r["residual_success"]) for r in fam_rows))
        summaries.append(
            {
                "trajectory_family": family,
                "scene": str(fam_rows[0]["scene"]),
                "episodes": len(fam_rows),
                "baseline_success_rate": baseline_successes / len(fam_rows),
                "residual_success_rate": residual_successes / len(fam_rows),
                "baseline_success_ci_low": _wilson_interval(baseline_successes, len(fam_rows))[0],
                "baseline_success_ci_high": _wilson_interval(baseline_successes, len(fam_rows))[1],
                "residual_success_ci_low": _wilson_interval(residual_successes, len(fam_rows))[0],
                "residual_success_ci_high": _wilson_interval(residual_successes, len(fam_rows))[1],
                "baseline_peak_force_mean": float(np.mean(baseline_values)),
                "residual_peak_force_mean": float(np.mean(residual_values)),
                "baseline_peak_force_median": float(np.median(baseline_values)),
                "residual_peak_force_median": float(np.median(residual_values)),
            }
        )
    return summaries


def _plot_success_ax(ax: plt.Axes, rows: list[dict[str, Any]], scene_label: str, *, show_scene_label: bool) -> None:
    x = np.arange(len(FAMILY_ORDER), dtype=float)
    width = 0.18
    for idx, family in enumerate(FAMILY_ORDER):
        fam_rows = [r for r in rows if str(r["trajectory_family"]) == family]
        if not fam_rows:
            continue
        for offset, key, color, light in (
            (-width, "baseline_success", PALETTE["baseline"], PALETTE["baseline_light"]),
            (width, "residual_success", PALETTE["residual"], PALETTE["residual_light"]),
        ):
            values = np.asarray([_parse_bool(r[key]) for r in fam_rows], dtype=float)
            successes = int(values.sum())
            total = int(values.size)
            mean = successes / total if total else 0.0
            lo, hi = _wilson_interval(successes, total)
            yerr = np.asarray([[mean - lo], [hi - mean]], dtype=float)
            ax.errorbar(
                x[idx] + offset,
                mean,
                yerr=yerr,
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.0,
                capsize=3.0,
                markersize=4.8,
                alpha=0.95,
                zorder=3,
            )
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Success rate")
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER])
    if show_scene_label:
        ax.text(-0.18, 1.02, scene_label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_force_ax(ax: plt.Axes, rows: list[dict[str, Any]], scene_label: str, metric_key: str, *, show_scene_label: bool) -> None:
    x = np.arange(len(FAMILY_ORDER), dtype=float)
    width = 0.18
    for idx, family in enumerate(FAMILY_ORDER):
        fam_rows = [r for r in rows if str(r["trajectory_family"]) == family]
        if not fam_rows:
            continue
        baseline = np.asarray([_resolve_metric_value(r, metric_key, "baseline") for r in fam_rows], dtype=float)
        residual = np.asarray([_resolve_metric_value(r, metric_key, "residual") for r in fam_rows], dtype=float)
        box = ax.boxplot(
            [baseline, residual],
            positions=[x[idx] - width, x[idx] + width],
            widths=0.18,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=PALETTE["dark_text"], linewidth=1.05),
            whiskerprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
            capprops=dict(color=PALETTE["dark_text"], linewidth=0.85),
        )
        for patch, color in zip(box["boxes"], [PALETTE["baseline"], PALETTE["residual"]], strict=False):
            patch.set_facecolor(color)
            patch.set_alpha(0.20)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.0)
        rng = np.random.default_rng(11 + idx)
        if baseline.size:
            jitter = rng.uniform(-0.03, 0.03, size=baseline.size)
            ax.scatter(np.full(baseline.size, x[idx] - width) + jitter, baseline, s=16.0, color=PALETTE["baseline"], alpha=0.45, zorder=3)
        if residual.size:
            jitter = rng.uniform(-0.03, 0.03, size=residual.size)
            ax.scatter(np.full(residual.size, x[idx] + width) + jitter, residual, s=16.0, color=PALETTE["residual"], alpha=0.45, zorder=3)
    suffix = _metric_column_key(metric_key)
    ylabel = "Raw max force (N)" if suffix == "raw_max_force" else "Filtered peak force (N)"
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER])
    if show_scene_label:
        ax.text(-0.18, 1.02, scene_label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", ha="left", va="bottom")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _save_figure(fig: plt.Figure, prefix: Path, *, dpi: int = 600) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot family-wise faceted summaries across scenes.")
    parser.add_argument("--episode-metrics", type=Path, default=ROOT / "artifacts/v2_complete/scene_comparison_three_scenes_split/episode_metrics.csv")
    parser.add_argument(
        "--scene-episode-metrics",
        action="append",
        default=[],
        help="Provide scene=path entries for per-scene episode_metrics.csv; repeat for each scene. If omitted, use --episode-metrics.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/v2_complete/family_facet_summary")
    parser.add_argument(
        "--max-episode-id",
        type=int,
        default=None,
        help="Keep only episodes with episode_id <= this value before analysis.",
    )
    parser.add_argument(
        "--force-metric",
        choices=["filtered_peak_force", "filtered_max_force_short_window", "filtered_max_force_long_window", "raw_max_force"],
        default="filtered_max_force_short_window",
    )
    parser.add_argument(
        "--episode-specs",
        action="append",
        default=[],
        help="Provide scene=path entries for episode_specs.jsonl; repeat for each scene. If omitted, use default repository paths.",
    )
    parser.add_argument(
        "--exclude-episode-id",
        action="append",
        default=[],
        help="Exclude one episode using scene=episode_id. Repeat as needed.",
    )
    parser.add_argument("--no-figure", action="store_true", help="Compute summaries only.")
    args = parser.parse_args(argv)

    _apply_style()

    explicit_scene_metrics = _parse_scene_csv_args(args.scene_episode_metrics)
    if explicit_scene_metrics:
        episode_metrics = _read_scene_episode_metrics(explicit_scene_metrics)
    else:
        episode_metrics = _read_episode_metrics(args.episode_metrics)
    explicit_episode_specs = _parse_scene_path_args(args.episode_specs)
    episode_specs_by_scene = dict(DEFAULT_EPISODE_SPECS)
    episode_specs_by_scene.update(explicit_episode_specs)
    exclude_map = _parse_exclude_args(args.exclude_episode_id)
    if exclude_map:
        filtered: list[dict[str, Any]] = []
        for row in episode_metrics:
            scene = str(row["scene"])
            episode_id = int(row["episode_id"])
            if episode_id in exclude_map.get(scene, set()):
                continue
            filtered.append(row)
        episode_metrics = filtered

    if args.max_episode_id is not None:
        episode_metrics = [row for row in episode_metrics if int(row["episode_id"]) <= args.max_episode_id]

    episode_metrics = _enrich_with_families(episode_metrics, episode_specs_by_scene=episode_specs_by_scene)
    scene_groups = _scene_rows(episode_metrics)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for scene, rows in scene_groups.items():
        summaries.extend(_family_summary(rows, metric_key=args.force_metric))

    _write_json(
        output_dir / "figure_summary.json",
        {
            "episode_metrics": str(args.episode_metrics) if not explicit_scene_metrics else None,
            "scene_episode_metrics": {scene: str(path) for scene, path in explicit_scene_metrics.items()},
            "force_metric": args.force_metric,
            "episode_specs": {scene: str(path) for scene, path in episode_specs_by_scene.items()},
            "excluded_episode_ids": {key: sorted(value) for key, value in exclude_map.items()},
            "scene_count": len(scene_groups),
            "family_summaries": summaries,
        },
    )
    _write_csv(
        output_dir / "family_summary.csv",
        summaries,
        fieldnames=[
            "scene",
            "trajectory_family",
            "episodes",
            "baseline_success_rate",
            "residual_success_rate",
            "baseline_success_ci_low",
            "baseline_success_ci_high",
            "residual_success_ci_low",
            "residual_success_ci_high",
            "baseline_peak_force_mean",
            "residual_peak_force_mean",
            "baseline_peak_force_median",
            "residual_peak_force_median",
        ],
    )

    if args.no_figure:
        return 0

    fig, axes = plt.subplots(
        len(SCENE_ORDER),
        2,
        figsize=(13.2, 9.2),
        sharex="col",
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.10, top=0.95, wspace=0.24, hspace=0.28)

    for row_idx, scene in enumerate(SCENE_ORDER):
        rows = scene_groups.get(scene, [])
        if not rows:
            continue
        _plot_success_ax(axes[row_idx, 0], rows, SCENE_LABELS[scene], show_scene_label=True)
        _plot_force_ax(axes[row_idx, 1], rows, SCENE_LABELS[scene], args.force_metric, show_scene_label=False)

    axes[0, 0].set_title("Success rate", loc="left", fontsize=10.0, fontweight="bold")
    axes[0, 1].set_title("Peak force", loc="left", fontsize=10.0, fontweight="bold")
    axes[0, 1].legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["baseline"], markeredgecolor=PALETTE["baseline"], markersize=5.5, label="Baseline"),
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["residual"], markeredgecolor=PALETTE["residual"], markersize=5.5, label="Residual"),
        ],
        loc="upper right",
        borderaxespad=0.2,
    )

    _save_figure(fig, output_dir / "family_wise_facets")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
