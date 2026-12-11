from __future__ import annotations

import argparse
import csv
import json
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

SCENES = (
    ("circle", "Circle"),
    ("polygon_circle_logic_v1", "Polygon"),
    ("star_circle_logic_v1", "Star"),
)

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

DEFAULT_SCENE_ROOTS = {
    "circle": ROOT / "artifacts/v2_complete_v2_160_40_success_only_contact_rich_v1/circle/paired_screening_raw/circle/circle_calibrated_v1_paired_raw_40ep_seed9401_circle_policy",
    "polygon_circle_logic_v1": ROOT / "artifacts/v2_complete_v2_160_40_success_only_contact_rich_v1/polygon_circle_logic_v1/paired_screening_raw/polygon_circle_logic_v1/polygon_circle_logic_v1_paired_raw_40ep_seed9402_polygon_circle_logic_v1_policy",
    "star_circle_logic_v1": ROOT / "artifacts/v2_complete_v2_160_40_success_only_contact_rich_v1/star_circle_logic_v1/paired_screening_raw/star_circle_logic_v1/star_circle_logic_v1_paired_raw_40ep_seed9403_star_circle_logic_v1_policy",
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


def _read_scene_rows(scene: str, path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            enriched = dict(row)
            enriched["scene"] = scene
            rows.append(enriched)
    return rows


def _parse_scene_root_args(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in values:
        if "=" in item:
            scene, value = item.split("=", 1)
        elif ":" in item:
            scene, value = item.split(":", 1)
        else:
            raise ValueError(f"Invalid scene root specification {item!r}; expected scene=path.")
        scene = scene.strip()
        value = value.strip()
        if not scene or not value:
            raise ValueError(f"Invalid scene root specification {item!r}; both scene and path are required.")
        parsed[scene] = Path(value).expanduser()
    return parsed


def _group_by_family(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {family: {} for family in FAMILY_ORDER}
    for row in rows:
        family = str(row["trajectory_family"])
        scene = str(row["scene"])
        grouped.setdefault(family, {}).setdefault(scene, []).append(row)
    return grouped


def _as_force_values(rows: list[dict[str, Any]], key: str, *, trim_threshold: float | None) -> np.ndarray:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    if trim_threshold is None:
        return values
    return values[values <= trim_threshold]


def _plot_family_panel(
    ax: plt.Axes,
    *,
    family: str,
    family_rows: dict[str, list[dict[str, Any]]],
    force_key: str,
    trim_threshold: float | None,
    show_family_label: bool,
) -> dict[str, Any]:
    positions = np.arange(len(SCENES), dtype=float)
    width = 0.18
    stats: dict[str, Any] = {
        "family": family,
        "trim_threshold": trim_threshold,
        "scene_stats": {},
        "removed_counts": {},
    }

    for idx, (scene, _) in enumerate(SCENES):
        rows = family_rows.get(scene, [])
        baseline_rows = [row for row in rows if str(row.get("baseline_success", "")).strip().lower() == "true"]
        residual_rows = [row for row in rows if str(row.get("residual_success", "")).strip().lower() == "true"]

        baseline_all = np.asarray([float(row[f"baseline_{force_key}"]) for row in rows], dtype=float)
        residual_all = np.asarray([float(row[f"residual_{force_key}"]) for row in rows], dtype=float)
        baseline = _as_force_values([{**row, f"baseline_{force_key}": row[f"baseline_{force_key}"]} for row in rows], f"baseline_{force_key}", trim_threshold=trim_threshold)
        residual = _as_force_values([{**row, f"residual_{force_key}": row[f"residual_{force_key}"]} for row in rows], f"residual_{force_key}", trim_threshold=trim_threshold)

        stats["scene_stats"][scene] = {
            "episodes": len(rows),
            "baseline_mean": float(np.mean(baseline_all)) if baseline_all.size else None,
            "residual_mean": float(np.mean(residual_all)) if residual_all.size else None,
            "baseline_median": float(np.median(baseline_all)) if baseline_all.size else None,
            "residual_median": float(np.median(residual_all)) if residual_all.size else None,
            "baseline_success_count": int(sum(str(r.get("baseline_success", "")).strip().lower() == "true" for r in rows)),
            "residual_success_count": int(sum(str(r.get("residual_success", "")).strip().lower() == "true" for r in rows)),
            "baseline_plot_count": int(baseline.size),
            "residual_plot_count": int(residual.size),
        }
        stats["removed_counts"][scene] = {
            "baseline_removed": int(baseline_all.size - baseline.size),
            "residual_removed": int(residual_all.size - residual.size),
        }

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
            patch.set_alpha(0.20)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.0)

        rng = np.random.default_rng(13 + idx)
        if baseline.size:
            jitter = rng.uniform(-0.03, 0.03, size=baseline.size)
            ax.scatter(
                np.full(baseline.size, positions[idx] - width) + jitter,
                baseline,
                s=17.0,
                color=PALETTE["baseline"],
                alpha=0.45,
                zorder=3,
            )
        if residual.size:
            jitter = rng.uniform(-0.03, 0.03, size=residual.size)
            ax.scatter(
                np.full(residual.size, positions[idx] + width) + jitter,
                residual,
                s=17.0,
                color=PALETTE["residual"],
                alpha=0.45,
                zorder=3,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([label for _, label in SCENES])
    if show_family_label:
        ax.text(-0.10, 1.02, FAMILY_LABELS[family], transform=ax.transAxes, fontsize=9.3, fontweight="bold", ha="left", va="bottom")
    ax.grid(True, axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    return stats


def _render_figure(
    *,
    output_prefix: Path,
    scene_rows: dict[str, list[dict[str, Any]]],
    trim_threshold: float | None,
    force_key: str,
) -> list[dict[str, Any]]:
    grouped = _group_by_family([row for rows in scene_rows.values() for row in rows])
    fig, axes = plt.subplots(len(FAMILY_ORDER), 1, figsize=(8.8, 13.6), sharex=True, constrained_layout=False)
    if len(FAMILY_ORDER) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.08, top=0.98, hspace=0.36)
    fig.text(0.04, 0.50, "Raw peak force (N)", rotation=90, va="center", ha="center", fontsize=9.5)

    all_stats: list[dict[str, Any]] = []
    for idx, family in enumerate(FAMILY_ORDER):
        ax = axes[idx]
        stats = _plot_family_panel(
            ax,
            family=family,
            family_rows=grouped.get(family, {}),
            force_key=force_key,
            trim_threshold=trim_threshold,
            show_family_label=True,
        )
        all_stats.append(stats)
        if idx == 0:
            handles = [
                plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["baseline"], markeredgecolor=PALETTE["baseline"], markersize=5.5, label="Baseline"),
                plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["residual"], markeredgecolor=PALETTE["residual"], markersize=5.5, label="Residual"),
            ]
            ax.legend(handles=handles, loc="upper right")

    _write_figure(fig, output_prefix)
    plt.close(fig)
    return all_stats


def _write_figure(fig: plt.Figure, prefix: Path, *, dpi: int = 600) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot family-wise force distributions for three scenes.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/v2_complete_v2_160_40_success_only_contact_rich_v1/family_force_familywise_v1")
    parser.add_argument(
        "--scene-root",
        action="append",
        default=[],
        help="Override a scene raw root using scene=path. Repeat for each scene you want to override.",
    )
    parser.add_argument(
        "--trim-threshold",
        type=float,
        default=1000.0,
        help="Remove force values above this threshold in the trimmed version. Set to a non-positive value to disable trimming.",
    )
    args = parser.parse_args(argv)

    _apply_style()

    scene_roots = dict(DEFAULT_SCENE_ROOTS)
    scene_roots.update(_parse_scene_root_args(args.scene_root))
    trim_threshold = args.trim_threshold if args.trim_threshold and args.trim_threshold > 0 else None

    scene_rows: dict[str, list[dict[str, Any]]] = {}
    for scene, _ in SCENES:
        raw_root = scene_roots[scene]
        if not raw_root.exists():
            raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
        csv_path = raw_root / "screening_index.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing screening_index.csv: {csv_path}")
        scene_rows[scene] = _read_scene_rows(scene, csv_path)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    full_stats = _render_figure(
        output_prefix=output_dir / "force_family_all",
        scene_rows=scene_rows,
        trim_threshold=None,
        force_key="raw_max_force",
    )
    trimmed_stats = _render_figure(
        output_prefix=output_dir / "force_family_trimmed",
        scene_rows=scene_rows,
        trim_threshold=trim_threshold,
        force_key="raw_max_force",
    )

    summary_rows: list[dict[str, Any]] = []
    for family_full, family_trim in zip(full_stats, trimmed_stats, strict=True):
        for scene, label in SCENES:
            row_full = family_full["scene_stats"][scene]
            row_trim = family_trim["scene_stats"][scene]
            removed = family_trim["removed_counts"][scene]
            summary_rows.append(
                {
                    "family": family_full["family"],
                    "scene": scene,
                    "scene_label": label,
                    "episodes": row_full["episodes"],
                    "baseline_success_count": row_full["baseline_success_count"],
                    "residual_success_count": row_full["residual_success_count"],
                    "baseline_mean_full": row_full["baseline_mean"],
                    "residual_mean_full": row_full["residual_mean"],
                    "baseline_median_full": row_full["baseline_median"],
                    "residual_median_full": row_full["residual_median"],
                    "baseline_mean_trimmed": row_trim["baseline_mean"],
                    "residual_mean_trimmed": row_trim["residual_mean"],
                    "baseline_median_trimmed": row_trim["baseline_median"],
                    "residual_median_trimmed": row_trim["residual_median"],
                    "baseline_removed": removed["baseline_removed"],
                    "residual_removed": removed["residual_removed"],
                }
            )

    _write_json(
        output_dir / "force_family_summary.json",
        {
            "scene_roots": {key: str(value) for key, value in scene_roots.items()},
            "trim_threshold": trim_threshold,
            "force_key": "raw_max_force",
            "figure_outputs": {
                "force_family_all": "force_family_all",
                "force_family_trimmed": "force_family_trimmed",
            },
            "full_stats": full_stats,
            "trimmed_stats": trimmed_stats,
        },
    )
    _write_csv(
        output_dir / "force_family_summary.csv",
        summary_rows,
        fieldnames=[
            "family",
            "scene",
            "scene_label",
            "episodes",
            "baseline_success_count",
            "residual_success_count",
            "baseline_mean_full",
            "residual_mean_full",
            "baseline_median_full",
            "residual_median_full",
            "baseline_mean_trimmed",
            "residual_mean_trimmed",
            "baseline_median_trimmed",
            "residual_median_trimmed",
            "baseline_removed",
            "residual_removed",
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
