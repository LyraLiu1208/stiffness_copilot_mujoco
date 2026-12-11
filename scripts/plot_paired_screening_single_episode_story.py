from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

MPLCONFIGDIR = Path("/private/tmp/matplotlib-cache")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPLCONFIGDIR)
XDG_CACHE_HOME = Path("/private/tmp/.cache")
XDG_CACHE_HOME.mkdir(parents=True, exist_ok=True)
os.environ["XDG_CACHE_HOME"] = str(XDG_CACHE_HOME)

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


ROOT = Path("/Users/lyra/Desktop/MasterThesis")
WORKSPACE = ROOT / "stiffness_copilot_mujoco"
OUT_DIR = ROOT / "output" / "figures" / "paired_screening_episode_story"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "baseline": "#4B5563",
    "residual": "#1F77B4",
    "accent": "#D95F02",
    "accent_soft": "#FCE8CF",
    "contact": "#F7D7A1",
    "contact_soft": "#FDF4E3",
    "grid": "#6B7280",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.6,
        "grid.color": PALETTE["grid"],
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    }
)


@dataclass(frozen=True)
class EpisodePaths:
    episode_dir: Path
    baseline_trace: Path
    residual_trace: Path
    residual_summary: Path
    screening_index: Path


DEFAULT_EPISODE_PATHS = EpisodePaths(
    episode_dir=WORKSPACE
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes"
    / "000011_4e2de19b4bc2ac35",
    baseline_trace=WORKSPACE
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes"
    / "000011_4e2de19b4bc2ac35"
    / "baseline_trace.jsonl",
    residual_trace=WORKSPACE
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes"
    / "000011_4e2de19b4bc2ac35"
    / "residual_trace.jsonl",
    residual_summary=WORKSPACE
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes"
    / "000011_4e2de19b4bc2ac35"
    / "residual_summary.json",
    screening_index=WORKSPACE
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "screening_index.csv",
)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rolling_mean(values: np.ndarray, window: int = 31) -> np.ndarray:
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


def mat_diag_mean(row: dict[str, object]) -> float:
    matrix = np.asarray(row["stiffness_matrix_command"], dtype=float)
    diag = np.diag(matrix)
    return float(np.mean(diag[:2]))


def force_norm(row: dict[str, object]) -> float:
    vec = np.asarray(row["contact_force_world"], dtype=float)
    return float(np.linalg.norm(vec))


def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    segments: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            segments.append((start, idx - 1))
            start = None
    if start is not None:
        segments.append((start, len(mask) - 1))
    return segments


def first_and_last_contact(contact_mask: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(contact_mask)
    if idx.size == 0:
        raise ValueError("Episode has no contact steps.")
    return int(idx[0]), int(idx[-1])


def key_event_indices(force: np.ndarray, contact_mask: np.ndarray) -> dict[str, int]:
    first_contact, last_contact = first_and_last_contact(contact_mask)
    return {
        "first_contact": first_contact,
        "peak_force": int(np.argmax(force)),
        "last_contact": last_contact,
        "final": len(force) - 1,
    }


def format_metric(value: float, unit: str = "", digits: int = 1) -> str:
    suffix = f" {unit}" if unit else ""
    return f"{value:.{digits}f}{suffix}"


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.08,
        1.02,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def load_episode_metadata(paths: EpisodePaths) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], dict[str, object]]:
    with paths.screening_index.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = [row for row in rows if row["episode_dir"] == str(paths.episode_dir.relative_to(WORKSPACE))]
    if not selected:
        selected = [row for row in rows if Path(row["episode_dir"]).resolve() == paths.episode_dir.resolve()]
    if not selected:
        raise ValueError(f"Could not find episode metadata for {paths.episode_dir}.")

    baseline = load_jsonl(paths.baseline_trace)
    residual = load_jsonl(paths.residual_trace)
    summary = json.loads(paths.residual_summary.read_text())
    return baseline, residual, summary, selected[0]


def compute_metrics(baseline: list[dict[str, object]], residual: list[dict[str, object]]) -> dict[str, float]:
    baseline_force = np.asarray([force_norm(row) for row in baseline], dtype=float)
    residual_force = np.asarray([force_norm(row) for row in residual], dtype=float)
    baseline_k = np.asarray([mat_diag_mean(row) for row in baseline], dtype=float)
    residual_k = np.asarray([mat_diag_mean(row) for row in residual], dtype=float)
    contact_mask_b = np.asarray([bool(row["contact_state"]) for row in baseline], dtype=bool)
    contact_mask_r = np.asarray([bool(row["contact_state"]) for row in residual], dtype=bool)
    b_first, b_last = first_and_last_contact(contact_mask_b)
    r_first, r_last = first_and_last_contact(contact_mask_r)
    dt = float(residual[1]["time"]) - float(residual[0]["time"])
    b_impulse = float(np.trapezoid(baseline_force[b_first : b_last + 1], dx=dt))
    r_impulse = float(np.trapezoid(residual_force[r_first : r_last + 1], dx=dt))
    return {
        "baseline_peak_force": float(np.max(baseline_force)),
        "residual_peak_force": float(np.max(residual_force)),
        "baseline_contact_impulse": b_impulse,
        "residual_contact_impulse": r_impulse,
        "baseline_contact_mean_force": float(np.mean(baseline_force[b_first : b_last + 1])),
        "residual_contact_mean_force": float(np.mean(residual_force[r_first : r_last + 1])),
        "baseline_k_span": float(np.max(baseline_k) - np.min(baseline_k)),
        "residual_k_span": float(np.max(residual_k) - np.min(residual_k)),
        "baseline_k_contact_mean": float(np.mean(baseline_k[b_first : b_last + 1])),
        "residual_k_contact_mean": float(np.mean(residual_k[r_first : r_last + 1])),
        "baseline_contact_steps": float(b_last - b_first + 1),
        "residual_contact_steps": float(r_last - r_first + 1),
        "residual_k_first_contact": float(residual_k[r_first]),
        "residual_k_last_contact": float(residual_k[r_last]),
        "residual_k_peak_drop": float(np.min(residual_k[r_first : r_last + 1]) - residual_k[r_first]),
    }


def draw_story_figure(
    baseline: list[dict[str, object]],
    residual: list[dict[str, object]],
    summary: dict[str, object],
    meta: dict[str, object],
    metrics: dict[str, float],
    output_basename: Path,
) -> None:
    baseline_t = np.asarray([float(row["time"]) for row in baseline], dtype=float)
    residual_t = np.asarray([float(row["time"]) for row in residual], dtype=float)
    baseline_force = np.asarray([force_norm(row) for row in baseline], dtype=float)
    residual_force = np.asarray([force_norm(row) for row in residual], dtype=float)
    baseline_k = np.asarray([mat_diag_mean(row) for row in baseline], dtype=float)
    residual_k = np.asarray([mat_diag_mean(row) for row in residual], dtype=float)
    d_k = residual_k - baseline_k[0]
    d_k_base = baseline_k - baseline_k[0]
    b_contact = np.asarray([bool(row["contact_state"]) for row in baseline], dtype=bool)
    r_contact = np.asarray([bool(row["contact_state"]) for row in residual], dtype=bool)
    b_first, b_last = first_and_last_contact(b_contact)
    r_first, r_last = first_and_last_contact(r_contact)
    events = key_event_indices(residual_force, r_contact)

    residual_force_smooth = rolling_mean(residual_force, window=31)
    baseline_force_smooth = rolling_mean(baseline_force, window=31)

    phase_segments = contiguous_segments(np.asarray([str(row["phase"]) == "insert" for row in residual], dtype=bool))
    phase_color = PALETTE["contact_soft"]

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.32)
    left = gs[:, 0].subgridspec(2, 1, hspace=0.06, height_ratios=[1.0, 1.0])
    ax_k = fig.add_subplot(left[0])
    ax_f = fig.add_subplot(left[1], sharex=ax_k)
    ax_phase = fig.add_subplot(gs[0, 1])
    ax_box = fig.add_subplot(gs[1, 1])
    ax_box.set_axis_off()

    # Shared phase shading on time-series panels
    for start, stop in phase_segments:
        ax_k.axvspan(residual_t[start], residual_t[stop], color=phase_color, alpha=0.55, lw=0)
        ax_f.axvspan(residual_t[start], residual_t[stop], color=phase_color, alpha=0.55, lw=0)

    contact_segments = contiguous_segments(r_contact)
    for start, stop in contact_segments:
        ax_k.axvspan(residual_t[start], residual_t[stop], color=PALETTE["contact"], alpha=0.16, lw=0)
        ax_f.axvspan(residual_t[start], residual_t[stop], color=PALETTE["contact"], alpha=0.16, lw=0)

    # Stiffness deviation panel
    ax_k.plot(baseline_t, d_k_base, color=PALETTE["baseline"], lw=1.1, ls="--", alpha=0.95, label="Baseline")
    ax_k.plot(residual_t, d_k, color=PALETTE["residual"], lw=1.5, label="Residual")
    ax_k.axhline(0.0, color=PALETTE["baseline"], lw=0.9, alpha=0.8)
    ax_k.scatter(
        [residual_t[events["first_contact"]], residual_t[events["peak_force"]], residual_t[events["last_contact"]]],
        [d_k[events["first_contact"]], d_k[events["peak_force"]], d_k[events["last_contact"]]],
        s=28,
        color=PALETTE["accent"],
        edgecolor="white",
        linewidth=0.6,
        zorder=6,
    )
    ax_k.annotate(
        "first contact",
        xy=(residual_t[events["first_contact"]], d_k[events["first_contact"]]),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=7,
        color=PALETTE["accent"],
        arrowprops=dict(arrowstyle="-", lw=0.8, color=PALETTE["accent"]),
    )
    ax_k.annotate(
        "force peak",
        xy=(residual_t[events["peak_force"]], d_k[events["peak_force"]]),
        xytext=(10, -18),
        textcoords="offset points",
        fontsize=7,
        color=PALETTE["accent"],
        arrowprops=dict(arrowstyle="-", lw=0.8, color=PALETTE["accent"]),
    )
    ax_k.annotate(
        "last contact",
        xy=(residual_t[events["last_contact"]], d_k[events["last_contact"]]),
        xytext=(-54, 10),
        textcoords="offset points",
        fontsize=7,
        color=PALETTE["accent"],
        arrowprops=dict(arrowstyle="-", lw=0.8, color=PALETTE["accent"]),
    )
    ax_k.set_ylabel("dK (N/m)\nrelative to baseline")
    ax_k.set_xlim(residual_t[0], residual_t[-1])
    k_min = float(np.min(d_k)) - 4.0
    k_max = float(np.max(d_k_base)) + 4.0
    ax_k.set_ylim(k_min, k_max)
    ax_k.set_yticks([round(v, 0) for v in np.linspace(math.floor(k_min / 10) * 10, math.ceil(k_max / 10) * 10, 4)])
    ax_k.tick_params(labelbottom=False)
    add_panel_label(ax_k, "a")
    ax_k.text(
        0.02,
        0.05,
        "Baseline is fixed.\nResidual actively relaxes lateral stiffness during contact.",
        transform=ax_k.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=PALETTE["baseline"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
    )

    # Contact force panel
    ax_f.plot(baseline_t, baseline_force_smooth, color=PALETTE["baseline"], lw=1.1, ls="--", alpha=0.9, label="Baseline")
    ax_f.plot(residual_t, residual_force_smooth, color=PALETTE["residual"], lw=1.5, label="Residual")
    ax_f.plot(residual_t, residual_force, color=PALETTE["residual"], lw=0.55, alpha=0.15)
    ax_f.set_ylabel("|F| (N)")
    ax_f.set_xlabel("Time (s)")
    ax_f.set_xlim(residual_t[0], residual_t[-1])
    y_max = max(float(np.max(baseline_force)), float(np.max(residual_force)))
    ax_f.set_ylim(-1.0, max(10.0, y_max * 1.15))
    ax_f.scatter(
        [residual_t[events["first_contact"]], residual_t[events["peak_force"]], residual_t[events["last_contact"]]],
        [residual_force[events["first_contact"]], residual_force[events["peak_force"]], residual_force[events["last_contact"]]],
        s=28,
        color=PALETTE["accent"],
        edgecolor="white",
        linewidth=0.6,
        zorder=6,
    )
    ax_f.text(
        0.02,
        0.95,
        "Force envelope (smoothed)\nRaw residual trace shown faintly",
        transform=ax_f.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
    )
    add_panel_label(ax_f, "b")

    zoom = inset_axes(ax_f, width="37%", height="48%", loc="upper right", borderpad=0.9)
    zoom.plot(baseline_t, baseline_force, color=PALETTE["baseline"], lw=0.95, alpha=0.85)
    zoom.plot(residual_t, residual_force, color=PALETTE["residual"], lw=1.05, alpha=0.95)
    zoom.set_xlim(residual_t[r_first] - 0.3, residual_t[r_first] + 0.9)
    zoom.set_ylim(0, max(float(np.max(baseline_force[r_first : r_first + 500])), float(np.max(residual_force[r_first : r_first + 500]))) * 1.08)
    zoom.set_xticks([])
    zoom.set_yticks([])
    zoom.set_facecolor("white")
    for spine in zoom.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#9CA3AF")
    zoom.text(0.05, 0.95, "contact zoom", transform=zoom.transAxes, ha="left", va="top", fontsize=6.5, color=PALETTE["baseline"])

    # Phase-plane panel
    ax_phase.plot(np.zeros_like(baseline_force), baseline_force, color=PALETTE["baseline"], lw=1.1, alpha=0.9, label="Baseline")
    sample_idx = np.arange(0, len(residual_t), 120)
    ax_phase.plot(d_k, residual_force, color=PALETTE["residual"], lw=1.0, alpha=0.78, label="Residual")
    ax_phase.scatter(
        d_k[sample_idx],
        residual_force[sample_idx],
        c=np.linspace(0, 1, sample_idx.size),
        cmap="Blues",
        s=14,
        edgecolor="white",
        linewidth=0.25,
        zorder=4,
    )
    ax_phase.scatter(
        [d_k[events["first_contact"]], d_k[events["peak_force"]], d_k[events["last_contact"]]],
        [residual_force[events["first_contact"]], residual_force[events["peak_force"]], residual_force[events["last_contact"]]],
        s=34,
        color=PALETTE["accent"],
        edgecolor="white",
        linewidth=0.6,
        zorder=6,
    )
    ax_phase.axvline(0.0, color=PALETTE["baseline"], lw=0.9, ls="--", alpha=0.8)
    ax_phase.set_xlabel("dK (N/m)")
    ax_phase.set_ylabel("|F| (N)")
    ax_phase.set_xlim(min(-60, float(np.min(d_k)) - 5), 8)
    ax_phase.set_ylim(-1.0, max(10.0, y_max * 1.15))
    ax_phase.text(
        0.03,
        0.95,
        "Residual path: stiffness relaxes while force drops",
        transform=ax_phase.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
    )
    add_panel_label(ax_phase, "c")
    legend_handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.3, ls="--", label="Baseline"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.5, label="Residual"),
        Line2D([0], [0], color=PALETTE["accent"], marker="o", lw=0, label="Key events", markersize=5),
    ]
    ax_phase.legend(handles=legend_handles, loc="lower right", fontsize=6.8, frameon=False, handlelength=2.2)

    # Metrics box
    ax_box.set_xlim(0, 1)
    ax_box.set_ylim(0, 1)
    add_panel_label(ax_box, "d")
    ax_box.text(0.02, 0.98, "Selected episode summary", ha="left", va="top", fontsize=9.2, fontweight="bold")
    ax_box.text(
        0.02,
        0.90,
        "Residual reduces force impulse while relaxing stiffness during contact.",
        ha="left",
        va="top",
        fontsize=6.9,
        color=PALETTE["baseline"],
    )

    ax_box.text(0.03, 0.80, "metric", ha="left", va="center", fontsize=6.6, color=PALETTE["baseline"], fontweight="bold")
    ax_box.text(0.66, 0.80, "baseline", ha="right", va="center", fontsize=6.6, color=PALETTE["baseline"], fontweight="bold")
    ax_box.text(0.91, 0.80, "residual", ha="right", va="center", fontsize=6.6, color=PALETTE["residual"], fontweight="bold")

    table_rows = [
        ("Peak |F| [N]", metrics["baseline_peak_force"], metrics["residual_peak_force"]),
        ("Contact impulse [N*s]", metrics["baseline_contact_impulse"], metrics["residual_contact_impulse"]),
        ("dK span [N/m]", metrics["baseline_k_span"], metrics["residual_k_span"]),
        ("dK at first contact [N/m]", 0.0, metrics["residual_k_first_contact"] - baseline_k[0]),
        ("dK at end contact [N/m]", 0.0, metrics["residual_k_last_contact"] - baseline_k[0]),
    ]
    row_y = [0.72, 0.60, 0.48, 0.36, 0.24]
    for y, (label, base_val, resid_val) in zip(row_y, table_rows):
        ax_box.text(0.03, y, label, ha="left", va="center", fontsize=7.1, color=PALETTE["baseline"])
        ax_box.text(0.66, y, format_metric(base_val, digits=1), ha="right", va="center", fontsize=7.4, color=PALETTE["baseline"], fontweight="bold")
        ax_box.text(0.91, y, format_metric(resid_val, digits=1), ha="right", va="center", fontsize=7.4, color=PALETTE["residual"], fontweight="bold")

    ax_box.text(0.03, 0.12, "Outcome", ha="left", va="center", fontsize=7.1, color=PALETTE["baseline"])
    ax_box.text(0.66, 0.12, str(summary.get("baseline_success", True)), ha="right", va="center", fontsize=7.4, color=PALETTE["baseline"], fontweight="bold")
    ax_box.text(0.91, 0.12, str(summary.get("residual_success", True)), ha="right", va="center", fontsize=7.4, color=PALETTE["residual"], fontweight="bold")

    ax_box.text(
        0.03,
        0.03,
        f"Baseline fixed at {baseline_k[0]:.0f} N/m; residual remains bounded and shifts stiffness by {metrics['residual_k_span']:.1f} N/m.",
        ha="left",
        va="bottom",
        fontsize=6.7,
        color=PALETTE["baseline"],
    )

    fig.suptitle(
        "Single-episode evidence: residual policy turns fixed impedance into a phase-adaptive stiffness profile",
        y=0.99,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.08)

    fig.savefig(output_basename.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_basename.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_basename.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_basename.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    baseline, residual, summary, meta = load_episode_metadata(DEFAULT_EPISODE_PATHS)
    metrics = compute_metrics(baseline, residual)

    output_basename = OUT_DIR / "paired_screening_single_episode_story_head_mlp_v2_circle_episode11"
    draw_story_figure(
        baseline=baseline,
        residual=residual,
        summary=summary,
        meta=meta,
        metrics=metrics,
        output_basename=output_basename,
    )

    print(json.dumps({"output_base": str(output_basename), "metrics": metrics, "episode_order": meta.get("episode_order"), "episode_id": meta.get("episode_id"), "trajectory_family": meta.get("trajectory_family")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
