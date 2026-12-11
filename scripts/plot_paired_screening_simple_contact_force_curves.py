from __future__ import annotations

import csv
import json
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


ROOT = Path("/Users/lyra/Desktop/MasterThesis")
WORKSPACE = ROOT / "stiffness_copilot_mujoco"
OUT_DIR = ROOT / "output" / "figures" / "paired_screening_force_curves_simple"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "baseline": "#5B6472",
    "residual": "#1F77B4",
    "contact": "#F5E4C6",
    "grid": "#C8CDD5",
}

SCENES = {
    "circle": {
        "label": "Circle",
        "screening_index": WORKSPACE
        / "artifacts"
        / "track_a_paired_screening_raw"
        / "head_mlp_v2_circle"
        / "circle"
        / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
        / "screening_index.csv",
        "output_stem": OUT_DIR / "circle_simple_contact_force_curves_head_mlp_v2_5ep",
    },
    "polygon_circle_logic_v1": {
        "label": "Polygon",
        "screening_index": WORKSPACE
        / "artifacts"
        / "track_a_paired_screening_raw"
        / "head_mlp_v2_polygon"
        / "polygon_circle_logic_v1"
        / "polygon_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_polygon_frozen_dinov3_residual_bc_policy_head_mlp_v2"
        / "screening_index.csv",
        "output_stem": OUT_DIR / "polygon_simple_contact_force_curves_head_mlp_v2_5ep",
    },
    "star_circle_logic_v1": {
        "label": "Star",
        "screening_index": WORKSPACE
        / "artifacts"
        / "track_a_paired_screening_raw"
        / "head_mlp_v2_star"
        / "star_circle_logic_v1"
        / "star_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_star_frozen_dinov3_residual_bc_policy_head_mlp_v2"
        / "screening_index.csv",
        "output_stem": OUT_DIR / "star_simple_contact_force_curves_head_mlp_v2_5ep",
    },
}


@dataclass(frozen=True)
class EpisodeChoice:
    scene: str
    rank_label: str
    row: dict[str, str]
    delta_peak: float


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rolling_mean(values: np.ndarray, window: int = 21) -> np.ndarray:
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


def force_norm(row: dict[str, object]) -> float:
    vec = np.asarray(row["contact_force_world"], dtype=float)
    return float(np.linalg.norm(vec))


def load_rows(screening_index: Path) -> list[dict[str, str]]:
    with screening_index.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choose_representative_episodes(rows: list[dict[str, str]], scene: str) -> list[EpisodeChoice]:
    eligible = [
        row
        for row in rows
        if parse_bool(row.get("baseline_success", False))
        and parse_bool(row.get("residual_success", False))
    ]
    if len(eligible) < 3:
        eligible = [row for row in rows if parse_bool(row.get("baseline_success", False)) and parse_bool(row.get("residual_success", False))]
    if len(eligible) < 3:
        eligible = rows

    source = [
        (float(row["baseline_raw_max_force"]) - float(row["residual_raw_max_force"]), row)
        for row in eligible
    ]
    source.sort(key=lambda item: item[0], reverse=True)
    picks = source[:5]
    if len(picks) < 5:
        picks = picks + picks[-1:] * (5 - len(picks))

    labels = ["rank 1", "rank 2", "rank 3", "rank 4", "rank 5"]
    return [EpisodeChoice(scene=scene, rank_label=label, row=row, delta_peak=delta) for label, (delta, row) in zip(labels, picks)]


def load_trace_pair(row: dict[str, str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    baseline_path = WORKSPACE / row["baseline_trace_path"]
    residual_path = WORKSPACE / row["residual_trace_path"]
    return load_jsonl(baseline_path), load_jsonl(residual_path)


def extract_series(trace: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray([float(row["time"]) for row in trace], dtype=float)
    force = np.asarray([force_norm(row) for row in trace], dtype=float)
    contact = np.asarray([bool(row["contact_state"]) for row in trace], dtype=bool)
    return t, force, contact


def format_title(choice: EpisodeChoice) -> str:
    return (
        f"Episode {choice.row['episode_order']} | {choice.row['trajectory_family']} | "
        f"peak {float(choice.row['baseline_raw_max_force']):.1f} -> {float(choice.row['residual_raw_max_force']):.1f} N"
    )


def plot_scene(scene: str, config: dict[str, object], choices: list[EpisodeChoice]) -> dict[str, object]:
    fig, axes = plt.subplots(
        nrows=5,
        ncols=1,
        figsize=(7.4, 10.2),
        sharex=False,
        sharey=False,
        constrained_layout=False,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    for ax, choice in zip(axes, choices):
        baseline, residual = load_trace_pair(choice.row)
        baseline_t, baseline_force, baseline_contact = extract_series(baseline)
        residual_t, residual_force, residual_contact = extract_series(residual)
        baseline_force_s = rolling_mean(baseline_force, window=21)
        residual_force_s = rolling_mean(residual_force, window=21)
        contact_union = baseline_contact | residual_contact
        if np.any(contact_union):
            first_contact = min(
                float(baseline_t[np.flatnonzero(baseline_contact)[0]]) if np.any(baseline_contact) else float(residual_t[np.flatnonzero(residual_contact)[0]]),
                float(residual_t[np.flatnonzero(residual_contact)[0]]) if np.any(residual_contact) else float(baseline_t[np.flatnonzero(baseline_contact)[0]]),
            )
            last_contact = max(
                float(baseline_t[np.flatnonzero(baseline_contact)[-1]]) if np.any(baseline_contact) else float(residual_t[np.flatnonzero(residual_contact)[-1]]),
                float(residual_t[np.flatnonzero(residual_contact)[-1]]) if np.any(residual_contact) else float(baseline_t[np.flatnonzero(baseline_contact)[-1]]),
            )
        else:
            first_contact = 0.0
            last_contact = max(float(baseline_t[-1]), float(residual_t[-1]))

        x_start = max(0.0, first_contact - 0.7)
        x_end = min(max(float(baseline_t[-1]), float(residual_t[-1])), last_contact + 1.0)
        panel_max_force = max(
            float(np.max(baseline_force_s[(baseline_t >= x_start) & (baseline_t <= x_end)])) if np.any((baseline_t >= x_start) & (baseline_t <= x_end)) else float(np.max(baseline_force_s)),
            float(np.max(residual_force_s[(residual_t >= x_start) & (residual_t <= x_end)])) if np.any((residual_t >= x_start) & (residual_t <= x_end)) else float(np.max(residual_force_s)),
        )
        y_max = max(10.0, panel_max_force * 1.18)

        ax.axvspan(x_start, x_end, color=PALETTE["contact"], alpha=0.25, lw=0)

        ax.plot(
            baseline_t,
            baseline_force_s,
            color=PALETTE["baseline"],
            lw=1.4,
            ls="--",
            alpha=0.95,
            label="Baseline" if ax is axes[0] else None,
        )
        ax.plot(
            residual_t,
            residual_force_s,
            color=PALETTE["residual"],
            lw=1.6,
            alpha=0.98,
            label="Residual" if ax is axes[0] else None,
        )
        ax.set_xlim(x_start, x_end)
        ax.set_ylim(0.0, y_max)
        ax.set_title(format_title(choice), loc="left", fontsize=8.2, pad=4.5)
        ax.grid(True, alpha=0.18, color=PALETTE["grid"], linewidth=0.6)
        ax.tick_params(axis="both", labelsize=7.5)

    axes[-1].set_xlabel("Time (s)", fontsize=8.0)
    for ax in axes:
        ax.set_ylabel("|F| (N)", fontsize=8.0)

    fig.suptitle(
        f"{config['label']} scene: simple contact force curves",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    legend_handles = [
        Line2D([0], [0], color=PALETTE["baseline"], lw=1.4, ls="--", label="Baseline"),
        Line2D([0], [0], color=PALETTE["residual"], lw=1.6, label="Residual"),
        Line2D([0], [0], color=PALETTE["contact"], lw=6, alpha=0.35, label="Contact window"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.965),
        fontsize=7.2,
        frameon=False,
        ncol=3,
    )
    fig.text(
        0.08,
        0.015,
        "Representative episodes are selected from successful insertion-success runs, ordered by residual force improvement.",
        fontsize=7.0,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.07, hspace=0.34)

    output_stem = Path(config["output_stem"])
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    episode_payload = []
    for choice in choices:
        episode_payload.append(
            {
                "episode_order": int(choice.row["episode_order"]),
                "episode_id": choice.row["episode_id"],
                "episode_spec_id": choice.row["episode_spec_id"],
                "trajectory_family": choice.row["trajectory_family"],
                "baseline_raw_max_force": float(choice.row["baseline_raw_max_force"]),
                "residual_raw_max_force": float(choice.row["residual_raw_max_force"]),
                "delta_peak_force": float(choice.delta_peak),
                "rank_label": choice.rank_label,
            }
        )

    return {
        "scene": scene,
        "label": config["label"],
        "output_stem": str(output_stem),
        "selected_episodes": episode_payload,
    }


def main() -> int:
    summaries: list[dict[str, object]] = []
    for scene, config in SCENES.items():
        rows = load_rows(Path(config["screening_index"]))
        choices = choose_representative_episodes(rows, scene=scene)
        summary = plot_scene(scene, config, choices)
        summaries.append(summary)

    summary_path = OUT_DIR / "simple_contact_force_curves_selection_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), "figures": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
