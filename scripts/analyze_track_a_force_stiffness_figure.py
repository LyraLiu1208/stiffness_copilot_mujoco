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
    "teal": "#42949E",
    "red_strong": "#B64342",
    "gold": "#D49A00",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
}

SCENE_ORDER = ("circle", "polygon", "star")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon": "Polygon",
    "star": "Star",
}
SCENE_COLORS = {
    "circle": PALETTE["blue_main"],
    "polygon": PALETTE["teal"],
    "star": PALETTE["red_strong"],
}

SCENE_DATASETS = {
    "circle": ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc_residual_first_v1"
    / "circle_calibrated_v1_open_loop_80ep_seed9903_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
    / "eligible_residual_bc.npz",
    "polygon": ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc_residual_first_v1"
    / "polygon_circle_logic_v1_open_loop_80ep_seed9904_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
    / "eligible_residual_bc.npz",
    "star": ROOT
    / "artifacts"
    / "datasets"
    / "residual_bc_residual_first_v1"
    / "star_circle_logic_v1_open_loop_80ep_seed9905_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
    / "eligible_residual_bc.npz",
}


@dataclass(frozen=True)
class SceneData:
    scene: str
    path: Path
    arrays: dict[str, np.ndarray]
    metadata: dict[str, object]
    episode_ids: np.ndarray
    episode_indices: dict[int, np.ndarray]
    force_norm: np.ndarray
    label_strength: np.ndarray
    valid_sector_count: np.ndarray
    contact_ratio: np.ndarray
    contact_mask: np.ndarray
    episode_rows: list[dict[str, float]]
    representative_episode_id: int


def _apply_publication_style() -> None:
    plt_rc = mpl.rcParams
    plt_rc["font.family"] = "sans-serif"
    plt_rc["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt_rc["svg.fonttype"] = "none"
    plt_rc["pdf.fonttype"] = 42
    plt_rc["font.size"] = 8
    plt_rc["axes.spines.right"] = False
    plt_rc["axes.spines.top"] = False
    plt_rc["axes.linewidth"] = 0.9
    plt_rc["legend.frameon"] = False
    plt_rc["figure.dpi"] = 150
    plt_rc["savefig.dpi"] = 300


def _episode_groups(episode_ids: np.ndarray) -> dict[int, np.ndarray]:
    groups: dict[int, np.ndarray] = {}
    for episode_id in np.unique(episode_ids):
        groups[int(episode_id)] = np.flatnonzero(episode_ids == episode_id)
    return groups


def _mean_eigenvalue(stiffness_matrix: np.ndarray) -> np.ndarray:
    eigvals = np.linalg.eigvalsh(stiffness_matrix)
    return np.mean(eigvals, axis=1)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _validate_scene_arrays(arrays: dict[str, np.ndarray], metadata: dict[str, object]) -> None:
    required = (
        "contact_force_world",
        "contact_state",
        "episode_id",
        "label_neighbor_contact_ratio",
        "label_valid_sector_count",
        "stiffness_matrix_target",
        "timestamp",
    )
    missing = [key for key in required if key not in arrays]
    if missing:
        raise ValueError(f"Scene dataset is missing required keys: {missing}.")

    length = int(np.asarray(arrays["episode_id"]).shape[0])
    if length == 0:
        raise ValueError("Scene dataset must contain at least one sample.")
    for key in required:
        value = np.asarray(arrays[key])
        if value.shape[0] != length:
            raise ValueError(f"{key} length {value.shape[0]} does not match episode_id length {length}.")
        if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"{key} contains non-finite values.")

    if np.asarray(arrays["contact_force_world"]).ndim != 2 or np.asarray(arrays["contact_force_world"]).shape[1] != 3:
        raise ValueError("contact_force_world must have shape [N, 3].")
    if np.asarray(arrays["contact_state"]).ndim != 2:
        raise ValueError("contact_state must be two-dimensional.")
    stiffness = np.asarray(arrays["stiffness_matrix_target"], dtype=float)
    if stiffness.ndim != 3 or stiffness.shape[1:] != (3, 3):
        raise ValueError("stiffness_matrix_target must have shape [N, 3, 3].")
    if metadata and "num_samples" in metadata and int(metadata["num_samples"]) != length:
        raise ValueError("metadata num_samples does not match array length.")


def _load_scene(scene: str, path: Path) -> SceneData:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    _validate_scene_arrays(arrays, metadata)

    episode_ids = np.asarray(arrays["episode_id"], dtype=int)
    episode_indices = _episode_groups(episode_ids)
    contact_mask = np.asarray(arrays["contact_state"], dtype=float)[:, 0] > 0.5
    force_norm = np.linalg.norm(np.asarray(arrays["contact_force_world"], dtype=float), axis=1)
    label_matrix_key = "physical_stiffness_matrix_target" if "physical_stiffness_matrix_target" in arrays else "stiffness_matrix_target"
    label_strength = _mean_eigenvalue(np.asarray(arrays[label_matrix_key], dtype=float))
    valid_sector_count = np.asarray(arrays["label_valid_sector_count"], dtype=float)
    contact_ratio = np.asarray(arrays["label_neighbor_contact_ratio"], dtype=float)

    episode_rows: list[dict[str, float]] = []
    for episode_id, idx in episode_indices.items():
        episode_contact = contact_mask[idx]
        force = force_norm[idx]
        label = label_strength[idx]
        sectors = valid_sector_count[idx]
        ratios = contact_ratio[idx]
        contact_idx = idx[episode_contact]
        if contact_idx.size == 0:
            contact_idx = idx
        episode_rows.append(
            {
                "episode_id": float(episode_id),
                "max_force": float(np.max(force)),
                "mean_force_contact": float(np.mean(force[episode_contact])) if np.any(episode_contact) else float(np.mean(force)),
                "mean_label_strength_contact": float(np.mean(label[episode_contact])) if np.any(episode_contact) else float(np.mean(label)),
                "median_label_strength_contact": float(np.median(label[episode_contact])) if np.any(episode_contact) else float(np.median(label)),
                "mean_valid_sector_count_contact": float(np.mean(sectors[episode_contact])) if np.any(episode_contact) else float(np.mean(sectors)),
                "median_valid_sector_count_contact": float(np.median(sectors[episode_contact])) if np.any(episode_contact) else float(np.median(sectors)),
                "mean_neighbor_contact_ratio_contact": float(np.mean(ratios[episode_contact])) if np.any(episode_contact) else float(np.mean(ratios)),
                "contact_fraction": float(np.mean(episode_contact)),
                "contact_start_step": float(idx[np.flatnonzero(episode_contact)[0]]) if np.any(episode_contact) else float("nan"),
                "contact_count": float(np.sum(episode_contact)),
            }
        )

    max_forces = np.array([row["max_force"] for row in episode_rows], dtype=float)
    median_force = float(np.median(max_forces))
    representative_episode_id = min(
        episode_rows,
        key=lambda row: abs(row["max_force"] - median_force),
    )["episode_id"]

    return SceneData(
        scene=scene,
        path=path,
        arrays=arrays,
        metadata=metadata,
        episode_ids=episode_ids,
        episode_indices=episode_indices,
        force_norm=force_norm,
        label_strength=label_strength,
        valid_sector_count=valid_sector_count,
        contact_ratio=contact_ratio,
        contact_mask=contact_mask,
        episode_rows=episode_rows,
        representative_episode_id=int(representative_episode_id),
    )


def _select_rep_episode(data: SceneData) -> tuple[int, np.ndarray]:
    episode_id = data.representative_episode_id
    idx = data.episode_indices[episode_id]
    return episode_id, idx


def _save_figure(fig: mpl.figure.Figure, output_stem: Path) -> None:
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def _plot_episode_panel(ax, data: SceneData, *, title: str) -> dict[str, float]:
    episode_id, idx = _select_rep_episode(data)
    t = np.asarray(data.arrays["timestamp"], dtype=float)[idx]
    t = t - t[0]
    force = data.force_norm[idx]
    label = data.label_strength[idx]
    sectors = data.valid_sector_count[idx] / 8.0
    contact = data.contact_mask[idx]

    contact_idx = np.flatnonzero(contact)
    contact_start = float(t[contact_idx[0]]) if contact_idx.size else None
    contact_stop = float(t[contact_idx[-1]]) if contact_idx.size else None
    if contact_start is not None and contact_stop is not None:
        ax.axvspan(contact_start, contact_stop, color=PALETTE["neutral_light"], alpha=0.25, zorder=0)

    force_line = ax.plot(t, force, color=PALETTE["neutral_dark"], lw=1.6, label="normal force")[0]
    ax.set_ylabel("Force (N)")
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.18)

    label_ax = ax.twinx()
    label_line = label_ax.plot(t, label, color=PALETTE["gold"], lw=1.8, label="mean stiffness eigenvalue")[0]
    sector_line = label_ax.plot(t, sectors, color=PALETTE["neutral_mid"], lw=1.2, ls="--", label="valid sectors / 8")[0]
    label_ax.set_ylim(0.0, 1.02)
    label_ax.set_ylabel("")
    label_ax.tick_params(axis="y", labelsize=7)

    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
    ax.text(
        0.02,
        0.96,
        f"episode {episode_id}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=PALETTE["neutral_black"],
    )
    ax.text(
        0.02,
        0.87,
        f"max force {np.max(force):.1f} N",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color=PALETTE["neutral_black"],
    )
    ax.text(
        0.02,
        0.78,
        f"mean label {np.mean(label):.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color=PALETTE["neutral_black"],
    )
    if contact_start is not None:
        ax.text(
            0.02,
            0.69,
            f"contact onset {contact_start:.2f}s",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            color=PALETTE["neutral_black"],
        )

    return {
        "episode_id": float(episode_id),
        "max_force": float(np.max(force)),
        "mean_force": float(np.mean(force)),
        "mean_label": float(np.mean(label)),
        "mean_valid_sector_count": float(np.mean(data.valid_sector_count[idx])),
        "contact_fraction": float(np.mean(contact)),
        "contact_start_time": float(contact_start) if contact_start is not None else float("nan"),
        "contact_stop_time": float(contact_stop) if contact_stop is not None else float("nan"),
    }


def build_figure(scenes: dict[str, SceneData], output_dir: Path) -> dict[str, object]:
    _apply_publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.8, 9.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.65], hspace=0.34)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.28)
    bottom = outer[1].subgridspec(1, 3, wspace=0.28)

    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    ax_c = fig.add_subplot(bottom[0, 0])
    ax_d = fig.add_subplot(bottom[0, 1])
    ax_e = fig.add_subplot(bottom[0, 2])

    panel_stats: dict[str, object] = {"scenes": {}}

    # Panel a: episode-level relationship between force and stiffness label.
    all_episode_forces = []
    all_episode_labels = []
    for scene in SCENE_ORDER:
        data = scenes[scene]
        episode_force = np.array([row["max_force"] for row in data.episode_rows], dtype=float)
        episode_label = np.array([row["mean_label_strength_contact"] for row in data.episode_rows], dtype=float)
        all_episode_forces.append(episode_force)
        all_episode_labels.append(episode_label)
        r = _pearson(episode_force, episode_label)
        ax_a.scatter(
            episode_force,
            episode_label,
            s=30,
            color=SCENE_COLORS[scene],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.5,
            label=f"{SCENE_LABELS[scene]} (r={r:.2f})" if np.isfinite(r) else SCENE_LABELS[scene],
        )
    all_episode_forces_flat = np.concatenate(all_episode_forces)
    all_episode_labels_flat = np.concatenate(all_episode_labels)
    ax_a.set_xlabel("Episode max normal force (N)")
    ax_a.set_ylabel("Mean stiffness label eigenvalue")
    ax_a.set_title("a  Episode summary: force vs. computed stiffness label", loc="left", fontsize=9.2, fontweight="bold")
    ax_a.grid(True, alpha=0.18)
    ax_a.legend(loc="lower right", fontsize=7.1, handletextpad=0.35, borderpad=0.2)
    ax_a.set_ylim(0.0, min(1.02, max(1.0, float(np.nanmax(all_episode_labels_flat)) * 1.05)))
    ax_a.text(
        0.02,
        0.96,
        "Each point is one episode; label uses the contact-window mean.",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        color=PALETTE["neutral_black"],
    )

    # Panel b: label-calculation support signal.
    for scene in SCENE_ORDER:
        data = scenes[scene]
        episode_force = np.array([row["max_force"] for row in data.episode_rows], dtype=float)
        episode_sectors = np.array([row["median_valid_sector_count_contact"] for row in data.episode_rows], dtype=float)
        r = _pearson(episode_force, episode_sectors)
        ax_b.scatter(
            episode_force,
            episode_sectors,
            s=28,
            color=SCENE_COLORS[scene],
            alpha=0.82,
            edgecolor="white",
            linewidth=0.5,
            label=f"{SCENE_LABELS[scene]} (r={r:.2f})" if np.isfinite(r) else SCENE_LABELS[scene],
        )
    ax_b.axhline(2.0, color=PALETTE["neutral_mid"], lw=1.0, ls="--")
    ax_b.text(
        0.02,
        0.96,
        "Normalization gate",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        color=PALETTE["neutral_black"],
    )
    ax_b.text(
        0.02,
        0.88,
        "valid sectors >= 2",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        color=PALETTE["neutral_black"],
    )
    ax_b.set_xlabel("Episode max normal force (N)")
    ax_b.set_ylabel("Median valid sectors in contact")
    ax_b.set_ylim(-0.2, 8.2)
    ax_b.set_yticks(range(0, 9, 2))
    ax_b.set_title("b  Label support: force vs. sector coverage", loc="left", fontsize=9.2, fontweight="bold")
    ax_b.grid(True, alpha=0.18)
    ax_b.legend(loc="lower right", fontsize=7.1, handletextpad=0.35, borderpad=0.2)

    # Panels c-e: representative episode traces.
    scene_panels = [(ax_c, "circle"), (ax_d, "polygon"), (ax_e, "star")]
    rep_stats = {}
    for ax, scene in scene_panels:
        rep_stats[scene] = _plot_episode_panel(
            ax,
            scenes[scene],
            title=f"{SCENE_LABELS[scene]} representative episode",
        )

    panel_stats["scenes"] = {}
    for scene in SCENE_ORDER:
        data = scenes[scene]
        episode_force = np.array([row["max_force"] for row in data.episode_rows], dtype=float)
        episode_label = np.array([row["mean_label_strength_contact"] for row in data.episode_rows], dtype=float)
        episode_sectors = np.array([row["median_valid_sector_count_contact"] for row in data.episode_rows], dtype=float)
        panel_stats["scenes"][scene] = {
            "episode_count": int(len(data.episode_rows)),
            "sample_count": int(data.force_norm.size),
            "contact_fraction": float(np.mean(data.contact_mask)),
            "max_force_median": float(np.median(episode_force)),
            "max_force_mean": float(np.mean(episode_force)),
            "label_strength_median": float(np.median(episode_label)),
            "label_strength_mean": float(np.mean(episode_label)),
            "valid_sectors_median": float(np.median(episode_sectors)),
            "valid_sectors_mean": float(np.mean(episode_sectors)),
            "corr_force_label": _pearson(episode_force, episode_label),
            "corr_force_valid_sectors": _pearson(episode_force, episode_sectors),
            "representative_episode_id": int(scenes[scene].representative_episode_id),
            "representative_panel": rep_stats[scene],
        }

    panel_stats["global"] = {
        "episodes": int(sum(len(s.episode_rows) for s in scenes.values())),
        "samples": int(sum(s.force_norm.size for s in scenes.values())),
    }

    fig.suptitle(
        "Track A collection: force and computed stiffness label across circle / polygon / star",
        x=0.5,
        y=0.975,
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.02,
        "Stiffness label summary uses the mean eigenvalue of the target SPD matrix; bottom panels show force (left axis), label eigenvalue (gold, right axis), and valid sectors / 8 (gray dashed).",
        fontsize=7.0,
        color=PALETTE["neutral_black"],
    )
    fig.subplots_adjust(left=0.08, right=0.965, bottom=0.075, top=0.94)

    _save_figure(fig, output_dir / "track_a_force_stiffness_figure")
    plt.close(fig)
    return panel_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot Track A circle/polygon/star force and stiffness-label analysis.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "analysis" / "track_a_force_stiffness_figure",
        help="Directory for the exported figure and summary JSON.",
    )
    args = parser.parse_args(argv)

    scenes = {scene: _load_scene(scene, path) for scene, path in SCENE_DATASETS.items()}
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = build_figure(scenes, output_dir)
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote_figure={output_dir / 'track_a_force_stiffness_figure.svg'}")
    print(f"wrote_summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
