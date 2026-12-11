from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds, compute_force_metrics  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402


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

SCENE_AXIS_SPEC = {
    "circle": {
        "title": "a  Circle",
        "series": [("K_lat", "Average lateral stiffness", PALETTE["blue_main"], PALETTE["blue_light"])],
        "baseline": [("baseline", "baseline", PALETTE["neutral_mid"])],
        "summary_axis": "K_lat",
    },
    "polygon_circle_logic_v1": {
        "title": "b  Polygon",
        "series": [
            ("Kx", "Stiffness along x-axis", PALETTE["blue_main"], PALETTE["blue_light"]),
            ("Ky", "Stiffness along y-axis", PALETTE["teal"], PALETTE["teal_light"]),
        ],
        "baseline": [
            ("baseline_x", "Baseline stiffness (x-axis)", PALETTE["neutral_mid"]),
            ("baseline_y", "Baseline stiffness (y-axis)", PALETTE["neutral_mid"]),
        ],
        "summary_axis": "Kx/Ky",
    },
    "star_circle_logic_v1": {
        "title": "c  Star",
        "series": [
            ("Kx", "Stiffness along x-axis", PALETTE["blue_main"], PALETTE["blue_light"]),
            ("Ky", "Stiffness along y-axis", PALETTE["red_strong"], PALETTE["red_light"]),
        ],
        "baseline": [
            ("baseline_x", "Baseline stiffness (x-axis)", PALETTE["neutral_mid"]),
            ("baseline_y", "Baseline stiffness (y-axis)", PALETTE["neutral_mid"]),
        ],
        "summary_axis": "Kx/Ky",
    },
}

SUCCESS_DEPTH_THRESHOLD = 0.95 * RolloutConfig().insert_depth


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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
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


def _load_episode_manifests(raw_root: Path) -> list[Path]:
    manifests = sorted(raw_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {raw_root}.")
    return manifests


def _force_trace(rows: list[dict[str, Any]]) -> tuple[list[float], list[bool]]:
    forces = [float(row.get("normal_force", 0.0)) for row in rows]
    contact_mask = [bool(row.get("contact_state", row.get("in_contact", False))) for row in rows]
    return forces, contact_mask


def _completion_time_seconds(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        depth = row.get("depth")
        time_value = row.get("time")
        if depth is None or time_value is None:
            continue
        if float(depth) >= SUCCESS_DEPTH_THRESHOLD:
            return float(time_value)
    return None


def _trace_matrix(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    matrices: list[np.ndarray] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        matrices.append(np.asarray(value, dtype=float).reshape(3, 3))
    if not matrices:
        return np.zeros((0, 3, 3), dtype=float)
    return np.stack(matrices, axis=0)


def _normalized_progress(rows: list[dict[str, Any]]) -> np.ndarray:
    steps = np.asarray([int(row.get("step", 0)) for row in rows], dtype=float)
    if steps.size == 0:
        return np.zeros(0, dtype=float)
    denom = max(float(np.max(steps)), 1.0)
    return steps / denom


def _band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    q25 = np.percentile(values, 25.0, axis=0)
    q75 = np.percentile(values, 75.0, axis=0)
    return median, q25, q75


def _aggregate_curve(rows_by_episode: list[list[dict[str, Any]]], axis_key: str, *, grid: np.ndarray) -> np.ndarray:
    curves: list[np.ndarray] = []
    for rows in rows_by_episode:
        if not rows:
            continue
        progress = _normalized_progress(rows)
        matrices = _trace_matrix(rows, "stiffness_matrix_command")
        if matrices.shape[0] != progress.shape[0] or matrices.shape[0] == 0:
            continue
        if axis_key == "K_lat":
            values = 0.5 * (matrices[:, 0, 0] + matrices[:, 1, 1])
        elif axis_key == "Kx":
            values = matrices[:, 0, 0]
        elif axis_key == "Ky":
            values = matrices[:, 1, 1]
        else:
            raise ValueError(f"Unknown axis key {axis_key!r}.")
        order = np.argsort(progress)
        curves.append(np.interp(grid, progress[order], values[order]))
    if not curves:
        return np.zeros((0, grid.size), dtype=float)
    return np.vstack(curves)


@dataclass(frozen=True)
class EpisodeRecord:
    scene: str
    setting_id: str | None
    policy_path: str
    episode_id: int
    episode_spec_id: str
    trajectory_family: str
    trajectory_family_id: int
    episode_dir: Path
    baseline_trace_path: Path
    residual_trace_path: Path
    baseline_trace: list[dict[str, Any]]
    residual_trace: list[dict[str, Any]]
    baseline_manifest: dict[str, Any]
    residual_manifest: dict[str, Any]


def _load_records(raw_root: Path) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    for manifest_path in _load_episode_manifests(raw_root):
        manifest = _read_json(manifest_path)
        episode_dir = Path(manifest["episode_dir"])
        baseline = manifest["baseline"]
        residual = manifest["residual"]
        records.append(
            EpisodeRecord(
                scene=str(manifest["scenario_scene"]),
                setting_id=manifest.get("scenario_setting"),
                policy_path=str(manifest["policy_path"]),
                episode_id=int(manifest["episode_id"]),
                episode_spec_id=str(manifest["episode_spec_id"]),
                trajectory_family=str(manifest["trajectory_family"]),
                trajectory_family_id=int(manifest["trajectory_family_id"]),
                episode_dir=episode_dir,
                baseline_trace_path=episode_dir / "baseline_trace.jsonl",
                residual_trace_path=episode_dir / "residual_trace.jsonl",
                baseline_trace=_read_jsonl(episode_dir / "baseline_trace.jsonl"),
                residual_trace=_read_jsonl(episode_dir / "residual_trace.jsonl"),
                baseline_manifest=baseline,
                residual_manifest=residual,
            )
        )
    return records


def _scene_records(records: list[EpisodeRecord]) -> dict[str, list[EpisodeRecord]]:
    grouped: dict[str, list[EpisodeRecord]] = {scene: [] for scene in SCENE_ORDER}
    for record in records:
        grouped.setdefault(record.scene, []).append(record)
    return {scene: grouped.get(scene, []) for scene in SCENE_ORDER if grouped.get(scene)}


def _episode_metrics(record: EpisodeRecord, thresholds: ForceMetricThresholds) -> dict[str, Any]:
    baseline_forces, baseline_contact = _force_trace(record.baseline_trace)
    residual_forces, residual_contact = _force_trace(record.residual_trace)
    baseline_force_metrics = compute_force_metrics(baseline_forces, contact_mask=baseline_contact, thresholds=thresholds)
    residual_force_metrics = compute_force_metrics(residual_forces, contact_mask=residual_contact, thresholds=thresholds)
    baseline_completion_time_s = _completion_time_seconds(record.baseline_trace) if bool(record.baseline_manifest.get("depth_reached", False)) else None
    residual_completion_time_s = _completion_time_seconds(record.residual_trace) if bool(record.residual_manifest.get("depth_reached", False)) else None
    baseline_raw_max_force = baseline_force_metrics["raw_max_force"]
    residual_raw_max_force = residual_force_metrics["raw_max_force"]
    baseline_catastrophic = bool(baseline_raw_max_force is not None and float(baseline_raw_max_force) >= thresholds.catastrophic_force_threshold)
    residual_catastrophic = bool(residual_raw_max_force is not None and float(residual_raw_max_force) >= thresholds.catastrophic_force_threshold)

    baseline_force_value = float(baseline_raw_max_force) if baseline_raw_max_force is not None else 0.0
    residual_force_value = float(residual_raw_max_force) if residual_raw_max_force is not None else 0.0

    return {
        "scene": record.scene,
        "setting_id": record.setting_id,
        "episode_id": record.episode_id,
        "episode_spec_id": record.episode_spec_id,
        "trajectory_family": record.trajectory_family,
        "trajectory_family_id": record.trajectory_family_id,
        "policy_path": record.policy_path,
        "baseline_success": bool(record.baseline_manifest.get("depth_reached", False)),
        "residual_success": bool(record.residual_manifest.get("depth_reached", False)),
        "baseline_low_force_success": bool(record.baseline_manifest.get("low_force_success", False)),
        "residual_low_force_success": bool(record.residual_manifest.get("low_force_success", False)),
        "baseline_catastrophic": baseline_catastrophic,
        "residual_catastrophic": residual_catastrophic,
        "baseline_raw_max_force": baseline_force_value,
        "residual_raw_max_force": residual_force_value,
        "baseline_p95_force": baseline_force_metrics["contact_only_p95_force"],
        "baseline_p99_force": baseline_force_metrics["contact_only_p99_force"],
        "baseline_filtered_max_force_short_window": baseline_force_metrics["filtered_max_force_short_window"],
        "baseline_filtered_max_force_long_window": baseline_force_metrics["filtered_max_force_long_window"],
        "residual_p95_force": residual_force_metrics["contact_only_p95_force"],
        "residual_p99_force": residual_force_metrics["contact_only_p99_force"],
        "residual_filtered_max_force_short_window": residual_force_metrics["filtered_max_force_short_window"],
        "residual_filtered_max_force_long_window": residual_force_metrics["filtered_max_force_long_window"],
        "baseline_completion_time_s": baseline_completion_time_s,
        "residual_completion_time_s": residual_completion_time_s,
        "force_delta_residual_minus_baseline": residual_force_value - baseline_force_value,
        "baseline_termination_reason": record.baseline_manifest.get("termination_reason"),
        "residual_termination_reason": record.residual_manifest.get("termination_reason"),
        "baseline_trace_path": str(record.baseline_trace_path),
        "residual_trace_path": str(record.residual_trace_path),
        "episode_dir": str(record.episode_dir),
        "baseline_trace_rows": len(record.baseline_trace),
        "residual_trace_rows": len(record.residual_trace),
    }


def _scene_force_summary(rows: list[dict[str, Any]], thresholds: ForceMetricThresholds) -> dict[str, Any]:
    if not rows:
        return {
            "episodes": 0,
            "baseline_success_rate": 0.0,
            "residual_success_rate": 0.0,
            "baseline_low_force_success_rate": 0.0,
            "residual_low_force_success_rate": 0.0,
            "baseline_catastrophic_count": 0,
            "residual_catastrophic_count": 0,
            "baseline_raw_max_force_mean": 0.0,
            "residual_raw_max_force_mean": 0.0,
        }
    baseline_raw = np.asarray([float(row["baseline_raw_max_force"]) for row in rows], dtype=float)
    residual_raw = np.asarray([float(row["residual_raw_max_force"]) for row in rows], dtype=float)
    baseline_completion_times = np.asarray(
        [float(row["baseline_completion_time_s"]) for row in rows if row.get("baseline_completion_time_s") is not None],
        dtype=float,
    )
    residual_completion_times = np.asarray(
        [float(row["residual_completion_time_s"]) for row in rows if row.get("residual_completion_time_s") is not None],
        dtype=float,
    )
    return {
        "episodes": int(len(rows)),
        "baseline_success_rate": float(np.mean([bool(row["baseline_success"]) for row in rows])),
        "residual_success_rate": float(np.mean([bool(row["residual_success"]) for row in rows])),
        "baseline_low_force_success_rate": float(np.mean([bool(row["baseline_low_force_success"]) for row in rows])),
        "residual_low_force_success_rate": float(np.mean([bool(row["residual_low_force_success"]) for row in rows])),
        "baseline_catastrophic_count": int(np.sum([bool(row["baseline_catastrophic"]) for row in rows])),
        "residual_catastrophic_count": int(np.sum([bool(row["residual_catastrophic"]) for row in rows])),
        "baseline_raw_max_force_mean": float(np.mean(baseline_raw)),
        "residual_raw_max_force_mean": float(np.mean(residual_raw)),
        "baseline_raw_max_force_p95": float(np.percentile(baseline_raw, 95.0)),
        "residual_raw_max_force_p95": float(np.percentile(residual_raw, 95.0)),
        "baseline_raw_max_force_p99": float(np.percentile(baseline_raw, 99.0)),
        "residual_raw_max_force_p99": float(np.percentile(residual_raw, 99.0)),
        "baseline_filtered_max_force_short_window_mean": float(
            np.mean([float(row["baseline_filtered_max_force_short_window"]) for row in rows])
        ),
        "residual_filtered_max_force_short_window_mean": float(
            np.mean([float(row["residual_filtered_max_force_short_window"]) for row in rows])
        ),
        "baseline_completion_time_s_mean": float(np.mean(baseline_completion_times)) if baseline_completion_times.size else None,
        "residual_completion_time_s_mean": float(np.mean(residual_completion_times)) if residual_completion_times.size else None,
        "baseline_completion_time_s_median": float(np.median(baseline_completion_times)) if baseline_completion_times.size else None,
        "residual_completion_time_s_median": float(np.median(residual_completion_times)) if residual_completion_times.size else None,
        "baseline_completion_time_s_count": int(baseline_completion_times.size),
        "residual_completion_time_s_count": int(residual_completion_times.size),
        "raw_force_catastrophic_threshold": thresholds.catastrophic_force_threshold,
        "low_force_success_threshold": thresholds.low_force_success_threshold,
    }


def _plot_family_force_comparison(rows: list[dict[str, Any]], output_prefix: Path) -> None:
    families = sorted({str(row["trajectory_family"]) for row in rows})
    if not families:
        return
    baseline_data = {family: [] for family in families}
    residual_data = {family: [] for family in families}
    for row in rows:
        family = str(row["trajectory_family"])
        baseline_data[family].append(float(row["baseline_raw_max_force"]))
        residual_data[family].append(float(row["residual_raw_max_force"]))

    fig, ax = plt.subplots(figsize=(max(8.0, 1.7 * len(families)), 4.2))
    positions = np.arange(len(families), dtype=float)
    width = 0.30
    box_data = []
    box_positions = []
    colors = []
    for idx, family in enumerate(families):
        box_data.append(baseline_data[family])
        box_positions.append(positions[idx] - width)
        colors.append(PALETTE["neutral_mid"])
        box_data.append(residual_data[family])
        box_positions.append(positions[idx] + width)
        colors.append(PALETTE["blue_main"])
    boxplot = ax.boxplot(
        box_data,
        positions=box_positions,
        widths=0.22,
        patch_artist=True,
        showmeans=False,
        medianprops=dict(color=PALETTE["neutral_black"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["neutral_dark"], linewidth=0.9),
        capprops=dict(color=PALETTE["neutral_dark"], linewidth=0.9),
        flierprops=dict(marker="o", markersize=2, markerfacecolor=PALETTE["neutral_dark"], markeredgecolor=PALETTE["neutral_dark"], alpha=0.35),
    )
    for patch, color in zip(boxplot["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)

    for idx, family in enumerate(families):
        base = np.asarray(baseline_data[family], dtype=float)
        resid = np.asarray(residual_data[family], dtype=float)
        pair_count = min(base.size, resid.size)
        for j in range(pair_count):
            ax.plot(
                [positions[idx] - width, positions[idx] + width],
                [base[j], resid[j]],
                color=PALETTE["neutral_dark"],
                alpha=0.20,
                linewidth=0.8,
            )
        if base.size:
            base_jitter = np.linspace(-0.02, 0.02, base.size) if base.size > 1 else np.zeros(base.size)
            ax.scatter(
                np.full(base.size, positions[idx] - width) + base_jitter,
                base,
                s=10,
                color=PALETTE["neutral_dark"],
                alpha=0.55,
                zorder=3,
                label="Baseline" if idx == 0 else None,
            )
        if resid.size:
            resid_jitter = np.linspace(-0.02, 0.02, resid.size) if resid.size > 1 else np.zeros(resid.size)
            ax.scatter(
                np.full(resid.size, positions[idx] + width) + resid_jitter,
                resid,
                s=10,
                color=PALETTE["blue_main"],
                alpha=0.55,
                zorder=3,
                label="Residual" if idx == 0 else None,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([family.replace("_", "\n") for family in families], rotation=0)
    ax.set_ylabel("Max normal force (N)")
    ax.set_title("Family-wise max contact force comparison", loc="left", fontsize=9.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.18)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_stiffness_curves(scene_rows: dict[str, list[dict[str, Any]]], output_prefix: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True, sharey=False)
    grid = np.linspace(0.0, 1.0, 120)
    for ax, scene in zip(axes, SCENE_ORDER, strict=False):
        rows = scene_rows.get(scene, [])
        spec = SCENE_AXIS_SPEC[scene]
        if rows:
            baseline_traces = [row["baseline_trace"] for row in rows]
            residual_traces = [row["residual_trace"] for row in rows]
            if scene == "circle":
                baseline_curve = _aggregate_curve(baseline_traces, "K_lat", grid=grid)
                residual_curve = _aggregate_curve(residual_traces, "K_lat", grid=grid)
            else:
                baseline_curve_x = _aggregate_curve(baseline_traces, "Kx", grid=grid)
                baseline_curve_y = _aggregate_curve(baseline_traces, "Ky", grid=grid)
                residual_curve_x = _aggregate_curve(residual_traces, "Kx", grid=grid)
                residual_curve_y = _aggregate_curve(residual_traces, "Ky", grid=grid)
        else:
            baseline_curve = residual_curve = np.zeros((0, grid.size), dtype=float)
            baseline_curve_x = baseline_curve_y = residual_curve_x = residual_curve_y = np.zeros((0, grid.size), dtype=float)

        if scene == "circle":
            if residual_curve.size:
                median, q25, q75 = _band_stats(residual_curve)
                ax.fill_between(grid, q25, q75, color=PALETTE["blue_light"], alpha=0.45, linewidth=0)
                ax.plot(grid, median, color=PALETTE["blue_main"], lw=2.0, label="Residual")
            if baseline_curve.size:
                median, _, _ = _band_stats(baseline_curve)
                ax.plot(grid, median, color=PALETTE["neutral_mid"], lw=1.6, ls="--", label="Baseline")
        else:
            if residual_curve_x.size:
                median, q25, q75 = _band_stats(residual_curve_x)
                ax.fill_between(grid, q25, q75, color=PALETTE["blue_light"], alpha=0.40, linewidth=0)
                ax.plot(grid, median, color=PALETTE["blue_main"], lw=2.0, label="Residual x")
            if residual_curve_y.size:
                median, q25, q75 = _band_stats(residual_curve_y)
                ax.fill_between(grid, q25, q75, color=PALETTE["teal_light"], alpha=0.40, linewidth=0)
                ax.plot(grid, median, color=PALETTE["teal"], lw=2.0, label="Residual y")
            if baseline_curve_x.size:
                median, _, _ = _band_stats(baseline_curve_x)
                ax.plot(grid, median, color=PALETTE["neutral_mid"], lw=1.5, ls="--", label="Baseline x")
            if baseline_curve_y.size:
                median, _, _ = _band_stats(baseline_curve_y)
                ax.plot(grid, median, color=PALETTE["neutral_dark"], lw=1.5, ls="--", label="Baseline y")

        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Normalized episode progress")
        ax.set_ylabel("Stiffness (N/m)")
        ax.set_title(spec["title"], loc="left", fontsize=9.2, fontweight="bold")
        ax.grid(True, alpha=0.18)
        ax.legend(loc="best", fontsize=7)

    fig.suptitle("Controller stiffness curves versus the baseline on task-relevant axes", y=1.02, fontsize=10.2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze raw Track A paired screening traces.")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args(argv)

    _apply_publication_style()
    raw_root = args.raw_root
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
    output_root = args.output_root or (raw_root / "analysis")
    output_root.mkdir(parents=True, exist_ok=True)

    manifests = _load_episode_manifests(raw_root)
    records = _load_records(raw_root)
    thresholds = ForceMetricThresholds()

    episode_rows: list[dict[str, Any]] = []
    for record in records:
        episode_rows.append(_episode_metrics(record, thresholds))

    scene_groups: dict[str, list[dict[str, Any]]] = {scene: [] for scene in SCENE_ORDER}
    for record, episode_row in zip(records, episode_rows, strict=False):
        scene_groups.setdefault(record.scene, []).append(episode_row)
    scene_rows = {scene: rows for scene, rows in scene_groups.items() if rows}

    family_rows: dict[str, list[dict[str, Any]]] = {}
    for row in episode_rows:
        family_rows.setdefault(str(row["trajectory_family"]), []).append(row)

    scene_summary = {scene: _scene_force_summary(rows, thresholds) for scene, rows in scene_rows.items()}
    family_summary_rows: list[dict[str, Any]] = []
    for family, rows in sorted(family_rows.items()):
        baseline_raw = np.asarray([float(row["baseline_raw_max_force"]) for row in rows], dtype=float)
        residual_raw = np.asarray([float(row["residual_raw_max_force"]) for row in rows], dtype=float)
        family_summary_rows.append(
            {
                "trajectory_family": family,
                "episodes": int(len(rows)),
                "baseline_success_rate": float(np.mean([bool(row["baseline_success"]) for row in rows])) if rows else 0.0,
                "residual_success_rate": float(np.mean([bool(row["residual_success"]) for row in rows])) if rows else 0.0,
                "baseline_low_force_success_rate": float(np.mean([bool(row["baseline_low_force_success"]) for row in rows])) if rows else 0.0,
                "residual_low_force_success_rate": float(np.mean([bool(row["residual_low_force_success"]) for row in rows])) if rows else 0.0,
                "baseline_raw_max_force_mean": float(np.mean(baseline_raw)) if baseline_raw.size else 0.0,
                "residual_raw_max_force_mean": float(np.mean(residual_raw)) if residual_raw.size else 0.0,
                "baseline_raw_max_force_p95": float(np.percentile(baseline_raw, 95.0)) if baseline_raw.size else 0.0,
                "residual_raw_max_force_p95": float(np.percentile(residual_raw, 95.0)) if residual_raw.size else 0.0,
                "baseline_raw_max_force_p99": float(np.percentile(baseline_raw, 99.0)) if baseline_raw.size else 0.0,
                "residual_raw_max_force_p99": float(np.percentile(residual_raw, 99.0)) if residual_raw.size else 0.0,
                "baseline_completion_time_s_mean": float(
                    np.mean([float(row["baseline_completion_time_s"]) for row in rows if row.get("baseline_completion_time_s") is not None])
                )
                if any(row.get("baseline_completion_time_s") is not None for row in rows)
                else None,
                "residual_completion_time_s_mean": float(
                    np.mean([float(row["residual_completion_time_s"]) for row in rows if row.get("residual_completion_time_s") is not None])
                )
                if any(row.get("residual_completion_time_s") is not None for row in rows)
                else None,
                "force_delta_residual_minus_baseline_mean": float(np.mean(residual_raw - baseline_raw)) if baseline_raw.size and residual_raw.size else 0.0,
                "catastrophic_count_baseline": int(np.sum([bool(row["baseline_catastrophic"]) for row in rows])),
                "catastrophic_count_residual": int(np.sum([bool(row["residual_catastrophic"]) for row in rows])),
            }
        )

    summary = {
        "raw_root": str(raw_root),
        "output_root": str(output_root),
        "thresholds": _json_ready(ForceMetricThresholds().__dict__),
        "episode_count": int(len(episode_rows)),
        "scene_counts": {scene: int(len(rows)) for scene, rows in scene_rows.items()},
        "scene_summary": scene_summary,
        "family_count": int(len(family_summary_rows)),
        "episode_manifests": [str(path) for path in manifests],
        "episodes_csv": str(output_root / "episode_metrics.csv"),
        "families_csv": str(output_root / "family_metrics.csv"),
        "plots": {
            "family_force_compare": str(output_root / "family_force_compare"),
            "stiffness_curves": str(output_root / "stiffness_curves"),
        },
    }

    _write_csv(
        output_root / "episode_metrics.csv",
        episode_rows,
        fieldnames=list(episode_rows[0].keys()) if episode_rows else [],
    )
    _write_csv(
        output_root / "family_metrics.csv",
        family_summary_rows,
        fieldnames=list(family_summary_rows[0].keys()) if family_summary_rows else [],
    )
    _write_json(output_root / "analysis_summary.json", summary)

    _plot_family_force_comparison(episode_rows, output_root / "family_force_compare")
    combined_scene_rows: dict[str, list[dict[str, Any]]] = {scene: [] for scene in SCENE_ORDER}
    for record, episode_row in zip(records, episode_rows, strict=False):
        combined_scene_rows.setdefault(record.scene, []).append(
            {
                "baseline_trace": record.baseline_trace,
                "residual_trace": record.residual_trace,
            }
        )
    _plot_stiffness_curves(combined_scene_rows, output_root / "stiffness_curves")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
