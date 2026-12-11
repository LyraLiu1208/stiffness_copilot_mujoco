from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


SCENES = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
CURRENT_VARIANT = "current"
ALIGNED_VARIANT = "aligned"

DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "track_a_sc_aligned_deployment_quick5"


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


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float | None:
    return None if not values else float(statistics.mean(values))


def _median(values: list[float]) -> float | None:
    return None if not values else float(statistics.median(values))


def _find_single_csv(root: Path, filename: str) -> Path:
    candidates = sorted(root.rglob(filename))
    if not candidates:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return candidates[0]


def _active_diag_indices(scene: str) -> tuple[int, ...]:
    if scene in {"circle", "polygon_circle_logic_v1"}:
        return (0, 1)
    return (0, 1)


def _episode_force_integral(trace: list[dict[str, Any]]) -> float:
    if not trace:
        return 0.0
    times = np.asarray([float(row.get("time", idx)) for idx, row in enumerate(trace)], dtype=float)
    forces = np.asarray([float(row.get("normal_force", 0.0)) for row in trace], dtype=float)
    if times.size <= 1:
        return float(np.sum(forces))
    return float(np.trapezoid(forces, times))


def _episode_contact_duration(trace: list[dict[str, Any]]) -> float:
    if not trace:
        return 0.0
    times = np.asarray([float(row.get("time", idx)) for idx, row in enumerate(trace)], dtype=float)
    contact = np.asarray([bool(row.get("contact_state", row.get("in_contact", False))) for row in trace], dtype=float)
    if times.size <= 1:
        return float(np.sum(contact))
    return float(np.trapezoid(contact, times))


def _active_stiffness_from_matrix(matrix: np.ndarray, scene: str) -> float:
    diag_indices = _active_diag_indices(scene)
    diag_values = [float(matrix[idx, idx]) for idx in diag_indices]
    return float(np.mean(diag_values)) if diag_values else 0.0


def _episode_contact_stiffness_delta(
    baseline_trace: list[dict[str, Any]],
    residual_trace: list[dict[str, Any]],
    *,
    scene: str,
) -> float:
    if not baseline_trace or not residual_trace:
        return 0.0
    length = min(len(baseline_trace), len(residual_trace))
    deltas: list[float] = []
    for idx in range(length):
        baseline_row = baseline_trace[idx]
        residual_row = residual_trace[idx]
        contact = bool(baseline_row.get("contact_state", baseline_row.get("in_contact", False))) or bool(
            residual_row.get("contact_state", residual_row.get("in_contact", False))
        )
        if not contact:
            continue
        baseline_matrix = np.asarray(baseline_row.get("stiffness_matrix_command", baseline_row.get("stiffness_matrix_target")), dtype=float).reshape(3, 3)
        residual_matrix = np.asarray(residual_row.get("stiffness_matrix_command", residual_row.get("stiffness_matrix_target")), dtype=float).reshape(3, 3)
        deltas.append(_active_stiffness_from_matrix(residual_matrix, scene) - _active_stiffness_from_matrix(baseline_matrix, scene))
    return float(np.mean(deltas)) if deltas else 0.0


def _offdiag_stats(trace: list[dict[str, Any]]) -> dict[str, float | None]:
    raw_values: list[float] = []
    smoothed_values: list[float] = []
    for row in trace:
        raw_matrix = row.get("stiffness_matrix_raw_before_smoothing") or row.get("stiffness_matrix_target")
        smooth_matrix = row.get("stiffness_matrix_after_smoothing") or row.get("stiffness_matrix_command")
        if raw_matrix is None or smooth_matrix is None:
            continue
        raw = np.asarray(raw_matrix, dtype=float).reshape(3, 3)
        smooth = np.asarray(smooth_matrix, dtype=float).reshape(3, 3)
        raw_values.append(float(raw[0, 1]))
        smoothed_values.append(float(smooth[0, 1]))
    raw_abs = [abs(v) for v in raw_values]
    smoothed_abs = [abs(v) for v in smoothed_values]
    raw_mean = _mean(raw_abs)
    smoothed_mean = _mean(smoothed_abs)
    if raw_mean is None or raw_mean <= 1e-12:
        preservation_ratio = None
    else:
        preservation_ratio = float(smoothed_mean / raw_mean) if smoothed_mean is not None else None
    return {
        "offdiag_xy_mean_raw": raw_mean,
        "offdiag_xy_mean_smoothed": smoothed_mean,
        "offdiag_xy_preservation_ratio": preservation_ratio,
    }


def _update_stats(trace: list[dict[str, Any]]) -> dict[str, Any]:
    update_steps = [int(row["step"]) for row in trace if bool(row.get("smoothing_update_applied"))]
    if not trace:
        return {
            "number_of_stiffness_updates": 0,
            "achieved_stiffness_update_hz": 0.0,
            "update_interval_step_distribution": {},
        }
    times = np.asarray([float(row.get("time", idx)) for idx, row in enumerate(trace)], dtype=float)
    duration = float(times[-1] - times[0]) if times.size > 1 else 0.0
    achieved_hz = float(len(update_steps) / duration) if duration > 0.0 else float(len(update_steps))
    intervals = np.diff(update_steps).astype(int).tolist() if len(update_steps) > 1 else []
    distribution: dict[str, int] = {}
    for value in intervals:
        distribution[str(int(value))] = distribution.get(str(int(value)), 0) + 1
    return {
        "number_of_stiffness_updates": int(len(update_steps)),
        "achieved_stiffness_update_hz": achieved_hz,
        "update_interval_step_distribution": distribution,
    }


def _merge_interval_distributions(distributions: list[dict[str, Any]]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for distribution in distributions:
        for key, value in dict(distribution or {}).items():
            merged[str(key)] = merged.get(str(key), 0) + int(value)
    return merged


def _episode_metrics(scene: str, run_variant: str, screening_row: dict[str, Any], baseline_trace: list[dict[str, Any]], residual_trace: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_success = bool(screening_row.get("baseline_success", False))
    residual_success = bool(screening_row.get("residual_success", False))
    baseline_peak_force = float(screening_row.get("baseline_raw_max_force", 0.0) or 0.0)
    residual_peak_force = float(screening_row.get("residual_raw_max_force", 0.0) or 0.0)
    baseline_force_integral = _episode_force_integral(baseline_trace)
    residual_force_integral = _episode_force_integral(residual_trace)
    baseline_contact_duration = _episode_contact_duration(baseline_trace)
    residual_contact_duration = _episode_contact_duration(residual_trace)
    contact_only_stiffness_delta = _episode_contact_stiffness_delta(baseline_trace, residual_trace, scene=scene)
    residual_offdiag = _offdiag_stats(residual_trace)
    update_stats = _update_stats(residual_trace)
    return {
        "scene": scene,
        "run_variant": run_variant,
        "episode_order": int(screening_row.get("episode_order", 0)),
        "episode_id": int(screening_row.get("episode_id", 0)),
        "episode_spec_id": str(screening_row.get("episode_spec_id", "")),
        "trajectory_family": str(screening_row.get("trajectory_family", "")),
        "baseline_success": baseline_success,
        "residual_success": residual_success,
        "baseline_peak_force": baseline_peak_force,
        "residual_peak_force": residual_peak_force,
        "peak_force_delta": float(residual_peak_force - baseline_peak_force),
        "baseline_force_integral": baseline_force_integral,
        "residual_force_integral": residual_force_integral,
        "force_integral_delta": float(residual_force_integral - baseline_force_integral),
        "baseline_contact_duration": baseline_contact_duration,
        "residual_contact_duration": residual_contact_duration,
        "contact_duration_delta": float(residual_contact_duration - baseline_contact_duration),
        "contact_only_stiffness_delta": contact_only_stiffness_delta,
        "residual_update_count": int(update_stats["number_of_stiffness_updates"]),
        "residual_achieved_stiffness_update_hz": float(update_stats["achieved_stiffness_update_hz"]),
        "residual_update_interval_step_distribution": update_stats["update_interval_step_distribution"],
        "residual_offdiag_xy_mean_raw": residual_offdiag["offdiag_xy_mean_raw"],
        "residual_offdiag_xy_mean_smoothed": residual_offdiag["offdiag_xy_mean_smoothed"],
        "residual_offdiag_xy_preservation_ratio": residual_offdiag["offdiag_xy_preservation_ratio"],
        "trace_steps": int(len(residual_trace)),
    }


def _scene_variant_summary(scene: str, run_variant: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_success = np.asarray([bool(row["baseline_success"]) for row in rows], dtype=bool)
    residual_success = np.asarray([bool(row["residual_success"]) for row in rows], dtype=bool)
    baseline_peak = np.asarray([float(row["baseline_peak_force"]) for row in rows], dtype=float) if rows else np.zeros(0)
    residual_peak = np.asarray([float(row["residual_peak_force"]) for row in rows], dtype=float) if rows else np.zeros(0)
    peak_force_delta = residual_peak - baseline_peak if baseline_peak.size else np.zeros(0)
    force_integral_delta = np.asarray([float(row["force_integral_delta"]) for row in rows], dtype=float) if rows else np.zeros(0)
    contact_duration_delta = np.asarray([float(row["contact_duration_delta"]) for row in rows], dtype=float) if rows else np.zeros(0)
    contact_only_stiffness_delta = np.asarray([float(row["contact_only_stiffness_delta"]) for row in rows], dtype=float) if rows else np.zeros(0)
    residual_update_count = np.asarray([float(row["residual_update_count"]) for row in rows], dtype=float) if rows else np.zeros(0)
    residual_update_hz = np.asarray([float(row["residual_achieved_stiffness_update_hz"]) for row in rows], dtype=float) if rows else np.zeros(0)
    raw_offdiag = [float(row["residual_offdiag_xy_mean_raw"]) for row in rows if row["residual_offdiag_xy_mean_raw"] is not None]
    smoothed_offdiag = [float(row["residual_offdiag_xy_mean_smoothed"]) for row in rows if row["residual_offdiag_xy_mean_smoothed"] is not None]
    return {
        "scene": scene,
        "run_variant": run_variant,
        "episodes": int(len(rows)),
        "baseline_success_rate": float(baseline_success.mean()) if baseline_success.size else 0.0,
        "residual_success_rate": float(residual_success.mean()) if residual_success.size else 0.0,
        "baseline_mean_peak_force": float(baseline_peak.mean()) if baseline_peak.size else 0.0,
        "residual_mean_peak_force": float(residual_peak.mean()) if residual_peak.size else 0.0,
        "peak_force_delta_mean": float(peak_force_delta.mean()) if peak_force_delta.size else 0.0,
        "peak_force_delta_median": float(np.median(peak_force_delta)) if peak_force_delta.size else 0.0,
        "peak_force_improved_fraction": float(np.mean(peak_force_delta < 0.0)) if peak_force_delta.size else 0.0,
        "baseline_mean_force_integral": float(
            np.mean([float(row["baseline_force_integral"]) for row in rows])
        )
        if rows
        else 0.0,
        "residual_mean_force_integral": float(
            np.mean([float(row["residual_force_integral"]) for row in rows])
        )
        if rows
        else 0.0,
        "force_integral_delta_mean": float(force_integral_delta.mean()) if force_integral_delta.size else 0.0,
        "baseline_mean_contact_duration": float(
            np.mean([float(row["baseline_contact_duration"]) for row in rows])
        )
        if rows
        else 0.0,
        "residual_mean_contact_duration": float(
            np.mean([float(row["residual_contact_duration"]) for row in rows])
        )
        if rows
        else 0.0,
        "contact_duration_delta_mean": float(contact_duration_delta.mean()) if contact_duration_delta.size else 0.0,
        "contact_only_stiffness_delta_mean": float(contact_only_stiffness_delta.mean()) if contact_only_stiffness_delta.size else 0.0,
        "contact_only_stiffness_delta_median": float(np.median(contact_only_stiffness_delta)) if contact_only_stiffness_delta.size else 0.0,
        "number_of_stiffness_updates": float(residual_update_count.mean()) if residual_update_count.size else 0.0,
        "achieved_stiffness_update_hz": float(residual_update_hz.mean()) if residual_update_hz.size else 0.0,
        "update_interval_step_distribution": _merge_interval_distributions([row["residual_update_interval_step_distribution"] for row in rows]),
        "offdiag_xy_mean_raw": _mean(raw_offdiag),
        "offdiag_xy_mean_smoothed": _mean(smoothed_offdiag),
        "offdiag_xy_preservation_ratio": None
        if not raw_offdiag or _mean(raw_offdiag) is None or _mean(raw_offdiag) <= 1e-12
        else float((_mean(smoothed_offdiag) or 0.0) / (_mean(raw_offdiag) or 1.0)),
    }


def _plot_delta_bars(path: Path, *, title: str, ylabel: str, scene_values: dict[str, float], color: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    names = [SCENE_LABELS[scene] for scene in SCENES]
    values = [scene_values.get(scene, 0.0) for scene in SCENES]
    bars = ax.bar(names, values, color=color, width=0.58)
    ax.axhline(0.0, color="#444444", linewidth=1.0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_success_rates(path: Path, *, current: dict[str, float], aligned: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    x = np.arange(len(SCENES), dtype=float)
    width = 0.34
    current_vals = [current.get(scene, 0.0) for scene in SCENES]
    aligned_vals = [aligned.get(scene, 0.0) for scene in SCENES]
    ax.bar(x - width / 2.0, current_vals, width=width, label="current", color="#7B8794")
    ax.bar(x + width / 2.0, aligned_vals, width=width, label="aligned", color="#1F77B4")
    ax.set_xticks(x)
    ax.set_xticklabels([SCENE_LABELS[scene] for scene in SCENES])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("success rate")
    ax.set_title("Residual insertion success rate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _load_scene_bundle(root: Path, scene: str) -> tuple[Path, list[dict[str, Any]]]:
    scene_root = root / scene if (root / scene).exists() else root
    screening_csv = _find_single_csv(scene_root, "screening_index.csv")
    rows = _read_csv(screening_csv)
    return screening_csv.parent, rows


def _build_episode_rows(scene: str, run_variant: str, screening_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    episode_rows: list[dict[str, Any]] = []
    offdiag_raw: list[float] = []
    offdiag_smoothed: list[float] = []
    for row in screening_rows:
        baseline_trace = _read_jsonl(Path(row["baseline_trace_path"]))
        residual_trace = _read_jsonl(Path(row["residual_trace_path"]))
        metrics = _episode_metrics(scene, run_variant, row, baseline_trace, residual_trace)
        episode_rows.append(metrics)
        offdiag = _offdiag_stats(residual_trace)
        if offdiag["offdiag_xy_mean_raw"] is not None:
            offdiag_raw.append(float(offdiag["offdiag_xy_mean_raw"]))
        if offdiag["offdiag_xy_mean_smoothed"] is not None:
            offdiag_smoothed.append(float(offdiag["offdiag_xy_mean_smoothed"]))
    variant_summary = _scene_variant_summary(scene, run_variant, episode_rows)
    offdiag_summary = {
        "scene": scene,
        "run_variant": run_variant,
        "offdiag_xy_mean_raw": _mean(offdiag_raw),
        "offdiag_xy_mean_smoothed": _mean(offdiag_smoothed),
        "offdiag_xy_preservation_ratio": None
        if not offdiag_raw or _mean(offdiag_raw) is None or _mean(offdiag_raw) <= 1e-12
        else float((_mean(offdiag_smoothed) or 0.0) / (_mean(offdiag_raw) or 1.0)),
    }
    return episode_rows, variant_summary, offdiag_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze sc-aligned deployment against current Track A paired screening.")
    parser.add_argument("--current-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    all_episode_rows: list[dict[str, Any]] = []
    scene_summary_rows: list[dict[str, Any]] = []
    summary_payload: dict[str, Any] = {
        "current_roots": [str(path) for path in args.current_roots],
        "aligned_root": str(args.aligned_root),
        "scenes": {},
    }
    offdiag_payload: dict[str, Any] = {}

    for scene, current_root in zip(SCENES, args.current_roots, strict=True):
        _, current_screening_rows = _load_scene_bundle(current_root, scene)
        _, aligned_screening_rows = _load_scene_bundle(args.aligned_root, scene)

        current_episode_rows, current_summary, _ = _build_episode_rows(scene, CURRENT_VARIANT, current_screening_rows)
        aligned_episode_rows, aligned_summary, aligned_offdiag_summary = _build_episode_rows(scene, ALIGNED_VARIANT, aligned_screening_rows)

        all_episode_rows.extend(current_episode_rows)
        all_episode_rows.extend(aligned_episode_rows)

        scene_summary_rows.append(
            {
                "scene": scene,
                "current_episodes": current_summary["episodes"],
                "aligned_episodes": aligned_summary["episodes"],
                "current_baseline_success_rate": current_summary["baseline_success_rate"],
                "current_residual_success_rate": current_summary["residual_success_rate"],
                "aligned_baseline_success_rate": aligned_summary["baseline_success_rate"],
                "aligned_residual_success_rate": aligned_summary["residual_success_rate"],
                "success_delta": float(aligned_summary["residual_success_rate"] - current_summary["residual_success_rate"]),
                "current_mean_peak_force": current_summary["residual_mean_peak_force"],
                "aligned_mean_peak_force": aligned_summary["residual_mean_peak_force"],
                "peak_force_delta_mean": float(aligned_summary["residual_mean_peak_force"] - current_summary["residual_mean_peak_force"]),
                "peak_force_delta_median": float(aligned_summary["peak_force_delta_median"] - current_summary["peak_force_delta_median"]),
                "peak_force_improved_fraction": float(aligned_summary["peak_force_improved_fraction"]),
                "current_mean_force_integral": current_summary["residual_mean_force_integral"],
                "aligned_mean_force_integral": aligned_summary["residual_mean_force_integral"],
                "force_integral_delta_mean": float(aligned_summary["residual_mean_force_integral"] - current_summary["residual_mean_force_integral"]),
                "current_mean_contact_duration": current_summary["residual_mean_contact_duration"],
                "aligned_mean_contact_duration": aligned_summary["residual_mean_contact_duration"],
                "contact_duration_delta_mean": float(aligned_summary["residual_mean_contact_duration"] - current_summary["residual_mean_contact_duration"]),
                "current_update_count": current_summary.get("number_of_stiffness_updates"),
                "aligned_update_count": aligned_summary.get("number_of_stiffness_updates"),
                "current_achieved_stiffness_update_hz": current_summary.get("achieved_stiffness_update_hz"),
                "aligned_achieved_stiffness_update_hz": aligned_summary.get("achieved_stiffness_update_hz"),
                "current_update_interval_step_distribution": current_summary.get("update_interval_step_distribution"),
                "aligned_update_interval_step_distribution": aligned_summary.get("update_interval_step_distribution"),
                "aligned_offdiag_xy_mean_raw": aligned_offdiag_summary.get("offdiag_xy_mean_raw"),
                "aligned_offdiag_xy_mean_smoothed": aligned_offdiag_summary.get("offdiag_xy_mean_smoothed"),
                "aligned_offdiag_xy_preservation_ratio": aligned_offdiag_summary.get("offdiag_xy_preservation_ratio"),
            }
        )
        offdiag_payload[scene] = aligned_offdiag_summary
        summary_payload["scenes"][scene] = {
            "current": current_summary,
            "aligned": aligned_summary,
        }

    episode_table_csv = output_root / "sc_aligned_episode_table.csv"
    scene_summary_csv = output_root / "sc_aligned_scene_summary.csv"
    summary_json = output_root / "sc_aligned_summary.json"
    offdiag_json = output_root / "offdiag_coupling_preservation_summary.json"
    _write_csv(
        episode_table_csv,
        all_episode_rows,
        fieldnames=[
            "scene",
            "run_variant",
            "episode_order",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "baseline_success",
            "residual_success",
            "baseline_peak_force",
            "residual_peak_force",
            "peak_force_delta",
            "baseline_force_integral",
            "residual_force_integral",
            "force_integral_delta",
            "baseline_contact_duration",
            "residual_contact_duration",
            "contact_duration_delta",
            "contact_only_stiffness_delta",
            "residual_update_count",
            "residual_achieved_stiffness_update_hz",
            "residual_offdiag_xy_mean_raw",
            "residual_offdiag_xy_mean_smoothed",
            "residual_offdiag_xy_preservation_ratio",
            "trace_steps",
        ],
    )
    _write_csv(
        scene_summary_csv,
        scene_summary_rows,
        fieldnames=list(scene_summary_rows[0].keys()) if scene_summary_rows else ["scene"],
    )
    _write_json(summary_json, summary_payload)
    _write_json(offdiag_json, offdiag_payload)

    _plot_delta_bars(
        output_root / "variant_vs_peak_force_delta.png",
        title="Aligned minus current mean peak force",
        ylabel="N",
        scene_values={row["scene"]: float(row["peak_force_delta_mean"]) for row in scene_summary_rows},
        color="#C76E00",
    )
    _plot_delta_bars(
        output_root / "variant_vs_force_integral_delta.png",
        title="Aligned minus current mean force integral",
        ylabel="N·s",
        scene_values={row["scene"]: float(row["force_integral_delta_mean"]) for row in scene_summary_rows},
        color="#0F8B8D",
    )
    _plot_delta_bars(
        output_root / "variant_vs_contact_duration_delta.png",
        title="Aligned minus current mean contact duration",
        ylabel="s",
        scene_values={row["scene"]: float(row["contact_duration_delta_mean"]) for row in scene_summary_rows},
        color="#1764AA",
    )
    _plot_success_rates(
        output_root / "variant_vs_success_rate.png",
        current={scene: float(summary_payload["scenes"][scene]["current"]["residual_success_rate"]) for scene in SCENES},
        aligned={scene: float(summary_payload["scenes"][scene]["aligned"]["residual_success_rate"]) for scene in SCENES},
    )

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
