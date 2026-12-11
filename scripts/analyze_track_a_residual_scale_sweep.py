from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds  # noqa: E402


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
SCENE_COLORS = {
    "circle": "#1764AA",
    "polygon_circle_logic_v1": "#0F8B8D",
    "star_circle_logic_v1": "#C76E00",
}

DEFAULT_INPUT_ROOT = ROOT / "artifacts" / "track_a_paired_screening_raw" / "head_mlp_v2_scale_sweep"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "track_a_residual_scale_sweep"
OUTPUT_FILES = [
    "scale_sweep_episode_table.csv",
    "scale_sweep_scene_summary.csv",
    "scale_sweep_summary.json",
    "scale_vs_peak_force_delta.png",
    "scale_vs_force_integral_delta.png",
    "scale_vs_success_rate.png",
    "scale_vs_contact_duration_delta.png",
]
LOW_FORCE_THRESHOLD = float(ForceMetricThresholds().low_force_success_threshold)
STRONG_SOFTENING_THRESHOLD = -20.0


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


def _extract_scale(path: Path) -> float:
    for part in path.parts:
        if part.startswith("scale_"):
            return float(part.replace("scale_", "").replace("p", "."))
    raise ValueError(f"Could not infer residual scale from path {path}")


def _contact_flag(row: dict[str, Any]) -> bool:
    if "contact_state" in row:
        return bool(row["contact_state"])
    if "in_contact" in row:
        return bool(row["in_contact"])
    return float(row.get("normal_force", 0.0)) > 0.0


def _trace_sorted(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(trace, key=lambda row: int(row["step"]))


def _trace_times(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([float(row["time"]) for row in _trace_sorted(trace)], dtype=float)


def _trace_forces(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([float(row["normal_force"]) for row in _trace_sorted(trace)], dtype=float)


def _trace_contacts(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([_contact_flag(row) for row in _trace_sorted(trace)], dtype=bool)


def _trapezoid_integral(times: np.ndarray, values: np.ndarray) -> float:
    if times.size <= 1:
        return 0.0
    dt = np.diff(times)
    return float(np.sum(0.5 * (values[:-1] + values[1:]) * dt))


def _contact_duration(times: np.ndarray, contacts: np.ndarray) -> float:
    if times.size <= 1:
        return float(np.sum(contacts.astype(float)) * 0.0)
    dt = np.diff(times)
    weights = 0.5 * (contacts[:-1].astype(float) + contacts[1:].astype(float))
    return float(np.sum(weights * dt))


def _first_contact_time(times: np.ndarray, contacts: np.ndarray) -> float | None:
    if not contacts.any():
        return None
    return float(times[int(np.flatnonzero(contacts)[0])])


def _peak_step(trace: list[dict[str, Any]]) -> int:
    forces = _trace_forces(trace)
    if forces.size == 0:
        return 0
    return int(_trace_sorted(trace)[int(np.argmax(forces))]["step"])


def _step_map(trace: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["step"]): row for row in _trace_sorted(trace)}


def _mean_lateral_stiffness(row: dict[str, Any]) -> float:
    for key in ("stiffness_matrix_command", "stiffness_matrix_after_residual", "stiffness_matrix_target"):
        matrix = row.get(key)
        if matrix is not None:
            array = np.asarray(matrix, dtype=float)
            if array.shape == (3, 3):
                return float(0.5 * (float(array[0, 0]) + float(array[1, 1])))
    raise ValueError("Trace row is missing a usable stiffness matrix.")


def _delta_series(baseline_trace: list[dict[str, Any]], residual_trace: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    baseline_by_step = _step_map(baseline_trace)
    residual_by_step = _step_map(residual_trace)
    common_steps = sorted(set(baseline_by_step) & set(residual_by_step))
    if not common_steps:
        raise ValueError("No aligned steps found between baseline and residual traces.")
    times: list[float] = []
    dks: list[float] = []
    baseline_contacts: list[bool] = []
    residual_contacts: list[bool] = []
    for step in common_steps:
        baseline_row = baseline_by_step[step]
        residual_row = residual_by_step[step]
        times.append(float(residual_row.get("time", baseline_row.get("time", 0.0))))
        dks.append(_mean_lateral_stiffness(residual_row) - _mean_lateral_stiffness(baseline_row))
        baseline_contacts.append(_contact_flag(baseline_row))
        residual_contacts.append(_contact_flag(residual_row))
    return np.asarray(times, dtype=float), np.asarray(dks, dtype=float), np.asarray(baseline_contacts, dtype=bool), np.asarray(residual_contacts, dtype=bool)


def _velocity_proxy_at_step(trace: list[dict[str, Any]], step: int) -> float:
    sorted_trace = _trace_sorted(trace)
    if len(sorted_trace) < 2:
        return 0.0
    by_step = _step_map(trace)
    if step in by_step:
        idx = next(i for i, row in enumerate(sorted_trace) if int(row["step"]) == int(step))
    else:
        idx = int(np.clip(np.searchsorted([int(row["step"]) for row in sorted_trace], step), 0, len(sorted_trace) - 1))
    if idx <= 0:
        lo, hi = 0, 1
    elif idx >= len(sorted_trace) - 1:
        lo, hi = len(sorted_trace) - 2, len(sorted_trace) - 1
    else:
        lo, hi = idx - 1, idx + 1
    row_lo = sorted_trace[lo]
    row_hi = sorted_trace[hi]
    dt = float(row_hi["time"]) - float(row_lo["time"])
    if dt <= 0.0:
        return 0.0
    depth_rate = float(row_hi.get("depth", 0.0)) - float(row_lo.get("depth", 0.0))
    lateral_rate = float(row_hi.get("lateral_error", 0.0)) - float(row_lo.get("lateral_error", 0.0))
    return float(math.sqrt((depth_rate / dt) ** 2 + (lateral_rate / dt) ** 2))


def _metric_at_step(trace: list[dict[str, Any]], step: int, field: str) -> float:
    by_step = _step_map(trace)
    row = by_step.get(int(step))
    if row is None:
        raise KeyError(f"Step {step} not found in trace.")
    return float(row.get(field, 0.0))


def _contact_dk_stats(times: np.ndarray, dks: np.ndarray, contacts: np.ndarray) -> dict[str, float]:
    if not times.size:
        return {"mean": 0.0, "min": 0.0}
    mask = contacts.astype(bool)
    if not mask.any():
        mask = np.ones_like(dks, dtype=bool)
    return {
        "mean": float(np.mean(dks[mask])),
        "min": float(np.min(dks[mask])),
    }


def _episode_classification(row: dict[str, Any]) -> str:
    baseline_peak_force = float(row["baseline_peak_force"])
    dK_mean_contact = float(row["dK_mean_contact"])
    force_delta = float(row["force_delta"])
    lateral_error_delta = float(row["lateral_error_delta"])
    contact_duration_delta = float(row["contact_duration_delta"])
    if baseline_peak_force <= LOW_FORCE_THRESHOLD and dK_mean_contact <= STRONG_SOFTENING_THRESHOLD:
        return "unnecessary_softening"
    if dK_mean_contact < 0.0 and (lateral_error_delta > 0.0 or contact_duration_delta > 0.0):
        return "unstable_softening"
    if dK_mean_contact < 0.0 and force_delta < 0.0:
        return "effective_softening"
    if dK_mean_contact < 0.0 and force_delta >= 0.0:
        return "ineffective_softening"
    return "neutral_or_hardening"


def _load_episode_pairs(input_root: Path) -> list[dict[str, Any]]:
    manifests = sorted(input_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {input_root}")
    pairs: list[dict[str, Any]] = []
    for manifest_path in manifests:
        manifest = _read_json(manifest_path)
        episode_dir = manifest_path.parent
        baseline_trace = _read_jsonl(episode_dir / "baseline_trace.jsonl")
        residual_trace = _read_jsonl(episode_dir / "residual_trace.jsonl")
        pairs.append(
            {
                "scale": _extract_scale(episode_dir),
                "scene": str(manifest["scenario_scene"]),
                "episode_id": int(manifest["episode_id"]),
                "episode_spec_id": str(manifest["episode_spec_id"]),
                "trajectory_family": str(manifest["trajectory_family"]),
                "trajectory_family_id": int(manifest["trajectory_family_id"]),
                "episode_dir": episode_dir,
                "manifest": manifest,
                "baseline_trace": baseline_trace,
                "residual_trace": residual_trace,
            }
        )
    return pairs


def _episode_row(pair: dict[str, Any]) -> dict[str, Any]:
    baseline_trace = pair["baseline_trace"]
    residual_trace = pair["residual_trace"]
    baseline_times = _trace_times(baseline_trace)
    residual_times = _trace_times(residual_trace)
    baseline_forces = _trace_forces(baseline_trace)
    residual_forces = _trace_forces(residual_trace)
    baseline_contacts = _trace_contacts(baseline_trace)
    residual_contacts = _trace_contacts(residual_trace)

    baseline_peak_idx = int(np.argmax(baseline_forces)) if baseline_forces.size else 0
    residual_peak_idx = int(np.argmax(residual_forces)) if residual_forces.size else 0
    baseline_peak_step = int(_trace_sorted(baseline_trace)[baseline_peak_idx]["step"]) if baseline_trace else 0
    residual_peak_step = int(_trace_sorted(residual_trace)[residual_peak_idx]["step"]) if residual_trace else 0
    aligned_times, dks, baseline_aligned_contacts, residual_aligned_contacts = _delta_series(baseline_trace, residual_trace)
    contact_any = baseline_aligned_contacts | residual_aligned_contacts
    contact_stats = _contact_dk_stats(aligned_times, dks, contact_any)

    baseline_peak_force = float(np.max(baseline_forces)) if baseline_forces.size else 0.0
    residual_peak_force = float(np.max(residual_forces)) if residual_forces.size else 0.0
    baseline_peak_force_step = baseline_peak_step
    residual_peak_force_step = residual_peak_step

    baseline_peak_time = float(baseline_times[baseline_peak_idx]) if baseline_times.size else 0.0
    residual_peak_time = float(residual_times[residual_peak_idx]) if residual_times.size else 0.0

    baseline_peak_step_row = _step_map(baseline_trace).get(baseline_peak_force_step, baseline_trace[baseline_peak_idx] if baseline_trace else {})
    residual_peak_step_row = _step_map(residual_trace).get(residual_peak_force_step, residual_trace[residual_peak_idx] if residual_trace else {})

    baseline_first_contact_time = _first_contact_time(baseline_times, baseline_contacts)
    residual_first_contact_time = _first_contact_time(residual_times, residual_contacts)
    baseline_contact_duration = _contact_duration(baseline_times, baseline_contacts)
    residual_contact_duration = _contact_duration(residual_times, residual_contacts)

    baseline_force_integral = _trapezoid_integral(baseline_times, baseline_forces)
    residual_force_integral = _trapezoid_integral(residual_times, residual_forces)

    baseline_lateral_error_at_peak = float(baseline_peak_step_row.get("lateral_error", 0.0))
    residual_lateral_error_at_peak = float(residual_peak_step_row.get("lateral_error", 0.0))
    baseline_insertion_depth_at_peak = float(baseline_peak_step_row.get("depth", 0.0))
    residual_insertion_depth_at_peak = float(residual_peak_step_row.get("depth", 0.0))

    baseline_velocity_at_peak = _velocity_proxy_at_step(baseline_trace, baseline_peak_force_step)
    residual_velocity_at_peak = _velocity_proxy_at_step(residual_trace, residual_peak_force_step)

    row: dict[str, Any] = {
        "scale": float(pair["scale"]),
        "scene": pair["scene"],
        "episode_id": int(pair["episode_id"]),
        "episode_spec_id": pair["episode_spec_id"],
        "trajectory_family": pair["trajectory_family"],
        "trajectory_family_id": int(pair["trajectory_family_id"]),
        "episode_dir": str(pair["episode_dir"]),
        "policy_path": str(pair["manifest"]["policy_path"]),
        "residual_scale": float(pair["manifest"].get("residual_scale", pair["scale"])),
        "baseline_success": bool(pair["manifest"].get("baseline", {}).get("success", pair["manifest"].get("baseline_success", False))),
        "residual_success": bool(pair["manifest"].get("residual", {}).get("success", pair["manifest"].get("residual_success", False))),
        "baseline_peak_force": baseline_peak_force,
        "residual_peak_force": residual_peak_force,
        "force_delta": residual_peak_force - baseline_peak_force,
        "force_delta_ratio": (residual_peak_force - baseline_peak_force) / baseline_peak_force if baseline_peak_force else 0.0,
        "baseline_force_integral": baseline_force_integral,
        "residual_force_integral": residual_force_integral,
        "force_integral_delta": residual_force_integral - baseline_force_integral,
        "dK_mean_contact": contact_stats["mean"],
        "dK_at_peak_force": float(
            _mean_lateral_stiffness(_step_map(residual_trace)[residual_peak_force_step]) - _mean_lateral_stiffness(_step_map(baseline_trace)[residual_peak_force_step])
            if residual_peak_force_step in _step_map(residual_trace) and residual_peak_force_step in _step_map(baseline_trace)
            else 0.0
        ),
        "dK_min_contact": contact_stats["min"],
        "baseline_first_contact_time": baseline_first_contact_time,
        "residual_first_contact_time": residual_first_contact_time,
        "first_contact_time_delta": (residual_first_contact_time - baseline_first_contact_time) if baseline_first_contact_time is not None and residual_first_contact_time is not None else None,
        "baseline_peak_time": baseline_peak_time,
        "residual_peak_time": residual_peak_time,
        "peak_time_delta": residual_peak_time - baseline_peak_time,
        "baseline_lateral_error_at_peak": baseline_lateral_error_at_peak,
        "residual_lateral_error_at_peak": residual_lateral_error_at_peak,
        "lateral_error_delta": residual_lateral_error_at_peak - baseline_lateral_error_at_peak,
        "baseline_insertion_depth_at_peak": baseline_insertion_depth_at_peak,
        "residual_insertion_depth_at_peak": residual_insertion_depth_at_peak,
        "baseline_ee_velocity_at_peak": baseline_velocity_at_peak,
        "residual_ee_velocity_at_peak": residual_velocity_at_peak,
        "baseline_contact_duration": baseline_contact_duration,
        "residual_contact_duration": residual_contact_duration,
        "contact_duration_delta": residual_contact_duration - baseline_contact_duration,
    }
    row["classification"] = _episode_classification(row)
    return row


def _format_scale_list(scales: list[float]) -> str:
    return "[" + ", ".join(f"{scale:.2f}" for scale in scales) + "]"


def _safe_mean(values: list[float]) -> float:
    filtered = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(filtered)) if filtered else 0.0


def _safe_median(values: list[float]) -> float:
    filtered = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(filtered)) if filtered else 0.0


def _fraction(rows: list[dict[str, Any]], label: str) -> float:
    if not rows:
        return 0.0
    return float(sum(1 for row in rows if row["classification"] == label) / len(rows))


def _summarize_group(rows: list[dict[str, Any]], *, scene: str, scale: float) -> dict[str, Any]:
    return {
        "scene": scene,
        "scale": float(scale),
        "num_episodes": int(len(rows)),
        "baseline_success_rate": float(np.mean([bool(row["baseline_success"]) for row in rows])) if rows else 0.0,
        "residual_success_rate": float(np.mean([bool(row["residual_success"]) for row in rows])) if rows else 0.0,
        "success_delta": float(np.mean([bool(row["residual_success"]) for row in rows])) - float(np.mean([bool(row["baseline_success"]) for row in rows])) if rows else 0.0,
        "baseline_mean_peak_force": _safe_mean([row["baseline_peak_force"] for row in rows]),
        "residual_mean_peak_force": _safe_mean([row["residual_peak_force"] for row in rows]),
        "peak_force_delta_mean": _safe_mean([row["force_delta"] for row in rows]),
        "peak_force_delta_median": _safe_median([row["force_delta"] for row in rows]),
        "baseline_mean_force_integral": _safe_mean([row["baseline_force_integral"] for row in rows]),
        "residual_mean_force_integral": _safe_mean([row["residual_force_integral"] for row in rows]),
        "force_integral_delta_mean": _safe_mean([row["force_integral_delta"] for row in rows]),
        "force_integral_delta_median": _safe_median([row["force_integral_delta"] for row in rows]),
        "mean_contact_duration_delta": _safe_mean([row["contact_duration_delta"] for row in rows]),
        "mean_first_contact_time_delta": _safe_mean([row["first_contact_time_delta"] for row in rows]),
        "mean_peak_time_delta": _safe_mean([row["peak_time_delta"] for row in rows]),
        "effective_softening_fraction": _fraction(rows, "effective_softening"),
        "ineffective_softening_fraction": _fraction(rows, "ineffective_softening"),
        "unstable_softening_fraction": _fraction(rows, "unstable_softening"),
        "unnecessary_softening_fraction": _fraction(rows, "unnecessary_softening"),
        "neutral_or_hardening_fraction": _fraction(rows, "neutral_or_hardening"),
    }


def _best_scale(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    ordered = sorted(
        rows,
        key=lambda row: (
            -float(row["residual_success_rate"]),
            float(row["residual_mean_peak_force"]),
            float(row["residual_mean_force_integral"]),
            float(row["scale"]),
        ),
    )
    return dict(ordered[0])


def _plot_lines(path: Path, rows: list[dict[str, Any]], *, y_key: str, title: str, y_label: str, baseline_key: str | None = None) -> None:
    width, height = 1400, 900
    margin_left, margin_right, margin_top, margin_bottom = 120, 60, 90, 140
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    scales = sorted({float(row["scale"]) for row in rows})
    if not scales:
        image.save(path)
        return
    scenes = [scene for scene in SCENE_ORDER if any(row["scene"] == scene for row in rows)]
    values = [float(row[y_key]) for row in rows]
    if baseline_key is not None:
        values.extend(float(row[baseline_key]) for row in rows)
    y_min = min(values)
    y_max = max(values)
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0
    y_pad = 0.05 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    def sx(scale: float) -> float:
        return margin_left + (scale - min(scales)) / max(max(scales) - min(scales), 1e-9) * plot_w

    def sy(value: float) -> float:
        return margin_top + (y_max - value) / max(y_max - y_min, 1e-9) * plot_h

    draw.text((margin_left, 24), title, fill="black", font=font)
    draw.text((margin_left, height - 40), "residual_scale", fill="black", font=font)
    draw.text((20, margin_top), y_label, fill="black", font=font)
    draw.line((margin_left, margin_top, margin_left, margin_top + plot_h), fill="black", width=2)
    draw.line((margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h), fill="black", width=2)

    for tick in np.linspace(y_min, y_max, 6):
        y = sy(float(tick))
        draw.line((margin_left - 6, y, margin_left, y), fill="black", width=1)
        draw.text((10, y - 7), f"{tick:.2f}", fill="black", font=font)

    for scale in scales:
        x = sx(scale)
        draw.line((x, margin_top + plot_h, x, margin_top + plot_h + 6), fill="black", width=1)
        draw.text((x - 22, margin_top + plot_h + 10), f"{scale:.2f}", fill="black", font=font)

    legend_y = margin_top - 30
    for scene in scenes:
        scene_rows = sorted((row for row in rows if row["scene"] == scene), key=lambda row: float(row["scale"]))
        color = SCENE_COLORS[scene]
        points = [(sx(float(row["scale"])), sy(float(row[y_key]))) for row in scene_rows]
        if len(points) >= 2:
            draw.line(points, fill=color, width=3)
        for idx, (x, y) in enumerate(points):
            r = 7
            draw.ellipse((x - r, y - r, x + r, y + r), outline=color, fill=color)
            if baseline_key is not None:
                baseline_y = sy(float(scene_rows[idx][baseline_key]))
                draw.line((x - 8, baseline_y, x + 8, baseline_y), fill="#6B7280", width=2)
        label = SCENE_LABELS[scene]
        draw.rectangle((margin_left + scenes.index(scene) * 210, legend_y, margin_left + scenes.index(scene) * 210 + 14, legend_y + 14), fill=color)
        draw.text((margin_left + scenes.index(scene) * 210 + 20, legend_y - 2), label, fill="black", font=font)

    image.save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Track A residual scale sweep outputs.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    pairs = _load_episode_pairs(args.input_root)
    episode_rows = [_episode_row(pair) for pair in pairs]
    if not episode_rows:
        raise ValueError(f"No paired episodes found under {args.input_root}")
    observed_scales = sorted({float(row["scale"]) for row in episode_rows})
    scene_counts = {scene: int(sum(1 for row in episode_rows if row["scene"] == scene)) for scene in SCENE_ORDER if any(row["scene"] == scene for row in episode_rows)}
    per_scene_per_scale_counts: dict[str, dict[float, int]] = {}

    scene_scale_groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    scale_groups: dict[float, list[dict[str, Any]]] = {}
    scene_groups: dict[str, list[dict[str, Any]]] = {}
    for row in episode_rows:
        key = (str(row["scene"]), float(row["scale"]))
        scene_scale_groups.setdefault(key, []).append(row)
        scale_groups.setdefault(float(row["scale"]), []).append(row)
        scene_groups.setdefault(str(row["scene"]), []).append(row)
    for scene in SCENE_ORDER:
        if scene in scene_groups:
            per_scene_per_scale_counts[scene] = {
                scale: len(scene_scale_groups[(scene, scale)])
                for scale in sorted(scale for (scene_name, scale) in scene_scale_groups if scene_name == scene)
            }
    observed_episode_counts = [count for per_scene in per_scene_per_scale_counts.values() for count in per_scene.values()]
    if observed_episode_counts and len(set(observed_episode_counts)) == 1:
        quick_episodes_per_scene_per_scale: int | None = int(observed_episode_counts[0])
    else:
        quick_episodes_per_scene_per_scale = None

    scene_summary_rows: list[dict[str, Any]] = []
    for scene in SCENE_ORDER:
        for scale in sorted(scale for (scene_name, scale) in scene_scale_groups if scene_name == scene):
            scene_summary_rows.append(_summarize_group(scene_scale_groups[(scene, scale)], scene=scene, scale=scale))
    global_rows: list[dict[str, Any]] = []
    for scale in sorted(scale_groups):
        global_rows.append(_summarize_group(scale_groups[scale], scene="__global__", scale=scale))
    scene_summary_rows.extend(global_rows)

    summary_by_scene: dict[str, dict[str, Any]] = {}
    for scene in SCENE_ORDER:
        scene_rows = [row for row in scene_summary_rows if row["scene"] == scene]
        summary_by_scene[scene] = {
            "best_scale": _best_scale(scene_rows).get("scale"),
            "rows": scene_rows,
        }

    best_global_row = _best_scale([row for row in scene_summary_rows if row["scene"] == "__global__"])
    scale1_global = next((row for row in scene_summary_rows if row["scene"] == "__global__" and math.isclose(float(row["scale"]), 1.0)), None)
    scale050_global = next((row for row in scene_summary_rows if row["scene"] == "__global__" and math.isclose(float(row["scale"]), 0.5)), None)
    smaller_scale_improves_force = False
    force_tradeoff = False
    similar_force = False
    if scale1_global is not None and scale050_global is not None:
        peak_force_delta = float(scale050_global["residual_mean_peak_force"]) - float(scale1_global["residual_mean_peak_force"])
        force_integral_delta = float(scale050_global["residual_mean_force_integral"]) - float(scale1_global["residual_mean_force_integral"])
        success_delta = float(scale050_global["residual_success_rate"]) - float(scale1_global["residual_success_rate"])
        smaller_scale_improves_force = peak_force_delta < 0.0 and force_integral_delta < 0.0 and success_delta >= 0.0
        force_tradeoff = peak_force_delta < 0.0 and force_integral_delta < 0.0 and success_delta < 0.0
        similar_force = abs(peak_force_delta) <= max(5.0, 0.05 * max(abs(float(scale1_global["residual_mean_peak_force"])), 1.0)) and abs(force_integral_delta) <= max(
            0.02,
            0.05 * max(abs(float(scale1_global["residual_mean_force_integral"])), 1.0),
        )

    scene_dependent = len({summary_by_scene[scene]["best_scale"] for scene in SCENE_ORDER if summary_by_scene[scene]["best_scale"] is not None}) > 1
    if scene_dependent:
        recommendation_choice = "B"
        recommendation_reason = "Scene results differ, so a gated residual head is safer than a pooled global scale."
    elif smaller_scale_improves_force:
        recommendation_choice = "A"
        recommendation_reason = "Quick diagnostic evidence supports amplitude over-softening."
    elif force_tradeoff:
        recommendation_choice = "C"
        recommendation_reason = "Quick diagnostic evidence shows a force-stability tradeoff, so contact/phase-aware weighting is the better next step."
    elif similar_force:
        recommendation_choice = "D"
        recommendation_reason = "Quick diagnostic evidence suggests amplitude alone may not be the dominant bottleneck."
    else:
        recommendation_choice = "C"
        recommendation_reason = "Quick diagnostic evidence is mixed, with timing/contact effects still plausible."

    global_best_scale = best_global_row.get("scale")
    per_scene_best = {scene: summary_by_scene[scene]["best_scale"] for scene in SCENE_ORDER}
    conclusion = {
        "evidence_type": "quick diagnostic evidence",
        "statistical_note": "not final statistical validation",
        "diagnostic_scope": (
            f"This is a quick diagnostic sweep with scales {_format_scale_list(observed_scales)} "
            + (
                f"and {quick_episodes_per_scene_per_scale} paired episodes per scene per scale."
                if quick_episodes_per_scene_per_scale is not None
                else "and the observed episode count per scene per scale."
            )
        ),
        "best_scale_by_scene": per_scene_best,
        "best_scale_global": global_best_scale,
        "smaller_scale_improves_force_without_success_penalty_global": smaller_scale_improves_force,
        "scale_1_over_softening_global": smaller_scale_improves_force,
        "scene_dependent": scene_dependent,
        "recommendation_choice": recommendation_choice,
        "recommendation_reason": recommendation_reason,
    }

    summary_payload = {
        "analysis_version": "track_a_residual_scale_sweep_v1",
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "episode_count": int(len(episode_rows)),
        "observed_scales": observed_scales,
        "per_scene_per_scale_counts": per_scene_per_scale_counts,
        "scene_summary_rows": scene_summary_rows,
        "global_summary_rows": global_rows,
        "best_scale_by_scene": per_scene_best,
        "best_scale_global": global_best_scale,
        "conclusion": conclusion,
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_csv(
        args.output_root / "scale_sweep_episode_table.csv",
        episode_rows,
        fieldnames=[
            "scale",
            "scene",
            "episode_id",
            "episode_spec_id",
            "trajectory_family",
            "trajectory_family_id",
            "episode_dir",
            "policy_path",
            "residual_scale",
            "baseline_success",
            "residual_success",
            "baseline_peak_force",
            "residual_peak_force",
            "force_delta",
            "force_delta_ratio",
            "baseline_force_integral",
            "residual_force_integral",
            "force_integral_delta",
            "dK_mean_contact",
            "dK_at_peak_force",
            "dK_min_contact",
            "baseline_first_contact_time",
            "residual_first_contact_time",
            "first_contact_time_delta",
            "baseline_peak_time",
            "residual_peak_time",
            "peak_time_delta",
            "baseline_lateral_error_at_peak",
            "residual_lateral_error_at_peak",
            "lateral_error_delta",
            "baseline_insertion_depth_at_peak",
            "residual_insertion_depth_at_peak",
            "baseline_ee_velocity_at_peak",
            "residual_ee_velocity_at_peak",
            "baseline_contact_duration",
            "residual_contact_duration",
            "contact_duration_delta",
            "classification",
        ],
    )
    _write_csv(
        args.output_root / "scale_sweep_scene_summary.csv",
        scene_summary_rows,
        fieldnames=[
            "scene",
            "scale",
            "num_episodes",
            "baseline_success_rate",
            "residual_success_rate",
            "success_delta",
            "baseline_mean_peak_force",
            "residual_mean_peak_force",
            "peak_force_delta_mean",
            "peak_force_delta_median",
            "baseline_mean_force_integral",
            "residual_mean_force_integral",
            "force_integral_delta_mean",
            "force_integral_delta_median",
            "mean_contact_duration_delta",
            "mean_first_contact_time_delta",
            "mean_peak_time_delta",
            "effective_softening_fraction",
            "ineffective_softening_fraction",
            "unstable_softening_fraction",
            "unnecessary_softening_fraction",
            "neutral_or_hardening_fraction",
        ],
    )
    _write_json(args.output_root / "scale_sweep_summary.json", summary_payload)
    scene_rows_for_plot = [row for row in scene_summary_rows if row["scene"] in SCENE_ORDER]
    _plot_lines(
        args.output_root / "scale_vs_peak_force_delta.png",
        scene_rows_for_plot,
        y_key="peak_force_delta_mean",
        title="Residual scale vs peak force delta",
        y_label="mean peak force delta",
    )
    _plot_lines(
        args.output_root / "scale_vs_force_integral_delta.png",
        scene_rows_for_plot,
        y_key="force_integral_delta_mean",
        title="Residual scale vs force integral delta",
        y_label="mean force integral delta",
    )
    _plot_lines(
        args.output_root / "scale_vs_success_rate.png",
        scene_rows_for_plot,
        y_key="residual_success_rate",
        baseline_key="baseline_success_rate",
        title="Residual scale vs success rate",
        y_label="success rate",
    )
    _plot_lines(
        args.output_root / "scale_vs_contact_duration_delta.png",
        scene_rows_for_plot,
        y_key="mean_contact_duration_delta",
        title="Residual scale vs contact duration delta",
        y_label="mean contact duration delta",
    )

    print(json.dumps(_json_ready(conclusion), indent=2, sort_keys=True))
    print(f"best_scale_global={global_best_scale}")
    for scene in SCENE_ORDER:
        print(f"best_scale_{scene}={per_scene_best[scene]}")
    print(f"recommendation={recommendation_choice}: {recommendation_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
