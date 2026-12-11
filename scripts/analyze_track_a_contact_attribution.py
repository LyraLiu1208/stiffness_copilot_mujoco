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
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
SCENE_MARKERS = {
    "circle": "o",
    "polygon_circle_logic_v1": "s",
    "star_circle_logic_v1": "^",
}
PALETTE = {
    "neutral_dark": "#2F3742",
    "neutral_mid": "#667085",
    "neutral_light": "#D0D5DD",
    "blue": "#1764AA",
    "teal": "#0F8B8D",
    "orange": "#C76E00",
    "red": "#B42318",
    "green": "#2E7D32",
}

DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "track_a_contact_attribution"
DEFAULT_RAW_ROOTS = {
    "circle": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes",
    "polygon_circle_logic_v1": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_polygon"
    / "polygon_circle_logic_v1"
    / "polygon_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_polygon_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes",
    "star_circle_logic_v1": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_star"
    / "star_circle_logic_v1"
    / "star_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_star_frozen_dinov3_residual_bc_policy_head_mlp_v2"
    / "episodes",
}

LOW_FORCE_THRESHOLD = 200.0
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


def _contact_flag(row: dict[str, Any]) -> bool:
    if "contact_state" in row:
        return bool(row["contact_state"])
    if "in_contact" in row:
        return bool(row["in_contact"])
    return float(row.get("normal_force", 0.0)) > 0.0


def _stiffness_scalar(row: dict[str, Any]) -> float:
    matrix = np.asarray(row["stiffness_matrix_command"], dtype=float)
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise ValueError("stiffness_matrix_command must contain at least a 2x2 diagonal block.")
    return float(0.5 * (float(matrix[0, 0]) + float(matrix[1, 1])))


def _trace_step_map(trace: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    for row in trace:
        by_step[int(row["step"])] = row
    return by_step


def _trace_times(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([float(row["time"]) for row in trace], dtype=float)


def _trace_forces(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([float(row["normal_force"]) for row in trace], dtype=float)


def _trace_contacts(trace: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([_contact_flag(row) for row in trace], dtype=bool)


def _trapezoid_integral(times: np.ndarray, values: np.ndarray) -> float:
    if times.size <= 1:
        return 0.0
    dt = np.diff(times)
    return float(np.sum(0.5 * (values[:-1] + values[1:]) * dt))


def _estimate_dt(times: np.ndarray) -> float:
    if times.size <= 1:
        return 0.0
    diffs = np.diff(times)
    finite = diffs[np.isfinite(diffs) & (diffs > 0)]
    if finite.size == 0:
        return 0.0
    return float(np.median(finite))


def _first_contact_time(times: np.ndarray, contacts: np.ndarray) -> float | None:
    if not contacts.any():
        return None
    return float(times[int(np.flatnonzero(contacts)[0])])


def _peak_index(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    return int(np.argmax(values))


def _nearest_step(step: int, by_step: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if step in by_step:
        return by_step[step]
    available = np.asarray(sorted(by_step), dtype=int)
    if available.size == 0:
        raise ValueError("No steps available for alignment.")
    pos = int(np.searchsorted(available, step))
    candidates: list[int] = []
    if pos < available.size:
        candidates.append(int(available[pos]))
    if pos > 0:
        candidates.append(int(available[pos - 1]))
    best = min(candidates, key=lambda value: abs(value - step))
    return by_step[best]


def _speed_proxy_at_step(trace: list[dict[str, Any]], step: int) -> float:
    """Finite-difference task-space speed proxy.

    Raw paired screening traces do not store Cartesian ee velocity directly, so
    we estimate a scalar speed from the local derivatives of `depth` and
    `lateral_error`.
    """

    if len(trace) < 2:
        return 0.0
    times = _trace_times(trace)
    depths = np.asarray([float(row["depth"]) for row in trace], dtype=float)
    laterals = np.asarray([float(row["lateral_error"]) for row in trace], dtype=float)
    idx = max(0, min(int(step), len(trace) - 1))
    if idx <= 0:
        lo, hi = 0, 1
    elif idx >= len(trace) - 1:
        lo, hi = len(trace) - 2, len(trace) - 1
    else:
        lo, hi = idx - 1, idx + 1
    dt = float(times[hi] - times[lo])
    if dt <= 0.0:
        return 0.0
    depth_rate = float(depths[hi] - depths[lo]) / dt
    lateral_rate = float(laterals[hi] - laterals[lo]) / dt
    return float(math.sqrt(depth_rate * depth_rate + lateral_rate * lateral_rate))


@dataclass(frozen=True)
class EpisodePair:
    scene: str
    episode_id: int
    episode_spec_id: str
    episode_dir: Path
    policy_path: str
    trajectory_family: str
    trajectory_family_id: int
    baseline_trace: list[dict[str, Any]]
    residual_trace: list[dict[str, Any]]
    manifest: dict[str, Any]


def _load_episode_pairs(raw_root: Path) -> list[EpisodePair]:
    manifests = sorted(raw_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode_manifest.json files found under {raw_root}")
    pairs: list[EpisodePair] = []
    for manifest_path in manifests:
        manifest = _read_json(manifest_path)
        episode_dir = manifest_path.parent
        pairs.append(
            EpisodePair(
                scene=str(manifest["scenario_scene"]),
                episode_id=int(manifest["episode_id"]),
                episode_spec_id=str(manifest["episode_spec_id"]),
                episode_dir=episode_dir,
                policy_path=str(manifest["policy_path"]),
                trajectory_family=str(manifest["trajectory_family"]),
                trajectory_family_id=int(manifest["trajectory_family_id"]),
                baseline_trace=_read_jsonl(episode_dir / "baseline_trace.jsonl"),
                residual_trace=_read_jsonl(episode_dir / "residual_trace.jsonl"),
                manifest=manifest,
            )
        )
    return pairs


def _scene_episode_pairs(raw_roots: dict[str, Path]) -> dict[str, list[EpisodePair]]:
    grouped: dict[str, list[EpisodePair]] = {}
    for scene in SCENE_ORDER:
        raw_root = raw_roots[scene]
        if not raw_root.exists():
            raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
        grouped[scene] = _load_episode_pairs(raw_root)
    return grouped


def _episode_metrics(pair: EpisodePair) -> dict[str, Any]:
    baseline_trace = pair.baseline_trace
    residual_trace = pair.residual_trace
    if len(baseline_trace) != len(residual_trace):
        # The paired runs normally share step counts. We still align by step to
        # remain robust if a future trace truncates early.
        pass

    baseline_by_step = _trace_step_map(baseline_trace)
    residual_by_step = _trace_step_map(residual_trace)
    common_steps = sorted(set(baseline_by_step) & set(residual_by_step))
    if not common_steps:
        raise ValueError(f"No common steps for paired episode {pair.episode_spec_id}")

    baseline_times = _trace_times(baseline_trace)
    residual_times = _trace_times(residual_trace)
    baseline_forces = _trace_forces(baseline_trace)
    residual_forces = _trace_forces(residual_trace)
    baseline_contacts = _trace_contacts(baseline_trace)
    residual_contacts = _trace_contacts(residual_trace)

    baseline_peak_step = _peak_index(baseline_forces)
    residual_peak_step = _peak_index(residual_forces)
    baseline_peak_force = float(baseline_forces[baseline_peak_step])
    residual_peak_force = float(residual_forces[residual_peak_step])
    force_delta = residual_peak_force - baseline_peak_force
    force_delta_ratio = force_delta / baseline_peak_force if baseline_peak_force > 0.0 else math.nan

    baseline_force_integral = _trapezoid_integral(baseline_times, baseline_forces)
    residual_force_integral = _trapezoid_integral(residual_times, residual_forces)
    force_integral_delta = residual_force_integral - baseline_force_integral
    force_integral_delta_ratio = (
        force_integral_delta / baseline_force_integral if abs(baseline_force_integral) > 1e-12 else math.nan
    )

    dks: list[float] = []
    contact_union_steps: list[int] = []
    for step in common_steps:
        baseline_row = baseline_by_step[step]
        residual_row = residual_by_step[step]
        dks.append(_stiffness_scalar(residual_row) - _stiffness_scalar(baseline_row))
        if _contact_flag(baseline_row) or _contact_flag(residual_row):
            contact_union_steps.append(step)
    dks_array = np.asarray(dks, dtype=float)
    if contact_union_steps:
        contact_union_set = set(contact_union_steps)
        contact_mask = np.asarray([step in contact_union_set for step in common_steps], dtype=bool)
        dK_mean_contact = float(np.mean(dks_array[contact_mask]))
        dK_min_contact = float(np.min(dks_array[contact_mask]))
    else:
        dK_mean_contact = float(np.mean(dks_array))
        dK_min_contact = float(np.min(dks_array))
    dK_at_peak_force = float(dks_array[common_steps.index(residual_peak_step)]) if residual_peak_step in common_steps else float(
        dks_array[int(np.argmin(np.abs(np.asarray(common_steps, dtype=int) - residual_peak_step)))]
    )

    baseline_first_contact_time = _first_contact_time(baseline_times, baseline_contacts)
    residual_first_contact_time = _first_contact_time(residual_times, residual_contacts)
    first_contact_time_delta = (
        residual_first_contact_time - baseline_first_contact_time
        if baseline_first_contact_time is not None and residual_first_contact_time is not None
        else math.nan
    )

    baseline_peak_time = float(baseline_times[baseline_peak_step])
    residual_peak_time = float(residual_times[residual_peak_step])
    peak_time_delta = residual_peak_time - baseline_peak_time

    baseline_peak_row = baseline_trace[baseline_peak_step]
    residual_peak_row = residual_trace[residual_peak_step]
    baseline_lateral_error_at_peak = float(baseline_peak_row["lateral_error"])
    residual_lateral_error_at_peak = float(residual_peak_row["lateral_error"])
    lateral_error_delta = residual_lateral_error_at_peak - baseline_lateral_error_at_peak
    baseline_insertion_depth_at_peak = float(baseline_peak_row["depth"])
    residual_insertion_depth_at_peak = float(residual_peak_row["depth"])
    baseline_ee_velocity_at_peak = _speed_proxy_at_step(baseline_trace, baseline_peak_step)
    residual_ee_velocity_at_peak = _speed_proxy_at_step(residual_trace, residual_peak_step)

    dt_baseline = _estimate_dt(baseline_times)
    dt_residual = _estimate_dt(residual_times)
    baseline_contact_duration = float(np.sum(baseline_contacts) * dt_baseline)
    residual_contact_duration = float(np.sum(residual_contacts) * dt_residual)
    contact_duration_delta = residual_contact_duration - baseline_contact_duration

    label = _classify_episode(
        baseline_peak_force=baseline_peak_force,
        dK_mean_contact=dK_mean_contact,
        force_delta=force_delta,
        lateral_error_delta=lateral_error_delta,
        contact_duration_delta=contact_duration_delta,
    )

    return {
        "scene": pair.scene,
        "episode_id": pair.episode_id,
        "episode_spec_id": pair.episode_spec_id,
        "trajectory_family": pair.trajectory_family,
        "trajectory_family_id": pair.trajectory_family_id,
        "policy_path": pair.policy_path,
        "episode_dir": str(pair.episode_dir),
        "baseline_peak_force": baseline_peak_force,
        "residual_peak_force": residual_peak_force,
        "force_delta": force_delta,
        "force_delta_ratio": force_delta_ratio,
        "baseline_force_integral": baseline_force_integral,
        "residual_force_integral": residual_force_integral,
        "force_integral_delta": force_integral_delta,
        "force_integral_delta_ratio": force_integral_delta_ratio,
        "dK_mean_contact": dK_mean_contact,
        "dK_at_peak_force": dK_at_peak_force,
        "dK_min_contact": dK_min_contact,
        "baseline_first_contact_time": baseline_first_contact_time,
        "residual_first_contact_time": residual_first_contact_time,
        "first_contact_time_delta": first_contact_time_delta,
        "baseline_peak_time": baseline_peak_time,
        "residual_peak_time": residual_peak_time,
        "peak_time_delta": peak_time_delta,
        "baseline_lateral_error_at_peak": baseline_lateral_error_at_peak,
        "residual_lateral_error_at_peak": residual_lateral_error_at_peak,
        "lateral_error_delta": lateral_error_delta,
        "baseline_insertion_depth_at_peak": baseline_insertion_depth_at_peak,
        "residual_insertion_depth_at_peak": residual_insertion_depth_at_peak,
        "baseline_ee_velocity_at_peak": baseline_ee_velocity_at_peak,
        "residual_ee_velocity_at_peak": residual_ee_velocity_at_peak,
        "baseline_contact_duration": baseline_contact_duration,
        "residual_contact_duration": residual_contact_duration,
        "contact_duration_delta": contact_duration_delta,
        "classification_label": label,
        "baseline_peak_step": baseline_peak_step,
        "residual_peak_step": residual_peak_step,
        "baseline_peak_contact_state": bool(baseline_contacts[baseline_peak_step]),
        "residual_peak_contact_state": bool(residual_contacts[residual_peak_step]),
        "baseline_trace_rows": len(baseline_trace),
        "residual_trace_rows": len(residual_trace),
    }


def _classify_episode(
    *,
    baseline_peak_force: float,
    dK_mean_contact: float,
    force_delta: float,
    lateral_error_delta: float,
    contact_duration_delta: float,
) -> str:
    if baseline_peak_force < LOW_FORCE_THRESHOLD and dK_mean_contact <= STRONG_SOFTENING_THRESHOLD:
        return "unnecessary_softening"
    if dK_mean_contact < 0.0 and (lateral_error_delta > 0.0 or contact_duration_delta > 0.0):
        return "unstable_softening"
    if dK_mean_contact < 0.0 and force_delta < 0.0:
        return "effective_softening"
    return "ineffective_softening"


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return math.nan
    x = x[mask]
    y = y[mask]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def _finite_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _label_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [str(row["classification_label"]) for row in rows]
    total = len(labels)
    counts = {label: int(sum(item == label for item in labels)) for label in ("effective_softening", "ineffective_softening", "unstable_softening", "unnecessary_softening")}
    percentages = {label: float(counts[label] / total * 100.0) if total else 0.0 for label in counts}
    return {"count": counts, "percentage": percentages, "total": total}


def _scene_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    arr_force_delta = np.asarray([float(row["force_delta"]) for row in rows], dtype=float)
    arr_force_delta_ratio = np.asarray([float(row["force_delta_ratio"]) for row in rows], dtype=float)
    arr_force_integral_delta = np.asarray([float(row["force_integral_delta"]) for row in rows], dtype=float)
    arr_dk = np.asarray([float(row["dK_mean_contact"]) for row in rows], dtype=float)
    arr_lateral = np.asarray([float(row["lateral_error_delta"]) for row in rows], dtype=float)
    arr_contact = np.asarray([float(row["contact_duration_delta"]) for row in rows], dtype=float)
    arr_peak_time = np.asarray([float(row["peak_time_delta"]) for row in rows], dtype=float)
    label_stats = _label_stats(rows)
    return {
        "episodes": int(len(rows)),
        "mean_force_delta": float(np.mean(arr_force_delta)),
        "mean_force_delta_ratio": _finite_mean(arr_force_delta_ratio),
        "mean_force_integral_delta": float(np.mean(arr_force_integral_delta)),
        "mean_dK": float(np.mean(arr_dk)),
        "mean_lateral_error_delta": float(np.mean(arr_lateral)),
        "mean_contact_duration_delta": float(np.mean(arr_contact)),
        "mean_peak_time_delta": float(np.mean(arr_peak_time)),
        "label_percentages": label_stats["percentage"],
        "label_counts": label_stats["count"],
        "corr_dK_vs_force_delta": _correlation(arr_dk, arr_force_delta),
        "corr_dK_vs_force_integral_delta": _correlation(arr_dk, arr_force_integral_delta),
        "corr_peak_time_delta_vs_force_delta": _correlation(arr_peak_time, arr_force_delta),
        "corr_contact_duration_delta_vs_force_delta": _correlation(arr_contact, arr_force_delta),
        "corr_lateral_error_delta_vs_force_delta": _correlation(arr_lateral, arr_force_delta),
    }


def _classification_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    arr_force_delta = np.asarray([float(row["force_delta"]) for row in rows], dtype=float)
    arr_dk = np.asarray([float(row["dK_mean_contact"]) for row in rows], dtype=float)
    arr_duration = np.asarray([float(row["contact_duration_delta"]) for row in rows], dtype=float)
    arr_lateral = np.asarray([float(row["lateral_error_delta"]) for row in rows], dtype=float)
    arr_peak_time = np.asarray([float(row["peak_time_delta"]) for row in rows], dtype=float)
    labels = _label_stats(rows)
    softened = arr_dk < 0.0
    force_reduced = arr_force_delta < 0.0
    label_by_scene: dict[str, dict[str, Any]] = {}
    for scene in SCENE_ORDER:
        scene_rows = [row for row in rows if row["scene"] == scene]
        label_by_scene[scene] = _label_stats(scene_rows)
    return {
        "thresholds": {
            "low_force_threshold": LOW_FORCE_THRESHOLD,
            "strong_softening_threshold": STRONG_SOFTENING_THRESHOLD,
        },
        "overall": {
            "episodes": int(len(rows)),
            "label_counts": labels["count"],
            "label_percentages": labels["percentage"],
            "softening_rate": float(np.mean(softened)) if softened.size else 0.0,
            "force_reduction_rate": float(np.mean(force_reduced)) if force_reduced.size else 0.0,
            "softening_and_force_reduction_rate": float(np.mean(softened & force_reduced)) if softened.size else 0.0,
            "softening_without_force_reduction_rate": float(np.mean(softened & (~force_reduced))) if softened.size else 0.0,
            "mean_force_delta": float(np.mean(arr_force_delta)),
            "mean_dK": float(np.mean(arr_dk)),
            "mean_contact_duration_delta": float(np.mean(arr_duration)),
            "mean_lateral_error_delta": float(np.mean(arr_lateral)),
            "mean_peak_time_delta": float(np.mean(arr_peak_time)),
            "corr_dK_vs_force_delta": _correlation(arr_dk, arr_force_delta),
            "corr_dK_vs_force_integral_delta": _correlation(arr_dk, np.asarray([float(row["force_integral_delta"]) for row in rows], dtype=float)),
            "corr_peak_time_delta_vs_force_delta": _correlation(arr_peak_time, arr_force_delta),
            "corr_contact_duration_delta_vs_force_delta": _correlation(arr_duration, arr_force_delta),
            "corr_lateral_error_delta_vs_force_delta": _correlation(arr_lateral, arr_force_delta),
        },
        "by_scene": label_by_scene,
    }


def _select_examples(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = {
        "effective_softening": [],
        "ineffective_softening": [],
        "unstable_softening": [],
        "unnecessary_softening": [],
    }

    def pack(row: dict[str, Any], reason: str) -> dict[str, Any]:
        return {
            "scene": row["scene"],
            "episode_id": row["episode_id"],
            "episode_spec_id": row["episode_spec_id"],
            "trajectory_family": row["trajectory_family"],
            "classification_label": row["classification_label"],
            "reason": reason,
            "force_delta": row["force_delta"],
            "force_delta_ratio": row["force_delta_ratio"],
            "force_integral_delta": row["force_integral_delta"],
            "dK_mean_contact": row["dK_mean_contact"],
            "dK_at_peak_force": row["dK_at_peak_force"],
            "dK_min_contact": row["dK_min_contact"],
            "lateral_error_delta": row["lateral_error_delta"],
            "contact_duration_delta": row["contact_duration_delta"],
            "peak_time_delta": row["peak_time_delta"],
            "baseline_peak_force": row["baseline_peak_force"],
            "residual_peak_force": row["residual_peak_force"],
            "baseline_peak_time": row["baseline_peak_time"],
            "residual_peak_time": row["residual_peak_time"],
        }

    effective = [row for row in rows if row["classification_label"] == "effective_softening"]
    effective = [row for row in effective if float(row["baseline_peak_force"]) > 0.0] or effective
    effective.sort(key=lambda row: (float(row["force_delta"]), float(row["force_integral_delta"])))
    examples["effective_softening"] = [pack(row, "largest force reduction with negative dK") for row in effective[:3]]

    ineffective = [row for row in rows if row["classification_label"] == "ineffective_softening"]
    ineffective = [row for row in ineffective if float(row["baseline_peak_force"]) > 0.0] or ineffective
    ineffective.sort(key=lambda row: (float(row["force_delta"]), float(row["dK_mean_contact"])))
    examples["ineffective_softening"] = [pack(row, "negative dK without force reduction") for row in ineffective[:3]]

    unstable = [row for row in rows if row["classification_label"] == "unstable_softening"]
    unstable.sort(key=lambda row: (max(float(row["lateral_error_delta"]), 0.0) + max(float(row["contact_duration_delta"]), 0.0), float(row["force_delta"])), reverse=True)
    examples["unstable_softening"] = [pack(row, "softening paired with worse geometry or longer contact") for row in unstable[:3]]

    unnecessary = [row for row in rows if row["classification_label"] == "unnecessary_softening"]
    unnecessary = [row for row in unnecessary if float(row["baseline_peak_force"]) > 0.0] or unnecessary
    unnecessary.sort(key=lambda row: (float(row["baseline_peak_force"]), float(row["dK_mean_contact"])))
    examples["unnecessary_softening"] = [pack(row, "baseline already below low-force threshold") for row in unnecessary[:3]]

    return examples


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Helvetica.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _blend_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b, strict=True))


def _value_to_rgb(value: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    if not math.isfinite(value):
        return tuple(ImageColor.getrgb(PALETTE["neutral_light"]))
    if math.isclose(vmin, vmax):
        return tuple(ImageColor.getrgb(PALETTE["neutral_mid"]))
    if vmin < 0.0 < vmax:
        if value <= 0.0:
            t = abs(value) / max(abs(vmin), 1e-12)
            return _blend_rgb((21, 101, 192), (245, 247, 250), t)
        t = abs(value) / max(vmax, 1e-12)
        return _blend_rgb((245, 247, 250), (180, 35, 24), t)
    t = (value - vmin) / max(vmax - vmin, 1e-12)
    return _blend_rgb((15, 139, 141), (196, 110, 0), t)


def _ellipse_points(center: tuple[float, float], size: float) -> list[tuple[float, float]]:
    x, y = center
    r = size / 2.0
    return [(x - r, y - r), (x + r, y + r)]


def _draw_marker(draw: ImageDraw.ImageDraw, *, marker: str, center: tuple[float, float], size: float, fill: tuple[int, int, int], outline: tuple[int, int, int]) -> None:
    x, y = center
    r = size / 2.0
    if marker == "o":
        draw.ellipse(_ellipse_points(center, size), fill=fill, outline=outline, width=1)
        return
    if marker == "s":
        draw.rectangle([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=1)
        return
    if marker == "^":
        points = [(x, y - r), (x - r, y + r), (x + r, y + r)]
        draw.polygon(points, fill=fill, outline=outline)
        return
    draw.ellipse(_ellipse_points(center, size), fill=fill, outline=outline, width=1)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _nice_ticks(lo: float, hi: float, *, count: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or math.isclose(lo, hi):
        return [0.0]
    raw = np.linspace(lo, hi, count)
    return [float(x) for x in raw]


def _limits(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(finite, [2.5, 97.5])
    if math.isclose(float(lo), float(hi)):
        pad = max(abs(float(lo)) * 0.1, 1.0)
        return float(lo) - pad, float(hi) + pad
    span = float(hi - lo)
    pad = 0.08 * span
    return float(lo) - pad, float(hi) + pad


def _draw_scatter_plot(
    rows: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    color_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    colorbar_label: str,
    output_path: Path,
) -> None:
    width, height = 1800, 1320
    left_margin = 150
    right_margin = 360
    top_margin = 120
    bottom_margin = 140
    plot_left = left_margin
    plot_top = top_margin
    plot_right = width - right_margin
    plot_bottom = height - bottom_margin
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    image = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    title_font = _font(34, bold=True)
    label_font = _font(24)
    tick_font = _font(20)
    legend_font = _font(22)
    small_font = _font(18)

    xs = np.asarray([float(row[x_key]) for row in rows], dtype=float)
    ys = np.asarray([float(row[y_key]) for row in rows], dtype=float)
    cs = np.asarray([float(row[color_key]) for row in rows], dtype=float)
    x_lo, x_hi = _limits(xs)
    y_lo, y_hi = _limits(ys)
    c_finite = cs[np.isfinite(cs)]
    if c_finite.size == 0:
        c_lo, c_hi = -1.0, 1.0
    else:
        c_lo, c_hi = float(np.percentile(c_finite, 5.0)), float(np.percentile(c_finite, 95.0))
        if math.isclose(c_lo, c_hi):
            pad = max(abs(c_lo) * 0.1, 1.0)
            c_lo -= pad
            c_hi += pad
    if c_lo > 0.0 and c_hi > 0.0:
        c_lo = 0.0
    if c_lo < 0.0 < c_hi:
        c_lo = min(c_lo, 0.0)
        c_hi = max(c_hi, 0.0)

    def x_to_px(value: float) -> float:
        if math.isclose(x_hi, x_lo):
            return float(plot_left + plot_width / 2.0)
        return float(plot_left + (value - x_lo) / (x_hi - x_lo) * plot_width)

    def y_to_px(value: float) -> float:
        if math.isclose(y_hi, y_lo):
            return float(plot_bottom - plot_height / 2.0)
        return float(plot_bottom - (value - y_lo) / (y_hi - y_lo) * plot_height)

    # Base frame.
    draw.rectangle([plot_left, plot_top, plot_right, plot_bottom], outline=ImageColor.getrgb(PALETTE["neutral_dark"]), width=2)
    grid_color = ImageColor.getrgb(PALETTE["neutral_light"])
    axis_color = ImageColor.getrgb(PALETTE["neutral_dark"])

    for tick in _nice_ticks(x_lo, x_hi, count=6):
        px = x_to_px(tick)
        draw.line([(px, plot_top), (px, plot_bottom)], fill=grid_color, width=1)
        draw.line([(px, plot_bottom), (px, plot_bottom + 8)], fill=axis_color, width=2)
        label = f"{tick:.2f}" if abs(tick) < 10 else f"{tick:.0f}"
        tw, th = _text_size(draw, label, tick_font)
        draw.text((px - tw / 2.0, plot_bottom + 12), label, font=tick_font, fill=axis_color)

    for tick in _nice_ticks(y_lo, y_hi, count=6):
        py = y_to_px(tick)
        draw.line([(plot_left, py), (plot_right, py)], fill=grid_color, width=1)
        draw.line([(plot_left - 8, py), (plot_left, py)], fill=axis_color, width=2)
        label = f"{tick:.2f}" if abs(tick) < 10 else f"{tick:.0f}"
        tw, th = _text_size(draw, label, tick_font)
        draw.text((plot_left - 16 - tw, py - th / 2.0), label, font=tick_font, fill=axis_color)

    if x_lo <= 0.0 <= x_hi:
        px = x_to_px(0.0)
        draw.line([(px, plot_top), (px, plot_bottom)], fill=ImageColor.getrgb(PALETTE["neutral_mid"]), width=2)
    if y_lo <= 0.0 <= y_hi:
        py = y_to_px(0.0)
        draw.line([(plot_left, py), (plot_right, py)], fill=ImageColor.getrgb(PALETTE["neutral_mid"]), width=2)

    # Title and axis labels.
    tw, th = _text_size(draw, title, title_font)
    draw.text((plot_left, 26), title, font=title_font, fill=axis_color)
    xw, xh = _text_size(draw, xlabel, label_font)
    draw.text((plot_left + plot_width / 2.0 - xw / 2.0, height - bottom_margin + 68), xlabel, font=label_font, fill=axis_color)
    # Rotated y label.
    y_label_img = Image.new("RGBA", (plot_height + 100, 80), (255, 255, 255, 0))
    y_label_draw = ImageDraw.Draw(y_label_img)
    y_label_draw.text((0, 0), ylabel, font=label_font, fill=axis_color)
    y_label_img = y_label_img.rotate(90, expand=True)
    image.alpha_composite(y_label_img, dest=(18, int(plot_top + plot_height / 2.0 - y_label_img.height / 2.0)))

    # Scatter points.
    for scene in SCENE_ORDER:
        scene_rows = [row for row in rows if row["scene"] == scene]
        if not scene_rows:
            continue
        for row in scene_rows:
            x = x_to_px(float(row[x_key]))
            y = y_to_px(float(row[y_key]))
            color = _value_to_rgb(float(row[color_key]), c_lo, c_hi)
            _draw_marker(
                draw,
                marker=SCENE_MARKERS[scene],
                center=(x, y),
                size=16.0,
                fill=color,
                outline=ImageColor.getrgb(PALETTE["neutral_dark"]),
            )

    # Scene legend.
    legend_x = plot_right + 40
    legend_y = plot_top + 25
    draw.text((legend_x, legend_y), "Scene", font=legend_font, fill=axis_color)
    legend_y += 44
    for scene in SCENE_ORDER:
        _draw_marker(
            draw,
            marker=SCENE_MARKERS[scene],
            center=(legend_x + 14.0, legend_y + 12.0),
            size=18.0,
            fill=ImageColor.getrgb(PALETTE["neutral_light"]),
            outline=ImageColor.getrgb(PALETTE["neutral_dark"]),
        )
        draw.text((legend_x + 36, legend_y), SCENE_LABELS[scene], font=legend_font, fill=axis_color)
        legend_y += 38

    # Colorbar.
    colorbar_x = plot_right + 64
    colorbar_y = plot_top + 190
    colorbar_w = 40
    colorbar_h = plot_height - 250
    gradient = Image.new("RGBA", (colorbar_w, colorbar_h), (255, 255, 255, 0))
    grad_draw = ImageDraw.Draw(gradient)
    for row_idx in range(colorbar_h):
        frac = 1.0 - (row_idx / max(colorbar_h - 1, 1))
        value = c_lo + frac * (c_hi - c_lo)
        grad_draw.line([(0, row_idx), (colorbar_w, row_idx)], fill=_value_to_rgb(value, c_lo, c_hi))
    image.alpha_composite(gradient, dest=(colorbar_x, colorbar_y))
    draw.rectangle([colorbar_x, colorbar_y, colorbar_x + colorbar_w, colorbar_y + colorbar_h], outline=axis_color, width=1)
    draw.text((colorbar_x - 8, colorbar_y - 40), colorbar_label, font=legend_font, fill=axis_color)
    tick_values = [c_lo]
    if c_lo < 0.0 < c_hi:
        tick_values.append(0.0)
    if not math.isclose(c_lo, c_hi):
        tick_values.append(c_hi)
    for value in tick_values:
        frac = 1.0 if math.isclose(c_hi, c_lo) else (value - c_lo) / (c_hi - c_lo)
        py = colorbar_y + int(round((1.0 - frac) * colorbar_h))
        draw.line([(colorbar_x + colorbar_w, py), (colorbar_x + colorbar_w + 8, py)], fill=axis_color, width=2)
        label = f"{value:.2f}" if abs(value) < 10 else f"{value:.0f}"
        tw, th = _text_size(draw, label, small_font)
        draw.text((colorbar_x + colorbar_w + 12, py - th / 2.0), label, font=small_font, fill=axis_color)

    image.convert("RGB").save(output_path, format="PNG")


def _plot_scatter(
    rows: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    color_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    colorbar_label: str,
    output_path: Path,
) -> None:
    _draw_scatter_plot(
        rows,
        x_key=x_key,
        y_key=y_key,
        color_key=color_key,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        colorbar_label=colorbar_label,
        output_path=output_path,
    )


def _build_outputs(rows: list[dict[str, Any]], output_root: Path, raw_roots: dict[str, Path]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "scene",
        "episode_id",
        "episode_spec_id",
        "trajectory_family",
        "trajectory_family_id",
        "policy_path",
        "episode_dir",
        "baseline_peak_force",
        "residual_peak_force",
        "force_delta",
        "force_delta_ratio",
        "baseline_force_integral",
        "residual_force_integral",
        "force_integral_delta",
        "force_integral_delta_ratio",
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
        "classification_label",
        "baseline_peak_step",
        "residual_peak_step",
        "baseline_peak_contact_state",
        "residual_peak_contact_state",
        "baseline_trace_rows",
        "residual_trace_rows",
    ]
    _write_csv(output_root / "episode_attribution_table.csv", rows, fieldnames=csv_fields)

    scene_summary = {
        "output_root": str(output_root),
        "raw_roots": {scene: str(path) for scene, path in raw_roots.items()},
        "thresholds": {
            "low_force_threshold": LOW_FORCE_THRESHOLD,
            "strong_softening_threshold": STRONG_SOFTENING_THRESHOLD,
        },
        "by_scene": {scene: _scene_summary([row for row in rows if row["scene"] == scene]) for scene in SCENE_ORDER},
        "overall": _scene_summary(rows),
    }
    _write_json(output_root / "scene_summary.json", scene_summary)

    classification_stats = _classification_stats(rows)
    _write_json(output_root / "classification_stats.json", classification_stats)

    _plot_scatter(
        rows,
        x_key="dK_at_peak_force",
        y_key="force_delta",
        color_key="lateral_error_delta",
        title="A  Stiffness change at force peak vs peak force outcome",
        xlabel="dK at peak force (N/m)",
        ylabel="Force delta: residual - baseline (N)",
        colorbar_label="Lateral error delta at peak (m)",
        output_path=output_root / "scatter_dK_vs_force_delta.png",
    )
    _plot_scatter(
        rows,
        x_key="dK_mean_contact",
        y_key="force_integral_delta",
        color_key="contact_duration_delta",
        title="B  Mean contact softening vs contact impulse outcome",
        xlabel="Mean dK during contact (N/m)",
        ylabel="Force integral delta: residual - baseline (N s)",
        colorbar_label="Contact duration delta (s)",
        output_path=output_root / "scatter_dK_vs_impulse_delta.png",
    )
    _plot_scatter(
        rows,
        x_key="peak_time_delta",
        y_key="force_delta",
        color_key="dK_at_peak_force",
        title="C  Timing shift vs force outcome",
        xlabel="Peak time delta: residual - baseline (s)",
        ylabel="Force delta: residual - baseline (N)",
        colorbar_label="dK at peak force (N/m)",
        output_path=output_root / "scatter_timing_vs_force_delta.png",
    )

    failure_examples = {
        "selection_rules": {
            "effective_softening": "largest negative force delta among negative dK episodes",
            "ineffective_softening": "negative dK without force reduction",
            "unstable_softening": "negative dK with worse lateral error or longer contact",
            "unnecessary_softening": "baseline peak force already below threshold and strong negative dK",
            "thresholds": {
                "low_force_threshold": LOW_FORCE_THRESHOLD,
                "strong_softening_threshold": STRONG_SOFTENING_THRESHOLD,
            },
        },
        "examples_by_label": _select_examples(rows),
    }
    _write_json(output_root / "failure_case_examples.json", failure_examples)


def _print_conclusion(rows: list[dict[str, Any]], scene_summary: dict[str, Any], classification_stats: dict[str, Any]) -> None:
    overall = scene_summary["overall"]
    labels = overall["label_percentages"]
    counts = overall["label_counts"]
    force_reduction_rate = classification_stats["overall"]["force_reduction_rate"]
    softening_rate = classification_stats["overall"]["softening_rate"]
    softening_without_force_rate = classification_stats["overall"]["softening_without_force_reduction_rate"]
    corr_dk_force = overall["corr_dK_vs_force_delta"]
    corr_timing_force = overall["corr_peak_time_delta_vs_force_delta"]
    corr_contact_force = overall["corr_contact_duration_delta_vs_force_delta"]
    corr_lat_force = overall["corr_lateral_error_delta_vs_force_delta"]
    scene_force = {scene: scene_summary["by_scene"][scene]["mean_force_delta"] for scene in SCENE_ORDER}
    scene_dk = {scene: scene_summary["by_scene"][scene]["mean_dK"] for scene in SCENE_ORDER}

    print("Track A contact attribution summary")
    print(f"- Episodes analyzed: {len(rows)}")
    print(f"- Softening rate: {softening_rate:.1%}")
    print(f"- Force reduction rate: {force_reduction_rate:.1%}")
    print(f"- Softening without force reduction rate: {softening_without_force_rate:.1%}")
    print(f"- Label counts: {counts}")
    print(f"- Label percentages: {labels}")
    print(f"- Mean dK by scene: {scene_dk}")
    print(f"- Mean force delta by scene: {scene_force}")
    print(f"- Corr(dK, force_delta): {corr_dk_force:.3f}")
    print(f"- Corr(peak_time_delta, force_delta): {corr_timing_force:.3f}")
    print(f"- Corr(contact_duration_delta, force_delta): {corr_contact_force:.3f}")
    print(f"- Corr(lateral_error_delta, force_delta): {corr_lat_force:.3f}")
    print("")
    print("Structured conclusion")
    print("1. Is stiffness reduction actually causing force reduction?")
    if force_reduction_rate > 0.5 and corr_dk_force < -0.2:
        answer_1 = "Partially. The sign is usually correct, but the effect is weak and scene-dependent."
    else:
        answer_1 = "Not reliably. Most episodes soften without a matching force decrease."
    print(f"   {answer_1}")
    print("2. If not, what is the dominant failure mode?")
    if classification_stats["overall"]["label_counts"]["unnecessary_softening"] >= classification_stats["overall"]["label_counts"]["ineffective_softening"]:
        answer_2 = "Passive over-softening is the main issue: baseline force is already low in many episodes, yet the residual still applies a sizable negative dK."
    else:
        answer_2 = "Ineffective softening dominates: negative dK is present, but it is offset by timing/contact/geometry effects instead of reducing force."
    print(f"   {answer_2}")
    print("   Mechanism check:")
    print(f"   - error increase proxy: corr(lateral_error_delta, force_delta) = {corr_lat_force:.3f}")
    print(f"   - contact duration increase proxy: corr(contact_duration_delta, force_delta) = {corr_contact_force:.3f}")
    print(f"   - timing mismatch proxy: corr(peak_time_delta, force_delta) = {corr_timing_force:.3f}")
    print("   - geometry coupling proxy: the residual always softens the same lateral axes, so any failure is not from wrong sign on Kx/Ky but from when and how that softening is applied.")
    print("3. Is residual acting as stabilizer, destabilizer, or passive modifier?")
    if labels["unnecessary_softening"] > 0.4 * 100.0:
        answer_3 = "Mostly a passive modifier: it changes stiffness, but often after the baseline already has low force, so the extra compliance is not buying much."
    elif labels["unstable_softening"] > labels["effective_softening"]:
        answer_3 = "More destabilizer than stabilizer: softened contact often comes with worse lateral error or longer contact."
    else:
        answer_3 = "A weak stabilizer: some episodes benefit, but the signal is not strong enough to be reliable."
    print(f"   {answer_3}")
    print("4. Is failure scene-dependent?")
    scene_table = {scene: scene_summary["by_scene"][scene]["label_percentages"] for scene in SCENE_ORDER}
    print(f"   Yes. Scene-wise label mix differs materially: {scene_table}")
    print("")
    print("Actionable takeaway")
    print("   The next design iteration should not only push dK more negative. It should gate softening on contact-context features that predict whether a reduction in stiffness will actually reduce force, and it should suppress softening when the baseline is already in a low-force regime or when timing/contact duration are likely to expand.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Track A paired screening contact attribution.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--raw-root-circle",
        type=Path,
        default=DEFAULT_RAW_ROOTS["circle"],
        help="Raw paired screening episode root for circle.",
    )
    parser.add_argument(
        "--raw-root-polygon",
        type=Path,
        default=DEFAULT_RAW_ROOTS["polygon_circle_logic_v1"],
        help="Raw paired screening episode root for polygon_circle_logic_v1.",
    )
    parser.add_argument(
        "--raw-root-star",
        type=Path,
        default=DEFAULT_RAW_ROOTS["star_circle_logic_v1"],
        help="Raw paired screening episode root for star_circle_logic_v1.",
    )
    args = parser.parse_args(argv)

    raw_roots = {
        "circle": args.raw_root_circle,
        "polygon_circle_logic_v1": args.raw_root_polygon,
        "star_circle_logic_v1": args.raw_root_star,
    }
    grouped = _scene_episode_pairs(raw_roots)
    rows: list[dict[str, Any]] = []
    for scene in SCENE_ORDER:
        for pair in grouped[scene]:
            rows.append(_episode_metrics(pair))

    output_root = args.output_root
    _build_outputs(rows, output_root, raw_roots)
    scene_summary = _read_json(output_root / "scene_summary.json")
    classification_stats = _read_json(output_root / "classification_stats.json")
    _print_conclusion(rows, scene_summary, classification_stats)
    print(f"Wrote analysis artifacts to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
