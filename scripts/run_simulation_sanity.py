from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains  # noqa: E402
from stiffness_copilot_mujoco.franka_viewer import load_model  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_stiffness import ResidualSPDStiffnessPolicy  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import geometry_from_config, load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.robustness import get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    EpisodeSummary,
    RolloutConfig,
    RolloutPerturbation,
    run_fixed_stiffness_episode,
)
from stiffness_copilot_mujoco.rollouts.residual_bc import ResidualBCEpisodeSummary, run_residual_bc_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402


GEOMETRIES = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
TRACE_FIELDS = (
    "step",
    "phase",
    "depth",
    "lateral_error",
    "contact",
    "normal_force",
    "position_error",
    "orientation_error",
    "delta_norm",
    "max_abs_commanded_torque",
    "torque_saturated",
)


@dataclass(frozen=True)
class SmokeRequest:
    geometry: str
    setting_id: str
    episodes: int
    repeats: int
    seed: int
    include_residual_bc: bool
    output_dir: Path


def _safe_float(value: Any, default: float = math.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes"}
    return False


def _mujoco_enum_name(enum_cls: Any, value: int) -> str:
    try:
        return enum_cls(int(value)).name
    except Exception:
        return str(int(value))


def _percentile(values: list[float] | np.ndarray, point: float) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return 0.0
    return float(np.percentile(array, point))


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    if window <= 1:
        return values.astype(float, copy=True)
    window = min(window, int(values.size))
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(values, kernel, mode="valid")


def _stats(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "min": float(np.min(array)),
        "mean": float(np.mean(array)),
        "max": float(np.max(array)),
        "p95": float(np.percentile(array, 95.0)),
        "p99": float(np.percentile(array, 99.0)),
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_summary_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _scene_xml_path(config: dict[str, Any]) -> Path:
    output = Path(str(config["scene"]["output"]))
    return output if output.is_absolute() else ROOT / output


def _parse_task_collision_defaults(xml_path: Path) -> dict[str, Any]:
    if not xml_path.exists():
        return {"exists": False}
    root = ET.parse(xml_path).getroot()
    for default in root.findall(".//default"):
        if default.get("class") != "task_collision":
            continue
        geom = default.find("geom")
        if geom is None:
            continue
        return {
            "exists": True,
            "condim": geom.get("condim"),
            "friction": geom.get("friction"),
            "solref": geom.get("solref"),
            "solimp": geom.get("solimp"),
        }
    return {"exists": True, "task_collision_default_found": False}


def _contact_from_config(config: dict[str, Any]) -> dict[str, Any]:
    contact = config.get("contact", {})
    if not isinstance(contact, dict):
        contact = {}
    return {
        "friction": contact.get("friction", [0.9, 0.02, 0.002]),
        "solref": contact.get("solref", [0.004, 1.0]),
        "solimp": contact.get("solimp", [0.95, 0.99, 0.001]),
    }


def _geometry_notes(name: str, config: dict[str, Any]) -> dict[str, Any]:
    peg = config["peg"]
    hole = config["hole"]
    geometry = geometry_from_config(config)
    wall_center_radius = _safe_float(hole.get("wall_center_radius", hole.get("inner_radius")))
    wall_radial_half_thickness = _safe_float(hole.get("wall_radial_half_thickness"))
    inner_radius = _safe_float(hole.get("inner_radius"), wall_center_radius - wall_radial_half_thickness)
    physical_clearance = inner_radius - _safe_float(peg.get("radius", peg.get("outer_radius")))
    shape = str(hole.get("shape", "regular"))
    if name == "circle":
        edge_note = "32 straight wall boxes approximate a circle; no chamfers are declared."
    elif name == "polygon_circle_logic_v1":
        edge_note = "Polygon wall boxes create explicit corners/sharp edge transitions; no chamfers are declared."
    else:
        edge_note = "Star geometry has concave/convex sharp transitions; no chamfers are declared."
    return {
        "peg_shape": str(peg.get("shape")),
        "hole_shape": shape,
        "segments": int(hole.get("segments", geometry.segments)),
        "peg_radius_or_outer_radius_m": _safe_float(peg.get("radius", peg.get("outer_radius"))),
        "hole_inner_radius_m": inner_radius,
        "physical_clearance_m": physical_clearance,
        "completion_lateral_tolerance_m": _safe_float(hole.get("completion_lateral_tolerance"), geometry.radial_clearance),
        "wall_center_radius_m": wall_center_radius,
        "wall_radial_half_thickness_m": wall_radial_half_thickness,
        "wall_tangent_half_length_m": _safe_float(hole.get("wall_tangent_half_length")),
        "wall_half_height_m": _safe_float(hole.get("wall_half_height")),
        "edge_sharpness_note": edge_note,
    }


def _compile_scene(xml_path: Path) -> dict[str, Any]:
    started = time.time()
    try:
        model = load_model(xml_path)
        return {
            "ok": True,
            "xml_path": str(xml_path),
            "elapsed_s": time.time() - started,
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "ngeom": int(model.ngeom),
            "timestep": float(model.opt.timestep),
            "integrator": _mujoco_enum_name(mujoco.mjtIntegrator, int(model.opt.integrator)),
            "solver": _mujoco_enum_name(mujoco.mjtSolver, int(model.opt.solver)),
            "iterations": int(model.opt.iterations),
            "ls_iterations": int(model.opt.ls_iterations),
            "impratio": float(model.opt.impratio),
        }
    except Exception as exc:
        return {"ok": False, "xml_path": str(xml_path), "error": repr(exc), "elapsed_s": time.time() - started}


def inspect_geometry(name: str) -> dict[str, Any]:
    spec = get_scene_spec(name)
    config = load_scene_config(spec.config_path)
    xml_path = _scene_xml_path(config)
    suspicious = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "models" / "scenes").glob(f"tmp_{name}*"))
    if name == "star_circle_logic_v1":
        suspicious.extend(
            sorted(
                str(path.relative_to(ROOT))
                for path in (ROOT / "models" / "scenes").glob("tmp_star_*")
                if str(path.relative_to(ROOT)) not in suspicious
            )
        )
    return {
        "name": name,
        "scene_spec": {
            "config_path": str(spec.config_path),
            "base_profile": spec.base_profile,
            "active_group_names": list(spec.active_group_names),
            "residual_bound": float(spec.residual_bound),
        },
        "config_path": str(spec.config_path),
        "xml_path": str(xml_path),
        "xml_exists": xml_path.exists(),
        "contact_config": _contact_from_config(config),
        "geometry": _geometry_notes(name, config),
        "xml_task_collision_default": _parse_task_collision_defaults(xml_path),
        "compile": _compile_scene(xml_path),
        "suspicious_scene_files": suspicious,
    }


def _trace_row_from_callback(step: int, phase: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": int(step),
        "phase": str(phase),
        "depth": _safe_float(metrics.get("depth")),
        "lateral_error": _safe_float(metrics.get("lateral_error")),
        "contact": bool(metrics.get("in_contact", False)),
        "normal_force": _safe_float(metrics.get("normal_force"), 0.0),
        "position_error": _safe_float(metrics.get("position_error")),
        "orientation_error": _safe_float(metrics.get("orientation_error")),
        "delta_norm": math.nan,
        "max_abs_commanded_torque": _safe_float(metrics.get("max_abs_commanded_torque")),
        "torque_saturated": bool(metrics.get("torque_saturated", False)),
    }


def _normalize_trace(summary: EpisodeSummary, trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in trace:
        rows.append(
            {
                "step": int(item.get("step", 0)),
                "phase": str(item.get("phase", "")),
                "depth": _safe_float(item.get("depth")),
                "lateral_error": _safe_float(item.get("lateral_error")),
                "contact": bool(item.get("contact", item.get("in_contact", False))),
                "normal_force": _safe_float(item.get("normal_force"), 0.0),
                "position_error": _safe_float(item.get("position_error")),
                "orientation_error": _safe_float(item.get("orientation_error")),
                "delta_norm": _safe_float(item.get("delta_norm")),
                "max_abs_commanded_torque": _safe_float(
                    item.get("max_abs_commanded_torque", summary.max_abs_commanded_torque)
                ),
                "torque_saturated": bool(item.get("torque_saturated", False)),
            }
        )
    return rows


def _force_trace_metrics(trace: list[dict[str, Any]], summary: EpisodeSummary) -> dict[str, Any]:
    forces = np.asarray([_safe_float(row.get("normal_force"), 0.0) for row in trace], dtype=float)
    forces = np.where(np.isfinite(forces), forces, 0.0)
    contact_forces = np.asarray(
        [_safe_float(row.get("normal_force"), 0.0) for row in trace if _as_bool(row.get("contact")) or _safe_float(row.get("normal_force"), 0.0) > 0.0],
        dtype=float,
    )
    raw_max = float(np.max(forces)) if forces.size else 0.0
    p95_all = _percentile(forces, 95.0)
    p99_all = _percentile(forces, 99.0)
    p95_contact = _percentile(contact_forces, 95.0)
    p99_contact = _percentile(contact_forces, 99.0)
    filtered_5 = float(np.max(_moving_average(forces, 5))) if forces.size else 0.0
    filtered_25 = float(np.max(_moving_average(forces, 25))) if forces.size else 0.0
    max_index = int(np.argmax(forces)) if forces.size else -1
    raw_over_p99_contact = raw_max / p99_contact if p99_contact > 1e-12 else 0.0
    raw_over_filtered_5 = raw_max / filtered_5 if filtered_5 > 1e-12 else 0.0
    raw_over_filtered_25 = raw_max / filtered_25 if filtered_25 > 1e-12 else 0.0
    before_depth = _window_depth_delta(trace, max_index, -50, 0)
    after_depth = _window_depth_delta(trace, max_index, 0, 50)
    return {
        "trace_length": len(trace),
        "raw_max_force": raw_max,
        "summary_max_force": float(summary.max_normal_force),
        "p95_force_all_steps": p95_all,
        "p99_force_all_steps": p99_all,
        "p95_force_contact_only": p95_contact,
        "p99_force_contact_only": p99_contact,
        "filtered_max_force_window_5": filtered_5,
        "filtered_max_force_window_25": filtered_25,
        "raw_over_p99_contact": raw_over_p99_contact,
        "raw_over_filtered_5": raw_over_filtered_5,
        "raw_over_filtered_25": raw_over_filtered_25,
        "max_force_step": int(trace[max_index]["step"]) if 0 <= max_index < len(trace) else -1,
        "max_force_phase": str(trace[max_index].get("phase", "")) if 0 <= max_index < len(trace) else "",
        "depth_delta_50_steps_before_peak": before_depth,
        "depth_delta_50_steps_after_peak": after_depth,
        "contact_sample_count": int(contact_forces.size),
        "nonzero_force_sample_count": int(np.sum(forces > 0.0)),
    }


def _window_depth_delta(trace: list[dict[str, Any]], center_index: int, start_offset: int, end_offset: int) -> float:
    if not trace or center_index < 0:
        return 0.0
    start = max(0, center_index + start_offset)
    end = min(len(trace) - 1, center_index + end_offset)
    if start >= end:
        return 0.0
    return _safe_float(trace[end].get("depth"), 0.0) - _safe_float(trace[start].get("depth"), 0.0)


def _summary_metrics(
    *,
    geometry: str,
    setting_id: str,
    repeat: int,
    policy_name: str,
    summary: EpisodeSummary,
    trace: list[dict[str, Any]],
    elapsed_s: float,
) -> dict[str, Any]:
    force_metrics = _force_trace_metrics(trace, summary)
    row = {
        "geometry": geometry,
        "setting_id": setting_id,
        "repeat": repeat,
        "policy": policy_name,
        "episode_id": int(summary.episode_id),
        "success": bool(summary.completion_like),
        "final_depth": float(summary.final_depth),
        "final_lateral_error": float(summary.final_lateral_error),
        "contact_detected": bool(summary.contact_detected),
        "contact_onset_step": int(summary.contact_onset_step),
        "steps": int(summary.steps),
        "mean_normal_force_contact": float(summary.mean_normal_force_contact),
        "max_tangential_force": float(summary.max_tangential_force),
        "max_penetration_depth": float(summary.max_penetration_depth),
        "max_abs_commanded_torque": float(summary.max_abs_commanded_torque),
        "torque_saturation_count": int(summary.torque_saturation_count),
        "depth_progress_after_contact": float(summary.depth_progress_after_contact),
        "elapsed_s": elapsed_s,
        "perturbation": summary.perturbation,
    }
    if isinstance(summary, ResidualBCEpisodeSummary):
        row.update(
            {
                "mean_delta_norm": float(summary.mean_delta_norm),
                "max_delta_norm": float(summary.max_delta_norm),
                "min_stiffness_eig": float(summary.min_stiffness_eig),
                "max_stiffness_eig": float(summary.max_stiffness_eig),
            }
        )
    row.update(force_metrics)
    return row


def _write_trace(path: Path, trace: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    rows = []
    for row in trace:
        out = {field: row.get(field, "") for field in TRACE_FIELDS}
        out.update(metadata)
        rows.append(out)
    _write_csv(path, rows, fields=list(metadata.keys()) + list(TRACE_FIELDS))


def _load_mid_high_gains(geometry: str):
    spec = get_scene_spec(geometry)
    profile = spec.base_profile
    loaded_profile, gains = load_task_space_impedance_gains(ROOT / "configs" / "controllers" / "fixed_impedance.yaml", profile)
    return loaded_profile, gains


def run_fixed_trace(
    *,
    geometry: str,
    setting_id: str,
    seed: int,
    episode_id: int,
    repeat: int,
    perturbation: RolloutPerturbation,
    output_dir: Path,
) -> tuple[EpisodeSummary, dict[str, Any]]:
    spec = get_scene_spec(geometry)
    profile, gains = _load_mid_high_gains(geometry)
    config = RolloutConfig(config_path=spec.config_path, gain_config_path=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    trace: list[dict[str, Any]] = []

    def callback(step: int, phase: str, model: mujoco.MjModel, data: mujoco.MjData, metrics: dict[str, Any]) -> None:
        _ = model, data
        trace.append(_trace_row_from_callback(step, phase, metrics))

    started = time.time()
    summary = run_fixed_stiffness_episode(
        baseline="mid_high_base",
        seed=seed,
        xy_offset=np.zeros(2, dtype=float),
        config=config,
        episode_id=episode_id,
        gains=gains,
        profile=profile,
        perturbation=perturbation,
        step_callback=callback,
    )
    elapsed_s = time.time() - started
    normalized = _normalize_trace(summary, trace)
    metadata = {
        "geometry": geometry,
        "setting_id": setting_id,
        "policy": "mid_high_base",
        "repeat": repeat,
        "episode_id": episode_id,
    }
    _write_trace(output_dir / "traces" / f"{geometry}_mid_high_base_repeat{repeat}_episode{episode_id}.csv", normalized, metadata)
    return summary, _summary_metrics(
        geometry=geometry,
        setting_id=setting_id,
        repeat=repeat,
        policy_name="mid_high_base",
        summary=summary,
        trace=normalized,
        elapsed_s=elapsed_s,
    )


def run_residual_bc_trace(
    *,
    geometry: str,
    setting_id: str,
    seed: int,
    episode_id: int,
    repeat: int,
    perturbation: RolloutPerturbation,
    policy: ResidualSPDStiffnessPolicy,
    policy_path: Path,
    output_dir: Path,
) -> tuple[ResidualBCEpisodeSummary, dict[str, Any]]:
    spec = get_scene_spec(geometry)
    config = RolloutConfig(config_path=spec.config_path, gain_config_path=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    started = time.time()
    summary = run_residual_bc_episode(
        policy=policy,
        policy_path=policy_path,
        seed=seed,
        xy_offset=np.zeros(2, dtype=float),
        config=config,
        episode_id=episode_id,
        base_profile=spec.base_profile,
        perturbation=perturbation,
    )
    elapsed_s = time.time() - started
    trace = _normalize_trace(summary, summary.full_trace)
    metadata = {
        "geometry": geometry,
        "setting_id": setting_id,
        "policy": "residual_bc",
        "repeat": repeat,
        "episode_id": episode_id,
    }
    _write_trace(output_dir / "traces" / f"{geometry}_residual_bc_repeat{repeat}_episode{episode_id}.csv", trace, metadata)
    return summary, _summary_metrics(
        geometry=geometry,
        setting_id=setting_id,
        repeat=repeat,
        policy_name="residual_bc",
        summary=summary,
        trace=trace,
        elapsed_s=elapsed_s,
    )


def _determinism_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((str(row["geometry"]), str(row["policy"]), int(row["episode_id"])), []).append(row)
    numeric_fields = ("raw_max_force", "final_depth", "final_lateral_error", "trace_length", "steps", "p99_force_contact_only")
    for (geometry, policy, episode_id), selected in sorted(by_key.items()):
        selected = sorted(selected, key=lambda item: int(item["repeat"]))
        if len(selected) < 2:
            continue
        base = selected[0]
        out: dict[str, Any] = {
            "geometry": geometry,
            "policy": policy,
            "episode_id": episode_id,
            "repeat_count": len(selected),
            "success_consistent": all(bool(item["success"]) == bool(base["success"]) for item in selected),
            "max_abs_success_delta": max(abs(float(bool(item["success"])) - float(bool(base["success"]))) for item in selected),
        }
        for field in numeric_fields:
            base_value = _safe_float(base.get(field), 0.0)
            out[f"max_abs_delta_{field}"] = max(abs(_safe_float(item.get(field), 0.0) - base_value) for item in selected)
        result.append(out)
    return result


def _aggregate_policy_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for policy in sorted({str(row["policy"]) for row in rows}):
        selected = [row for row in rows if str(row["policy"]) == policy]
        result[policy] = {
            "runs": len(selected),
            "success_rate": float(np.mean([bool(row["success"]) for row in selected])) if selected else 0.0,
            "raw_max_force": _stats([_safe_float(row["raw_max_force"]) for row in selected]),
            "p95_force_contact_only": _stats([_safe_float(row["p95_force_contact_only"]) for row in selected]),
            "p99_force_contact_only": _stats([_safe_float(row["p99_force_contact_only"]) for row in selected]),
            "filtered_max_force_window_5": _stats([_safe_float(row["filtered_max_force_window_5"]) for row in selected]),
            "filtered_max_force_window_25": _stats([_safe_float(row["filtered_max_force_window_25"]) for row in selected]),
            "raw_over_p99_contact": _stats([_safe_float(row["raw_over_p99_contact"]) for row in selected]),
            "raw_over_filtered_5": _stats([_safe_float(row["raw_over_filtered_5"]) for row in selected]),
            "raw_over_filtered_25": _stats([_safe_float(row["raw_over_filtered_25"]) for row in selected]),
            "final_depth": _stats([_safe_float(row["final_depth"]) for row in selected]),
            "trace_length": _stats([_safe_float(row["trace_length"]) for row in selected]),
            "torque_saturation_count": _stats([_safe_float(row["torque_saturation_count"]) for row in selected]),
        }
    return result


def run_smoke(request: SmokeRequest, *, policy_path: Path | None) -> dict[str, Any]:
    request.output_dir.mkdir(parents=True, exist_ok=True)
    preset = get_robustness_preset(request.geometry)
    perturbations = sample_robustness_perturbations(
        scene=request.geometry,
        episodes=request.episodes,
        seed=request.seed,
        preset=preset,
    )
    residual_policy: ResidualSPDStiffnessPolicy | None = None
    residual_policy_status: dict[str, Any] = {"requested": request.include_residual_bc}
    if request.include_residual_bc and policy_path is not None:
        try:
            residual_policy = ResidualSPDStiffnessPolicy.load(policy_path)
            residual_policy_status.update({"loaded": True, "policy_path": str(policy_path)})
        except Exception as exc:
            residual_policy_status.update({"loaded": False, "policy_path": str(policy_path), "error": repr(exc)})
    elif request.include_residual_bc:
        residual_policy_status.update({"loaded": False, "reason": "no policy path supplied"})

    run_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for repeat in range(request.repeats):
        for episode_id, perturbation in enumerate(perturbations):
            fixed_summary, fixed_row = run_fixed_trace(
                geometry=request.geometry,
                setting_id=request.setting_id,
                seed=request.seed,
                episode_id=episode_id,
                repeat=repeat,
                perturbation=perturbation,
                output_dir=request.output_dir,
            )
            run_rows.append(fixed_row)
            summary_rows.append(fixed_summary.to_dict())
            print(
                f"geometry={request.geometry} policy=mid_high_base repeat={repeat} episode={episode_id} "
                f"success={fixed_summary.completion_like} force={fixed_summary.max_normal_force:.3f}"
            )
            if residual_policy is not None and policy_path is not None:
                residual_summary, residual_row = run_residual_bc_trace(
                    geometry=request.geometry,
                    setting_id=request.setting_id,
                    seed=request.seed,
                    episode_id=episode_id,
                    repeat=repeat,
                    perturbation=perturbation,
                    policy=residual_policy,
                    policy_path=policy_path,
                    output_dir=request.output_dir,
                )
                run_rows.append(residual_row)
                summary_rows.append(residual_summary.to_dict())
                print(
                    f"geometry={request.geometry} policy=residual_bc repeat={repeat} episode={episode_id} "
                    f"success={residual_summary.completion_like} force={residual_summary.max_normal_force:.3f}"
                )

    determinism = _determinism_rows(run_rows)
    aggregate = _aggregate_policy_rows(run_rows)
    _write_csv(request.output_dir / "episode_force_metrics.csv", _csv_ready_rows(run_rows))
    _write_csv(request.output_dir / "determinism.csv", determinism)
    _write_json(request.output_dir / "aggregate_force_metrics.json", aggregate)
    _write_json(
        request.output_dir / "run_config.json",
        {
            "geometry": request.geometry,
            "setting_id": request.setting_id,
            "robustness_preset": preset.to_metadata(),
            "episodes": request.episodes,
            "repeats": request.repeats,
            "seed": request.seed,
            "include_residual_bc": residual_policy_status,
            "policies_run": sorted({str(row["policy"]) for row in run_rows}),
            "no_training": True,
            "purpose": "simulation_sanity_smoke",
        },
    )
    with (request.output_dir / "summary.jsonl").open("w", encoding="utf-8") as handle:
        for row in summary_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _maybe_write_plots(request.output_dir, run_rows)
    return {
        "output_dir": str(request.output_dir),
        "run_rows": run_rows,
        "determinism": determinism,
        "aggregate": aggregate,
        "residual_policy_status": residual_policy_status,
    }


def _csv_ready_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ready: list[dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        out["success"] = int(bool(out.get("success")))
        out["contact_detected"] = int(bool(out.get("contact_detected")))
        out["perturbation"] = json.dumps(out.get("perturbation"), sort_keys=True)
        ready.append(out)
    return ready


def _maybe_write_plots(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / "matplotlib-cache"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not rows:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    policies = sorted({str(row["policy"]) for row in rows})
    labels = []
    raw = []
    p99 = []
    filtered = []
    for policy in policies:
        selected = [row for row in rows if str(row["policy"]) == policy]
        labels.append(policy)
        raw.append(float(np.mean([_safe_float(row["raw_max_force"]) for row in selected])))
        p99.append(float(np.mean([_safe_float(row["p99_force_contact_only"]) for row in selected])))
        filtered.append(float(np.mean([_safe_float(row["filtered_max_force_window_5"]) for row in selected])))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    width = 0.25
    ax.bar(x - width, raw, width, label="raw max")
    ax.bar(x, p99, width, label="contact p99")
    ax.bar(x + width, filtered, width, label="5-step filtered max")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Normal force (N)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "force_metric_comparison.png", dpi=180)
    plt.close(fig)

    trace_dir = output_dir / "traces"
    sample_files = sorted(trace_dir.glob("*repeat0_episode0.csv"))
    for trace_path in sample_files:
        trace_rows = []
        with trace_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                trace_rows.append(row)
        if not trace_rows:
            continue
        steps = np.asarray([_safe_float(row["step"], 0.0) for row in trace_rows], dtype=float)
        force = np.asarray([_safe_float(row["normal_force"], 0.0) for row in trace_rows], dtype=float)
        depth = np.asarray([_safe_float(row["depth"], 0.0) for row in trace_rows], dtype=float)
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=True)
        axes[0].plot(steps, force)
        axes[0].set_ylabel("normal force")
        axes[0].grid(True, alpha=0.25)
        axes[1].plot(steps, depth)
        axes[1].set_ylabel("depth")
        axes[1].set_xlabel("step")
        axes[1].grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{trace_path.stem}_force_depth.png", dpi=180)
        plt.close(fig)


def inspect_policies() -> dict[str, Any]:
    residual_bc = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "artifacts" / "models" / "residual_bc").glob("*.npz"))
    rrl_candidates = sorted(
        str(path.relative_to(ROOT))
        for path in (ROOT / "artifacts").glob("**/*")
        if path.is_file() and ("rrl" in path.name.lower() or "residual_rl" in path.name.lower())
    )
    return {
        "residual_bc_policy_files": residual_bc,
        "residual_rrl_policy_candidates": rrl_candidates,
        "residual_rrl_policy_found": bool(rrl_candidates),
    }


def inspect_historical_eval(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"provided": False}
    result: dict[str, Any] = {"provided": True, "path": str(path), "exists": path.exists()}
    if not path.exists():
        return result
    for name in ("aggregate.json", "worst_episodes.json", "run_config.json"):
        file_path = path / name
        if file_path.exists():
            result[name.removesuffix(".json")] = _read_json(file_path)
    pareto = path / "pareto.csv"
    if pareto.exists():
        with pareto.open("r", encoding="utf-8") as handle:
            result["pareto_rows"] = list(csv.DictReader(handle))
    summary_rows = _load_summary_jsonl(path / "summary.jsonl")
    result["summary_row_count"] = len(summary_rows)
    result["has_residual_full_trace"] = any(row.get("baseline") == "residual_bc" and bool(row.get("full_trace")) for row in summary_rows)
    return result


def sensitivity_status() -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason": (
            "Strictly non-invasive artifact-local variants would require either duplicating scene-generation logic "
            "or changing the existing renderer, because the current renderer writes generated Panda XML under "
            "models/generated while rendering even artifact-local scene XML copies."
        ),
        "future_parameters_to_sweep": [
            "configs/scenes/residual_bc/{circle,polygon_circle_logic_v1,star_circle_logic_v1}.yaml contact.friction",
            "configs/scenes/residual_bc/{circle,polygon_circle_logic_v1,star_circle_logic_v1}.yaml contact.solref",
            "configs/scenes/residual_bc/{circle,polygon_circle_logic_v1,star_circle_logic_v1}.yaml contact.solimp",
            "configs/scenes/residual_bc/{circle,polygon_circle_logic_v1,star_circle_logic_v1}.yaml hole.wall_center_radius / inner_radius / clearance_delta",
            "models/generated/panda_with_peg_*_torque.xml option.integrator / timestep / solver / iterations",
        ],
        "constraint": "No original configs/XML or core scene-generation logic were modified for sensitivity variants.",
    }


def readiness_from_static_and_smoke(static: dict[str, Any], smoke: dict[str, Any] | None) -> dict[str, Any]:
    compile_ok = bool(static.get("compile", {}).get("ok"))
    smoke_ok = bool(smoke and smoke.get("run_rows"))
    concerns = []
    geometry = static.get("geometry", {})
    if _safe_float(geometry.get("physical_clearance_m"), 0.0) <= 0.001:
        concerns.append("tight nominal physical clearance at or below 1 mm")
    if static.get("name") in {"polygon_circle_logic_v1", "star_circle_logic_v1"}:
        concerns.append(str(geometry.get("edge_sharpness_note", "sharp geometry without chamfers")))
    if static.get("suspicious_scene_files"):
        concerns.append("temporary/suspicious scene XML files are present")
    return {
        "static_status": "ok" if static.get("xml_exists") else "missing_xml",
        "compile_status": "ok" if compile_ok else "failed",
        "smoke_status": "ok" if smoke_ok else "not_run_or_failed",
        "obvious_contact_config_concerns": concerns,
        "ready_for_later_track_extension": bool(compile_ok and (static.get("name") == "circle" or smoke_ok)),
        "note": (
            "Readiness only; geometry-swap smoke metrics are not part of the Module 1 force decision."
            if static.get("name") in {"polygon_circle_logic_v1", "star_circle_logic_v1"}
            else "Primary dynamic benchmark for Module 1."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run scoped simulation-sanity diagnostics for thesis Module 1.")
    parser.add_argument("--scene", choices=scene_names(), default="circle")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", type=Path, default=ROOT / "artifacts" / "models" / "residual_bc" / "circle_medium_200ep_policy.npz")
    parser.add_argument("--historical-eval", type=Path, default=ROOT / "artifacts" / "evaluations" / "residual_bc_pareto" / "circle_medium_200ep_pareto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "evaluations" / "simulation_sanity" / "circle_calibrated_v1_seed0_smoke",
    )
    parser.add_argument("--notes-root", type=Path, default=ROOT.parent / "Notes" / "thesis")
    parser.add_argument(
        "--geometry-smoke",
        action="store_true",
        help="Run 1-episode nominal fixed-controller smoke for polygon_circle_logic_v1 and star_circle_logic_v1.",
    )
    args = parser.parse_args(argv)

    if args.episodes <= 0 or args.repeats <= 0:
        raise SystemExit("--episodes and --repeats must be positive.")
    if args.scene != "circle":
        raise SystemExit("Module 1 primary dynamic benchmark must remain circle.")

    circle_preset = get_robustness_preset("circle")
    static = {name: inspect_geometry(name) for name in GEOMETRIES}
    policies = inspect_policies()
    historical = inspect_historical_eval(args.historical_eval)

    primary_request = SmokeRequest(
        geometry="circle",
        setting_id=circle_preset.setting_id,
        episodes=args.episodes,
        repeats=args.repeats,
        seed=args.seed,
        include_residual_bc=args.policy.exists(),
        output_dir=args.output_dir,
    )
    circle_smoke = run_smoke(primary_request, policy_path=args.policy if args.policy.exists() else None)

    geometry_smokes: dict[str, Any] = {}
    if args.geometry_smoke:
        for geometry in ("polygon_circle_logic_v1", "star_circle_logic_v1"):
            geometry_preset = get_robustness_preset(geometry)
            smoke_dir = ROOT / "artifacts" / "evaluations" / "simulation_sanity" / f"{geometry}_seed0_smoke"
            request = SmokeRequest(
                geometry=geometry,
                setting_id=geometry_preset.setting_id,
                episodes=1,
                repeats=1,
                seed=args.seed,
                include_residual_bc=False,
                output_dir=smoke_dir,
            )
            try:
                geometry_smokes[geometry] = run_smoke(request, policy_path=None)
            except Exception as exc:
                geometry_smokes[geometry] = {"output_dir": str(smoke_dir), "error": repr(exc), "run_rows": []}
                _write_json(smoke_dir / "smoke_error.json", geometry_smokes[geometry])

    readiness = {
        name: readiness_from_static_and_smoke(static[name], circle_smoke if name == "circle" else geometry_smokes.get(name))
        for name in GEOMETRIES
    }
    inventory = {
        "generated_at_epoch_s": time.time(),
        "project_root": str(ROOT),
        "module": "Module 1 - Simulation Sanity and Force Metric Decision",
        "scope": {
            "circle_dynamic_benchmark": True,
            "geometry_swap_readiness_only": True,
            "no_training": True,
            "no_long_evaluation": True,
            "no_reward_algorithm_observation_policy_controller_changes": True,
        },
        "inputs": {
            "primary_scene": args.scene,
            "primary_setting_id": circle_preset.setting_id,
            "episodes": args.episodes,
            "repeats": args.repeats,
            "seed": args.seed,
            "policy": str(args.policy),
            "historical_eval": str(args.historical_eval),
        },
        "source_files_inspected": [
            "configs/scenes/residual_bc/circle.yaml",
            "configs/scenes/residual_bc/polygon_circle_logic_v1.yaml",
            "configs/scenes/residual_bc/star_circle_logic_v1.yaml",
            "models/scenes/residual_bc_circle.xml",
            "models/generated/panda_with_peg_residual_bc_polygon_circle_logic_v1_torque.xml",
            "models/generated/panda_with_peg_residual_bc_star_circle_logic_v1_torque.xml",
            "models/generated/panda_with_peg_residual_bc_circle_torque.xml",
            "src/stiffness_copilot_mujoco/rollouts/fixed_impedance.py",
            "src/stiffness_copilot_mujoco/rollouts/residual_bc.py",
            "src/stiffness_copilot_mujoco/evaluation/residual_bc.py",
            "src/stiffness_copilot_mujoco/evaluation/residual_rrl.py",
            "src/stiffness_copilot_mujoco/contact/state.py",
            "src/stiffness_copilot_mujoco/robustness.py",
            "src/stiffness_copilot_mujoco/sim/scene.py",
        ],
        "static_geometry": static,
        "policy_inventory": policies,
        "historical_eval": historical,
        "sensitivity": sensitivity_status(),
        "circle_smoke": {
            "output_dir": circle_smoke["output_dir"],
            "aggregate": circle_smoke["aggregate"],
            "determinism": circle_smoke["determinism"],
            "residual_policy_status": circle_smoke["residual_policy_status"],
            "run_row_count": len(circle_smoke["run_rows"]),
        },
        "geometry_smokes": {
            name: {
                "output_dir": result.get("output_dir"),
                "aggregate": result.get("aggregate"),
                "determinism": result.get("determinism"),
                "error": result.get("error"),
                "run_row_count": len(result.get("run_rows", [])),
            }
            for name, result in geometry_smokes.items()
        },
        "geometry_readiness": readiness,
        "commands_run_by_script": {
            "primary_smoke": (
                "PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_simulation_sanity.py "
                f"--scene circle --episodes {args.episodes} --repeats {args.repeats} "
                f"--seed {args.seed} --policy {args.policy} --historical-eval {args.historical_eval} "
                f"--output-dir {args.output_dir} --geometry-smoke"
            ),
        },
    }
    inventory_path = args.notes_root / "simulation_sanity_inventory.json"
    _write_json(inventory_path, inventory)
    _write_json(args.output_dir / "simulation_sanity_inventory_copy.json", inventory)
    print(f"wrote inventory: {inventory_path}")
    print(f"wrote circle artifacts: {args.output_dir}")
    for geometry, result in geometry_smokes.items():
        print(f"wrote {geometry} artifacts: {result.get('output_dir')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
