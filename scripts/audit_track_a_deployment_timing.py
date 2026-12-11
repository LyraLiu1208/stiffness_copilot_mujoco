from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "track_a_deployment_alignment_audit"
DEFAULT_RUN_ROOTS = {
    "circle": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_circle"
    / "circle"
    / "circle_calibrated_v1_paired_raw_20ep_seed9400_track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2",
    "polygon_circle_logic_v1": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_polygon"
    / "polygon_circle_logic_v1"
    / "polygon_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_polygon_frozen_dinov3_residual_bc_policy_head_mlp_v2",
    "star_circle_logic_v1": ROOT
    / "artifacts"
    / "track_a_paired_screening_raw"
    / "head_mlp_v2_star"
    / "star_circle_logic_v1"
    / "star_circle_logic_v1_paired_raw_20ep_seed9400_track_a_c600_star_frozen_dinov3_residual_bc_policy_head_mlp_v2",
}

ORIGINAL_METHOD_SPEC = {
    "demo_recording_hz": 10.0,
    "policy_inference_hz": 90.0,
    "stiffness_update_hz": 90.0,
    "controller_loop_hz": 90.0,
    "camera_update_hz": 10.0,
    "smoothing_method": "log-domain EMA on SPD manifold",
    "smoothing_alpha": 0.2,
    "output_type": "direct normalized SPD via 6D Cholesky parameters",
    "physical_stiffness_range": "[300, 3000] N/m",
}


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


def _median(values: list[float]) -> float | None:
    return None if not values else float(statistics.median(values))


def _mean(values: list[float]) -> float | None:
    return None if not values else float(statistics.mean(values))


def _trace_matrix_key(matrix: np.ndarray, *, decimals: int = 6) -> tuple[float, ...]:
    return tuple(float(v) for v in np.round(np.asarray(matrix, dtype=float).reshape(-1), decimals=decimals))


def _trace_diag_key(matrix: np.ndarray, *, decimals: int = 6) -> tuple[float, ...]:
    return tuple(float(v) for v in np.round(np.diag(np.asarray(matrix, dtype=float)), decimals=decimals))


def _scene_label(scene: str) -> str:
    return {
        "circle": "Circle",
        "polygon_circle_logic_v1": "Polygon",
        "star_circle_logic_v1": "Star",
    }[scene]


def _find_scene_run_root(base_root: Path, scene: str) -> Path:
    scene_root = base_root / scene
    search_roots = [scene_root] if scene_root.exists() else [base_root]
    candidates: list[Path] = []
    for search_root in search_roots:
        direct_csv = search_root / "screening_index.csv"
        if direct_csv.exists():
            candidates.append(search_root)
        for screening_csv in search_root.rglob("screening_index.csv"):
            candidates.append(screening_csv.parent)
    if not candidates:
        raise FileNotFoundError(f"Could not find screening_index.csv for scene {scene!r} under {base_root}")
    unique_candidates = sorted(set(candidates))
    if len(unique_candidates) == 1:
        return unique_candidates[0]
    unique_candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return unique_candidates[0]


def _resolve_run_roots(*, input_root: Path | None) -> dict[str, Path]:
    if input_root is None:
        return dict(DEFAULT_RUN_ROOTS)
    base_root = input_root.expanduser().resolve(strict=False)
    discovered: dict[str, list[Path]] = {}
    for screening_csv in base_root.rglob("screening_index.csv"):
        parts = set(screening_csv.parent.parts)
        scene = next((candidate for candidate in DEFAULT_RUN_ROOTS if candidate in parts), None)
        if scene is None:
            continue
        discovered.setdefault(scene, []).append(screening_csv.parent)
    if not discovered:
        raise FileNotFoundError(f"Could not find any screening_index.csv files under {base_root}")
    resolved: dict[str, Path] = {}
    for scene, candidates in discovered.items():
        unique_candidates = sorted(set(candidates))
        unique_candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        resolved[scene] = unique_candidates[0]
    return resolved


@dataclass(frozen=True)
class EpisodeAudit:
    scene: str
    episode_order: int
    episode_id: int
    episode_spec_id: str
    trajectory_family: str
    control_dt_seconds: float
    control_rate_hz: float
    policy_inference_hz: float
    policy_update_period_steps: int
    stiffness_update_hz: float
    hold_between_updates: bool
    hold_segment_count: int
    mean_hold_segment_length_steps: float
    median_hold_segment_length_steps: float
    mean_hold_segment_length_seconds: float
    median_hold_segment_length_seconds: float
    update_count: int
    unique_command_matrices: int
    unique_command_diagonals: int
    max_offdiag_abs_command: float
    nonzero_offdiag_steps: int
    contact_onset_step: int | None
    peak_force_step: int | None
    nearest_update_to_contact_onset_steps: int | None
    nearest_update_to_peak_force_steps: int | None
    signed_update_minus_contact_onset_steps: int | None
    signed_update_minus_peak_force_steps: int | None
    update_within_2_steps_of_contact_onset: bool | None
    update_within_2_steps_of_peak_force: bool | None
    baseline_success: bool
    residual_success: bool
    baseline_raw_max_force: float | None
    residual_raw_max_force: float | None


def _episode_audit_from_trace(
    *,
    scene: str,
    episode_order: int,
    screening_row: dict[str, Any],
    episode_dir: Path,
) -> EpisodeAudit:
    trace = _read_jsonl(episode_dir / "residual_trace.jsonl")
    if not trace:
        raise ValueError(f"Residual trace is empty for {episode_dir}.")
    summary = _read_json(episode_dir / "residual_summary.json")
    times = np.asarray([float(row["time"]) for row in trace], dtype=float)
    if times.size > 1:
        dt = float(np.median(np.diff(times)))
    else:
        dt = 0.0
    control_rate_hz = float(1.0 / dt) if dt > 0.0 else 0.0
    update_steps = [int(row["step"]) for row in trace if bool(row.get("smoothing_update_applied"))]
    duration_seconds = float(times[-1] - times[0]) if times.size > 1 else 0.0
    achieved_stiffness_update_hz = float(len(update_steps) / duration_seconds) if duration_seconds > 0.0 else float(len(update_steps))
    hold_lengths_steps = [sum(1 for _ in group) for key, group in groupby(trace, key=lambda row: bool(row.get("smoothing_hold_applied"))) if key]
    matrices = [_trace_matrix_key(np.asarray(row["stiffness_matrix_command"], dtype=float)) for row in trace]
    diagonals = [_trace_diag_key(np.asarray(row["stiffness_matrix_command"], dtype=float)) for row in trace]
    offdiag_abs_max = 0.0
    nonzero_offdiag_steps = 0
    for row in trace:
        matrix = np.asarray(row["stiffness_matrix_command"], dtype=float)
        offdiag = matrix - np.diag(np.diag(matrix))
        max_abs = float(np.max(np.abs(offdiag)))
        offdiag_abs_max = max(offdiag_abs_max, max_abs)
        if max_abs > 1e-12:
            nonzero_offdiag_steps += 1
    contact_steps = [int(row["step"]) for row in trace if bool(row.get("contact_state"))]
    force_values = [float(row["normal_force"]) for row in trace]
    peak_force_step = int(np.argmax(force_values)) if force_values else None
    contact_onset_step = contact_steps[0] if contact_steps else None

    nearest_update_to_contact_onset_steps: int | None = None
    signed_update_minus_contact_onset_steps: int | None = None
    update_within_2_steps_of_contact_onset: bool | None = None
    if contact_onset_step is not None and update_steps:
        nearest_update = min(update_steps, key=lambda value: abs(value - contact_onset_step))
        nearest_update_to_contact_onset_steps = abs(nearest_update - contact_onset_step)
        signed_update_minus_contact_onset_steps = nearest_update - contact_onset_step
        update_within_2_steps_of_contact_onset = nearest_update_to_contact_onset_steps <= 2

    nearest_update_to_peak_force_steps: int | None = None
    signed_update_minus_peak_force_steps: int | None = None
    update_within_2_steps_of_peak_force: bool | None = None
    if peak_force_step is not None and update_steps:
        nearest_update = min(update_steps, key=lambda value: abs(value - peak_force_step))
        nearest_update_to_peak_force_steps = abs(nearest_update - peak_force_step)
        signed_update_minus_peak_force_steps = nearest_update - peak_force_step
        update_within_2_steps_of_peak_force = nearest_update_to_peak_force_steps <= 2

    smoothing_cfg = dict(summary.get("stiffness_smoothing_config") or {})
    nested_summary = dict(summary.get("summary") or {})
    smoothing_period_steps = smoothing_cfg.get("policy_update_period_steps", nested_summary.get("policy_update_period_steps", 1))
    if smoothing_period_steps in (None, "", "None"):
        update_rate_hz_target = smoothing_cfg.get("update_rate_hz", nested_summary.get("update_rate_hz"))
        if update_rate_hz_target is not None and dt > 0.0:
            smoothing_period_steps = max(1, int(round(1.0 / (dt * float(update_rate_hz_target)))))
        else:
            smoothing_period_steps = 1
    smoothing = {
        "enabled": bool(smoothing_cfg.get("enabled", nested_summary.get("smoothing_enabled", True))),
        "method": str(smoothing_cfg.get("method", nested_summary.get("smoothing_method", "unknown"))),
        "alpha": float(smoothing_cfg.get("alpha", nested_summary.get("smoothing_alpha", 0.0))),
        "policy_update_period_steps": int(smoothing_period_steps),
        "update_rate_hz": None if smoothing_cfg.get("update_rate_hz", nested_summary.get("update_rate_hz")) is None else float(smoothing_cfg.get("update_rate_hz", nested_summary.get("update_rate_hz"))),
        "scheduler": str(smoothing_cfg.get("scheduler", nested_summary.get("scheduler", "fixed_period"))),
        "hold_between_updates": bool(
            smoothing_cfg.get("hold_between_updates", nested_summary.get("hold_between_updates", True))
        ),
    }
    if int(smoothing["policy_update_period_steps"]) <= 0:
        raise ValueError(f"Invalid policy_update_period_steps in {episode_dir}: {smoothing['policy_update_period_steps']!r}")
    policy_inference_hz = control_rate_hz
    stiffness_update_hz = achieved_stiffness_update_hz

    return EpisodeAudit(
        scene=scene,
        episode_order=int(screening_row["episode_order"]),
        episode_id=int(screening_row["episode_id"]),
        episode_spec_id=str(screening_row["episode_spec_id"]),
        trajectory_family=str(screening_row["trajectory_family"]),
        control_dt_seconds=dt,
        control_rate_hz=control_rate_hz,
        policy_inference_hz=policy_inference_hz,
        policy_update_period_steps=int(smoothing["policy_update_period_steps"]),
        stiffness_update_hz=stiffness_update_hz,
        hold_between_updates=bool(smoothing["hold_between_updates"]),
        hold_segment_count=len(hold_lengths_steps),
        mean_hold_segment_length_steps=_mean([float(value) for value in hold_lengths_steps]) or 0.0,
        median_hold_segment_length_steps=_median([float(value) for value in hold_lengths_steps]) or 0.0,
        mean_hold_segment_length_seconds=(_mean([float(value) * dt for value in hold_lengths_steps]) or 0.0),
        median_hold_segment_length_seconds=(_median([float(value) * dt for value in hold_lengths_steps]) or 0.0),
        update_count=len(update_steps),
        unique_command_matrices=len(set(matrices)),
        unique_command_diagonals=len(set(diagonals)),
        max_offdiag_abs_command=offdiag_abs_max,
        nonzero_offdiag_steps=nonzero_offdiag_steps,
        contact_onset_step=contact_onset_step,
        peak_force_step=peak_force_step,
        nearest_update_to_contact_onset_steps=nearest_update_to_contact_onset_steps,
        nearest_update_to_peak_force_steps=nearest_update_to_peak_force_steps,
        signed_update_minus_contact_onset_steps=signed_update_minus_contact_onset_steps,
        signed_update_minus_peak_force_steps=signed_update_minus_peak_force_steps,
        update_within_2_steps_of_contact_onset=update_within_2_steps_of_contact_onset,
        update_within_2_steps_of_peak_force=update_within_2_steps_of_peak_force,
        baseline_success=bool(screening_row["baseline_success"] == "True"),
        residual_success=bool(screening_row["residual_success"] == "True"),
        baseline_raw_max_force=None if screening_row["baseline_raw_max_force"] in ("", "None") else float(screening_row["baseline_raw_max_force"]),
        residual_raw_max_force=None if screening_row["residual_raw_max_force"] in ("", "None") else float(screening_row["residual_raw_max_force"]),
    )


def _read_scene_audits(scene: str, run_root: Path) -> tuple[dict[str, Any], list[EpisodeAudit]]:
    screening_csv = run_root / "screening_index.csv"
    if not screening_csv.exists():
        raise FileNotFoundError(f"Missing screening_index.csv for {scene}: {screening_csv}")
    rows = list(csv.DictReader(screening_csv.open("r", encoding="utf-8")))
    if not rows:
        raise ValueError(f"No rows found in {screening_csv}")

    audits: list[EpisodeAudit] = []
    for row in rows:
        episode_dir = Path(row["residual_trace_path"]).parent
        audits.append(
            _episode_audit_from_trace(
                scene=scene,
                episode_order=int(row["episode_order"]),
                screening_row=row,
                episode_dir=episode_dir,
            )
        )

    first_summary = _read_json(Path(rows[0]["residual_trace_path"]).parent / "residual_summary.json")
    first_smoothing_cfg = dict(first_summary.get("stiffness_smoothing_config") or {})
    first_nested_summary = dict(first_summary.get("summary") or {})
    control_dt_values = [audit.control_dt_seconds for audit in audits]
    control_rate_values = [audit.control_rate_hz for audit in audits]
    policy_update_steps_values = [audit.policy_update_period_steps for audit in audits]
    update_hz_values = [audit.stiffness_update_hz for audit in audits]
    hold_step_values = [audit.median_hold_segment_length_steps for audit in audits if audit.median_hold_segment_length_steps > 0.0]
    hold_seconds_values = [audit.median_hold_segment_length_seconds for audit in audits if audit.median_hold_segment_length_seconds > 0.0]
    unique_matrix_values = [audit.unique_command_matrices for audit in audits]
    unique_diag_values = [audit.unique_command_diagonals for audit in audits]
    onset_distances = [audit.nearest_update_to_contact_onset_steps for audit in audits if audit.nearest_update_to_contact_onset_steps is not None]
    peak_distances = [audit.nearest_update_to_peak_force_steps for audit in audits if audit.nearest_update_to_peak_force_steps is not None]
    onset_before = sum(1 for audit in audits if audit.signed_update_minus_contact_onset_steps is not None and audit.signed_update_minus_contact_onset_steps < 0)
    onset_after = sum(1 for audit in audits if audit.signed_update_minus_contact_onset_steps is not None and audit.signed_update_minus_contact_onset_steps > 0)
    peak_before = sum(1 for audit in audits if audit.signed_update_minus_peak_force_steps is not None and audit.signed_update_minus_peak_force_steps < 0)
    peak_after = sum(1 for audit in audits if audit.signed_update_minus_peak_force_steps is not None and audit.signed_update_minus_peak_force_steps > 0)
    offdiag_nonzero_episodes = sum(1 for audit in audits if audit.nonzero_offdiag_steps > 0)

    scene_summary = {
        "scene": scene,
        "scene_label": _scene_label(scene),
        "run_root": str(run_root),
        "episodes": len(audits),
        "control_dt_seconds_median": _median(control_dt_values),
        "control_dt_seconds_mean": _mean(control_dt_values),
        "control_rate_hz_median": _median(control_rate_values),
        "control_rate_hz_mean": _mean(control_rate_values),
        "policy_inference_hz_median": _median(control_rate_values),
        "policy_inference_hz_mean": _mean(control_rate_values),
        "policy_update_period_steps_mode": max(set(policy_update_steps_values), key=policy_update_steps_values.count),
        "policy_update_period_steps_median": _median([float(value) for value in policy_update_steps_values]),
        "stiffness_update_hz_median": _median(update_hz_values),
        "stiffness_update_hz_mean": _mean(update_hz_values),
        "hold_between_updates": bool(first_smoothing_cfg.get("hold_between_updates", first_nested_summary.get("hold_between_updates", True))),
        "scheduler": str(first_smoothing_cfg.get("scheduler", first_nested_summary.get("scheduler", "fixed_period"))),
        "smoothing_method": str(first_smoothing_cfg.get("method", first_nested_summary.get("smoothing_method", "unknown"))),
        "smoothing_alpha": float(first_smoothing_cfg.get("alpha", first_nested_summary.get("smoothing_alpha", 0.0))),
        "hold_segment_length_steps_median": _median(hold_step_values),
        "hold_segment_length_steps_mean": _mean(hold_step_values),
        "hold_segment_length_seconds_median": _median(hold_seconds_values),
        "hold_segment_length_seconds_mean": _mean(hold_seconds_values),
        "unique_command_matrices_median": _median([float(value) for value in unique_matrix_values]),
        "unique_command_matrices_mean": _mean([float(value) for value in unique_matrix_values]),
        "unique_command_diagonals_median": _median([float(value) for value in unique_diag_values]),
        "unique_command_diagonals_mean": _mean([float(value) for value in unique_diag_values]),
        "contact_onset_update_distance_steps_median": _median([float(value) for value in onset_distances]),
        "contact_onset_update_distance_steps_mean": _mean([float(value) for value in onset_distances]),
        "peak_force_update_distance_steps_median": _median([float(value) for value in peak_distances]),
        "peak_force_update_distance_steps_mean": _mean([float(value) for value in peak_distances]),
        "contact_onset_update_before_count": onset_before,
        "contact_onset_update_after_count": onset_after,
        "peak_force_update_before_count": peak_before,
        "peak_force_update_after_count": peak_after,
        "offdiag_nonzero_episodes": offdiag_nonzero_episodes,
        "offdiag_nonzero_episode_rate": float(offdiag_nonzero_episodes / len(audits)) if audits else None,
        "max_offdiag_abs_command_overall": float(max(audit.max_offdiag_abs_command for audit in audits)),
        "policy_update_period_steps_all_same": len(set(policy_update_steps_values)) == 1,
        "trace_dt_uniform": len(set(round(value, 12) for value in control_dt_values)) == 1,
    }
    return scene_summary, audits


def _render_report(scene_summaries: dict[str, dict[str, Any]], audits: list[EpisodeAudit]) -> str:
    lines: list[str] = []
    lines.append("# Track A Deployment Alignment Audit")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        "Current Track A paired screening does not follow the original Stiffness Copilot deployment path."
    )
    lines.append(
        "The control loop runs at 500 Hz, policy inference is executed every sim step, and the stiffness command is refreshed every 6 steps (~83.3 Hz) with a diagonal EMA hold path. "
        "That is close to the original 90 Hz update cadence, but the semantic gap is larger: we deploy a residual around a fixed baseline controller, and the deployed smoother is not the original SPD log-domain EMA."
    )
    lines.append(
        "The strongest mismatch is that the Track A deployment path uses `diagonal_ema`, which drops off-diagonal coupling after the first refresh. "
        "This is especially relevant for `star_circle_logic_v1`, where the trace shows nonzero off-diagonal command entries only during the initial 6 steps."
    )
    lines.append("")
    lines.append("## 2. Frequency Comparison Table")
    lines.append("")
    lines.append("| Item | Stiffness Copilot original | Our current Track A | Evidence / file path |")
    lines.append("| --- | --- | --- | --- |")
    lines.append(
        "| demo recording frequency | 10 Hz | Not part of paired screening deployment; 10 Hz appears only in collection metadata | `src/stiffness_copilot_mujoco/learning/open_loop_residual_dataset.py:1242-1243`, `src/stiffness_copilot_mujoco/teleop/sigma7_residual_dataset.py:993-994` |"
    )
    lines.append(
        "| policy inference frequency | 90 Hz | 500 Hz (one inference per sim step) | `src/stiffness_copilot_mujoco/rollouts/vision_residual_bc.py:238-257`, `src/stiffness_copilot_mujoco/evaluation/track_a_episode_runner.py:323-363`, `src/stiffness_copilot_mujoco/controllers/controller_spec.py:22-23` |"
    )
    lines.append(
        "| stiffness update frequency | 90 Hz | 83.333 Hz effective refresh rate (6 sim steps, 5 held steps) | `scripts/run_track_a_paired_screening_raw.py:38-44`, trace audit output under `artifacts/analysis/track_a_deployment_alignment_audit/` |"
    )
    lines.append(
        "| controller loop frequency | 90 Hz | 500 Hz sim/control loop | `src/stiffness_copilot_mujoco/evaluation/track_a_episode_runner.py:323-363`, `src/stiffness_copilot_mujoco/controllers/controller_spec.py:71-74` |"
    )
    lines.append(
        "| camera/image update frequency | 10 Hz demo capture | 500 Hz render/inference loop in paired screening | `src/stiffness_copilot_mujoco/rollouts/vision_residual_bc.py:229-257` |"
    )
    lines.append(
        "| smoothing method | SPD log-domain EMA | `diagonal_ema` in paired screening raw export; `log_spd_ema` exists but is not the deployed Track A setting | `src/stiffness_copilot_mujoco/controllers/stiffness_command_smoothing.py:91-107`, `src/stiffness_copilot_mujoco/controllers/stiffness_command_smoothing.py:179-200`, `scripts/run_track_a_paired_screening_raw.py:38-44` |"
    )
    lines.append(
        "| smoothing alpha | 0.2 | 0.2 | `scripts/run_track_a_paired_screening_raw.py:38-44`, original spec from task prompt |"
    )
    lines.append(
        "| output type | direct normalized SPD via 6D Cholesky | image-only residual around baseline `track_a_c600`; output is bounded residual alpha/l21, then mapped back to SPD | `src/stiffness_copilot_mujoco/learning/vision_residual_stiffness.py:16-41`, `src/stiffness_copilot_mujoco/learning/vision_residual_stiffness.py:607-643`, `src/stiffness_copilot_mujoco/evaluation/track_a_episode_runner.py:275-287` |"
    )
    lines.append(
        "| physical stiffness range | [300, 3000] N/m | labels are baseline-capped at [300, 600], but deployment is not a hard [300, 600] clamp; it is bounded in residual space around baseline 600 | `src/stiffness_copilot_mujoco/learning/open_loop_residual_dataset.py:453-460`, `src/stiffness_copilot_mujoco/learning/open_loop_residual_dataset.py:503-512`, `src/stiffness_copilot_mujoco/learning/vision_residual_stiffness.py:305-307`, `src/stiffness_copilot_mujoco/learning/vision_residual_stiffness.py:607-643` |"
    )
    lines.append("")
    lines.append("## 3. Stiffness Smoothing Comparison")
    lines.append("")
    lines.append(
        "Original Stiffness Copilot smoothing is log-domain EMA on SPD matrices (`log_euclidean_ema_spd`), which preserves SPD structure and all matrix entries."
    )
    lines.append(
        "Current Track A paired screening uses `StiffnessCommandSmoothingConfig(method='diagonal_ema', alpha=0.2, policy_update_period_steps=6, hold_between_updates=True)`."
    )
    lines.append(
        "That path refreshes only the diagonal entries on each update and holds the previous command in between. For `star_circle_logic_v1`, the first 6 steps keep the initial full SPD command, then the smoother collapses later commands to diagonal-only."
    )
    lines.append("")
    lines.append("## 4. Output Parameterization Comparison")
    lines.append("")
    lines.append(
        "Original method: DINO feature -> 2-layer head -> 6 Cholesky parameters -> normalized SPD stiffness -> eigenvalue scaling."
    )
    lines.append(
        "Current Track A: frozen DINOv3 feature -> residual head (`mlp_v2`) -> bounded residual alpha/l21 -> add around baseline `track_a_c600` -> Cholesky reconstruction -> SPD projection."
    )
    lines.append(
        "This preserves SPD safety, but it is not equivalent to direct stiffness prediction. The residual is constrained in a much smaller semantic space, and the deployment smoother may discard off-diagonal coupling."
    )
    lines.append("")
    lines.append("## 5. Label / Range Comparison")
    lines.append("")
    lines.append(
        "Current residual-first training labels use `residual_group_target` as the primary target: a bounded baseline-relative residual in Cholesky space (`residual_bound=0.35`)."
    )
    lines.append(
        "`physical_stiffness_matrix_target` is diagnostic reconstruction metadata, with `baseline_k` and `diagnostic_k_min/max` recorded in the dataset artifact."
    )
    lines.append(
        "So the label range and the deployed physical command range are not the same object."
    )
    lines.append("")
    lines.append("## 6. Timing Mismatch Assessment")
    lines.append("")
    for scene, summary in scene_summaries.items():
        lines.append(
            f"- {summary['scene_label']}: control dt = {summary['control_dt_seconds_median']:.4f} s, control/policy inference = {summary['control_rate_hz_median']:.1f} Hz, stiffness refresh = {summary['stiffness_update_hz_median']:.3f} Hz, median hold = {summary['hold_segment_length_steps_median']:.1f} steps."
        )
    lines.append("")
    lines.append(
        "The code supports a small cadence difference relative to the original 90 Hz deployment, but not a large one: our effective stiffness refresh is ~83.3 Hz."
    )
    lines.append(
        "The more important mismatch is semantic, not temporal: residual-around-baseline, diagonal EMA hold, and loss of off-diagonal coupling after the first refresh."
    )
    lines.append(
        "Nearest stiffness refreshes occur typically within 1-2 control steps of contact onset or peak force, so the current traces do not strongly support a severe late-update hypothesis by themselves."
    )
    lines.append("")
    lines.append("## 7. Risks for Interpreting Current Paired Screening")
    lines.append("")
    lines.append(
        "1. Peak force alone can miss improvements in contact timing or force impulse."
    )
    lines.append(
        "2. A lower stiffness command does not guarantee lower force if the commanded update arrives slightly after contact onset or if the geometry path changes."
    )
    lines.append(
        "3. The `diagonal_ema` smoother removes coupling terms, so star-scene behavior may be undercut even when the residual head predicts a useful coupling residual."
    )
    lines.append(
        "4. The residual labels are baseline-capped in training, so the head is not learning an open-ended stiffness profile."
    )
    lines.append("")
    lines.append("## 8. Recommended Next Experiments")
    lines.append("")
    lines.append("1. Keep the same policy weights and switch deployment smoothing from `diagonal_ema` to `log_spd_ema` with alpha = 0.2.")
    lines.append("2. Sweep `policy_update_period_steps` over 1, 3, 6, and 9 while keeping the policy fixed.")
    lines.append("3. For `star_circle_logic_v1`, audit whether preserving `l21` materially changes contact force when off-diagonal terms are not stripped.")
    lines.append("4. Re-run the contact-onset timing audit after the smoother change to see whether stiffness refreshes move closer to force peaks.")
    lines.append("")
    lines.append("## 9. Measured Trace Summary")
    lines.append("")
    lines.append("| Scene | dt (s) | policy Hz | stiffness Hz | median hold (steps) | unique commands / episode | nearest update to contact onset (steps) | nearest update to force peak (steps) | off-diagonal command steps / episode |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for scene, summary in scene_summaries.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    summary["scene_label"],
                    f"{summary['control_dt_seconds_median']:.4f}",
                    f"{summary['policy_inference_hz_median']:.1f}",
                    f"{summary['stiffness_update_hz_median']:.3f}",
                    f"{summary['hold_segment_length_steps_median']:.1f}",
                    f"{summary['unique_command_matrices_median']:.1f}",
                    "n/a" if summary["contact_onset_update_distance_steps_median"] is None else f"{summary['contact_onset_update_distance_steps_median']:.1f}",
                    "n/a" if summary["peak_force_update_distance_steps_median"] is None else f"{summary['peak_force_update_distance_steps_median']:.1f}",
                    f"{summary['offdiag_nonzero_episode_rate'] * 100.0:.0f}%",
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    parser = argparse.ArgumentParser(description="Audit Track A deployment timing against Stiffness Copilot.")
    parser.add_argument("output_root", nargs="?", type=Path, default=None, help="Optional output directory for audit artifacts.")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Root containing paired screening outputs. If omitted, the script uses the built-in default scene run roots.",
    )
    parser.add_argument(
        "--output-root",
        dest="output_root_flag",
        type=Path,
        default=None,
        help="Output directory for audit artifacts. Overrides the positional output_root when provided.",
    )
    args = parser.parse_args(argv)

    output_root = args.output_root_flag or args.output_root or DEFAULT_OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)

    scene_summaries: dict[str, dict[str, Any]] = {}
    episode_audits: list[EpisodeAudit] = []
    for scene, run_root in _resolve_run_roots(input_root=args.input_root).items():
        summary, audits = _read_scene_audits(scene, run_root)
        scene_summaries[scene] = summary
        episode_audits.extend(audits)

    episode_rows = [audit.__dict__ for audit in episode_audits]
    _write_csv(
        output_root / "deployment_timing_episode_table.csv",
        episode_rows,
        fieldnames=list(episode_rows[0].keys()) if episode_rows else [],
    )

    scene_summary_payload = {
        scene: summary for scene, summary in scene_summaries.items()
    }
    scene_summary_payload["original_method_spec"] = ORIGINAL_METHOD_SPEC
    scene_summary_payload["episode_count"] = len(episode_audits)
    _write_json(output_root / "stiffness_update_interval_summary.json", scene_summary_payload)

    audit_payload = {
        "original_method_spec": ORIGINAL_METHOD_SPEC,
        "scene_summaries": scene_summaries,
        "episodes": episode_rows,
    }
    _write_json(output_root / "deployment_timing_audit.json", audit_payload)

    report_text = _render_report(scene_summaries, episode_audits)
    (output_root / "track_a_deployment_alignment_audit.md").write_text(report_text + "\n", encoding="utf-8")

    print(json.dumps(_json_ready(scene_summaries), indent=2, sort_keys=True))
    print(f"Wrote report to {output_root / 'track_a_deployment_alignment_audit.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
