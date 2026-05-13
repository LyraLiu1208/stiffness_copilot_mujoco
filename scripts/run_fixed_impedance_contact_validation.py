from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.render_scene_xml import ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_impedance import TaskSpaceImpedanceGains, load_task_space_impedance_gains, task_space_impedance_torque
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.phase4_schema import (
    VALIDATION_PHASES,
    VALIDATION_PHASE_TO_ID,
    validate_phase4_trace_arrays,
)
from stiffness_copilot_mujoco.pose_math import site_rotation
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config
from stiffness_copilot_mujoco.scene_metrics import (
    contact_metrics,
    geometry_from_config,
    hole_center_position,
    hole_insertion_axis_world,
    insertion_depth,
    lateral_error,
    load_scene_config,
    peg_axis_alignment,
    peg_hole_ids,
)


DEFAULT_TORQUE_CONFIG = PROJECT_ROOT / "configs" / "scenes" / "panda_peg_in_hole_torque.yaml"
DEFAULT_GAIN_CONFIG = PROJECT_ROOT / "configs" / "controllers" / "fixed_impedance.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "phase4_validation"


@dataclass(frozen=True)
class ValidationCase:
    name: str
    xy_offset: tuple[float, float]
    yaw_offset: float = 0.0


DEFAULT_CASES = (
    ValidationCase("centered", (0.0, 0.0)),
    ValidationCase("small_lateral_offset", (0.004, 0.0)),
    ValidationCase("near_clearance_lateral_offset", (0.008, 0.0)),
    ValidationCase("moderate_lateral_offset", (0.009, 0.0)),
    ValidationCase("contact_boundary_lateral_offset", (0.010, 0.0)),
    ValidationCase("light_contact_lateral_offset", (0.012, 0.0)),
    ValidationCase("large_lateral_offset", (0.014, 0.0)),
    ValidationCase("hard_lateral_offset", (0.016, 0.0)),
)


def _phase_for_step(
    step: int,
    *,
    approach_hold_steps: int,
    descend_steps: int,
    insert_steps: int,
    final_hold_steps: int,
) -> tuple[str, int, int]:
    boundaries = (
        ("approach_hold", approach_hold_steps),
        ("descend", descend_steps),
        ("insert", insert_steps),
        ("final_hold", final_hold_steps),
    )
    cursor = 0
    for phase, length in boundaries:
        if step < cursor + length:
            return phase, step - cursor, length
        cursor += length
    return "done", max(step - cursor, 0), 1


def _target_position(
    *,
    phase: str,
    phase_step: int,
    phase_length: int,
    hole_center: np.ndarray,
    xy_offset: np.ndarray,
    approach_height: float,
    descend_height: float,
    insert_depth: float,
) -> np.ndarray:
    if phase == "approach_hold":
        z_offset = approach_height
    elif phase == "descend":
        progress = min(max(phase_step / max(phase_length - 1, 1), 0.0), 1.0)
        z_offset = approach_height + progress * (descend_height - approach_height)
    elif phase == "insert":
        progress = min(max(phase_step / max(phase_length - 1, 1), 0.0), 1.0)
        z_offset = descend_height + progress * (-insert_depth - descend_height)
    elif phase in ("final_hold", "done"):
        z_offset = -insert_depth
    else:
        raise ValueError(f"Unsupported validation phase {phase!r}.")
    return hole_center + np.array([xy_offset[0], xy_offset[1], z_offset], dtype=float)


def _rotation_z(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _clip_torque(model: mujoco.MjModel, arm_ids, torque: np.ndarray) -> tuple[np.ndarray, bool]:
    clipped = np.asarray(torque, dtype=float).copy()
    saturated = False
    for idx, actuator_id in enumerate(arm_ids.actuator_ids):
        low, high = model.actuator_ctrlrange[actuator_id]
        value = float(np.clip(clipped[idx], low, high))
        saturated = saturated or abs(value - clipped[idx]) > 1e-9
        clipped[idx] = value
    return clipped, saturated


def _impedance_row(
    *,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    gains: TaskSpaceImpedanceGains,
    command,
    raw_torque: np.ndarray,
    commanded_torque: np.ndarray,
    saturated: bool,
) -> np.ndarray:
    stiffness = np.concatenate(
        [
            np.asarray(gains.position_stiffness, dtype=float),
            np.asarray(gains.orientation_stiffness, dtype=float),
        ]
    )
    damping = gains.damping_ratio * 2.0 * np.sqrt(stiffness)
    return np.concatenate(
        [
            target_position,
            target_rotation.reshape(-1),
            command.position_error,
            command.orientation_error,
            command.linear_velocity,
            command.angular_velocity,
            stiffness,
            damping,
            command.wrench,
            raw_torque,
            commanded_torque,
            np.array([float(np.max(np.abs(commanded_torque))), float(saturated)], dtype=float),
        ]
    )


def _termination_reason(
    *,
    phase: str,
    max_abs_torque: float,
    max_ctrl_limit: float,
    jam_detected: bool,
) -> str:
    if max_abs_torque >= max_ctrl_limit:
        return "torque_saturation"
    if jam_detected:
        return "jam_proxy"
    if phase == "done":
        return "completed_validation_phases"
    return "max_steps"


def run_case(
    case: ValidationCase,
    *,
    config_path: Path,
    output_dir: Path,
    approach_hold_steps: int,
    descend_steps: int,
    insert_steps: int,
    final_hold_steps: int,
    approach_height: float,
    descend_height: float,
    insert_depth_target: float,
    gain_profile: str,
    gains: TaskSpaceImpedanceGains,
    jam_normal_force: float,
    jam_depth_window: float,
    jam_window_steps: int,
    print_every: int,
) -> dict[str, object]:
    scene_path = render_config_file(config_path)
    scene_config = load_scene_config(config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)

    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    arm_ids = panda_arm_ids(model)
    nullspace_target_qpos = arm_qpos(data, arm_ids)
    hole_center = hole_center_position(data, task_ids)
    base_rotation = site_rotation(data, model.site("peg_tip").id)
    target_rotation = _rotation_z(case.yaw_offset) @ base_rotation
    xy_offset = np.asarray(case.xy_offset, dtype=float)
    max_ctrl_limit = max(abs(float(model.actuator_ctrlrange[actuator_id, edge])) for actuator_id in arm_ids.actuator_ids for edge in (0, 1))

    obs_rows: list[np.ndarray] = []
    u_ref_rows: list[np.ndarray] = []
    impedance_rows: list[np.ndarray] = []
    info_rows: list[np.ndarray] = []
    phase_rows: list[int] = []
    time_rows: list[float] = []

    contact_detected = False
    hole_contact_detected = False
    contact_onset_step = -1
    max_normal_force = 0.0
    max_abs_torque = 0.0
    torque_saturation_count = 0
    jam_detected = False
    jam_onset_step = -1

    total_steps = approach_hold_steps + descend_steps + insert_steps + final_hold_steps
    for step in range(total_steps + 1):
        phase, phase_step, phase_length = _phase_for_step(
            step,
            approach_hold_steps=approach_hold_steps,
            descend_steps=descend_steps,
            insert_steps=insert_steps,
            final_hold_steps=final_hold_steps,
        )
        target_position = _target_position(
            phase=phase,
            phase_step=phase_step,
            phase_length=phase_length,
            hole_center=hole_center,
            xy_offset=xy_offset,
            approach_height=approach_height,
            descend_height=descend_height,
            insert_depth=insert_depth_target,
        )
        command = task_space_impedance_torque(
            model,
            data,
            site_name="peg_tip",
            target_position=target_position,
            target_rotation=target_rotation,
            arm_ids=arm_ids,
            gains=gains,
            nullspace_target_qpos=nullspace_target_qpos,
            clip_to_ctrlrange=False,
        )
        raw_torque = np.asarray(command.torque, dtype=float)
        commanded_torque, saturated = _clip_torque(model, arm_ids, raw_torque)
        max_abs_torque = max(max_abs_torque, float(np.max(np.abs(commanded_torque))))
        torque_saturation_count += int(saturated)

        obs, u_ref, info = collect_step(
            model,
            data,
            arm_ids=arm_ids,
            task_ids=task_ids,
            target_position=target_position,
            target_rotation=target_rotation,
            phase_id=VALIDATION_PHASE_TO_ID[phase],
        )
        obs_rows.append(obs)
        u_ref_rows.append(u_ref)
        impedance_rows.append(
            _impedance_row(
                target_position=target_position,
                target_rotation=target_rotation,
                gains=gains,
                command=command,
                raw_torque=raw_torque,
                commanded_torque=commanded_torque,
                saturated=saturated,
            )
        )
        info_rows.append(info)
        phase_rows.append(VALIDATION_PHASE_TO_ID[phase])
        time_rows.append(float(data.time))

        contacts = contact_metrics(model, data, task_ids)
        max_normal_force = max(max_normal_force, contacts.peg_normal_force)
        if contacts.peg_contact_count > 0 and not contact_detected:
            contact_detected = True
            contact_onset_step = step
        if contacts.peg_hole_contact_count > 0:
            hole_contact_detected = True

        if not jam_detected and len(info_rows) > jam_window_steps:
            window = np.vstack(info_rows[-jam_window_steps:])
            window_hole_contact = np.any(window[:, 5] > 0)
            window_max_force = float(np.max(window[:, 6]))
            window_depth_gain = float(window[-1, 0] - window[0, 0])
            if window_hole_contact and window_max_force >= jam_normal_force and window_depth_gain <= jam_depth_window:
                jam_detected = True
                jam_onset_step = step

        if print_every and step % print_every == 0:
            print(
                f"case={case.name} step={step} phase={phase} "
                f"lat={lateral_error(data, task_ids):.6f} "
                f"depth={insertion_depth(data, task_ids):.6f} "
                f"normal={contacts.peg_normal_force:.3f} "
                f"max_tau={max_abs_torque:.3f}"
            )

        if phase == "done":
            break
        set_arm_torque_ctrl(model, data, arm_ids, commanded_torque)
        mujoco.mj_step(model, data)

    arrays = {
        "obs": np.vstack(obs_rows),
        "u_ref": np.vstack(u_ref_rows),
        "impedance": np.vstack(impedance_rows),
        "info": np.vstack(info_rows),
        "phase": np.array(phase_rows, dtype=np.int32),
        "time": np.array(time_rows, dtype=float),
    }
    final_info = arrays["info"][-1]
    final_phase = VALIDATION_PHASES[int(arrays["phase"][-1])]
    summary = {
        "case_name": case.name,
        "gain_profile": gain_profile,
        "position_stiffness": list(gains.position_stiffness),
        "orientation_stiffness": list(gains.orientation_stiffness),
        "damping_ratio": gains.damping_ratio,
        "xy_offset": list(case.xy_offset),
        "yaw_offset": case.yaw_offset,
        "steps": int(len(time_rows) - 1),
        "termination_reason": _termination_reason(
            phase=final_phase,
            max_abs_torque=max_abs_torque,
            max_ctrl_limit=max_ctrl_limit,
            jam_detected=jam_detected,
        ),
        "final_depth": float(final_info[0]),
        "final_lateral_error": float(final_info[1]),
        "final_axis_alignment": float(final_info[2]),
        "final_orientation_error": float(final_info[3]),
        "contact_detected": contact_detected,
        "hole_contact_detected": hole_contact_detected,
        "contact_onset_step": contact_onset_step,
        "max_normal_force": max_normal_force,
        "max_abs_commanded_torque": max_abs_torque,
        "torque_saturation_count": torque_saturation_count,
        "jam_detected": jam_detected,
        "jam_onset_step": jam_onset_step,
        "radial_clearance": geometry.radial_clearance,
        "final_phase": final_phase,
    }
    validate_phase4_trace_arrays(arrays, summary)

    np.savez_compressed(output_dir / f"{case.name}.npz", **arrays)
    return summary


def _selected_cases(names: list[str] | None, offset_sweep: list[float] | None) -> tuple[ValidationCase, ...]:
    if offset_sweep:
        return tuple(ValidationCase(f"offset_{offset:0.3f}m".replace(".", "p"), (float(offset), 0.0)) for offset in offset_sweep)
    if not names:
        return DEFAULT_CASES
    known = {case.name: case for case in DEFAULT_CASES}
    missing = [name for name in names if name not in known]
    if missing:
        raise KeyError(f"Unknown validation case(s): {missing}. Available: {', '.join(known)}")
    return tuple(known[name] for name in names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Phase 4 fixed-impedance contact validation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TORQUE_CONFIG)
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    parser.add_argument("--gain-profile", default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--case", action="append", choices=[case.name for case in DEFAULT_CASES])
    parser.add_argument(
        "--offset-sweep",
        type=float,
        nargs="+",
        default=None,
        help="Run a deterministic +X lateral offset sweep in meters. Overrides --case.",
    )
    parser.add_argument("--approach-hold-steps", type=int, default=1500)
    parser.add_argument("--descend-steps", type=int, default=3500)
    parser.add_argument("--insert-steps", type=int, default=7000)
    parser.add_argument("--final-hold-steps", type=int, default=1000)
    parser.add_argument("--approach-height", type=float, default=0.18)
    parser.add_argument("--descend-height", type=float, default=0.012)
    parser.add_argument("--insert-depth", type=float, default=0.03)
    parser.add_argument("--jam-normal-force", type=float, default=20.0)
    parser.add_argument("--jam-depth-window", type=float, default=0.001)
    parser.add_argument("--jam-window-steps", type=int, default=1500)
    parser.add_argument("--print-every", type=int, default=1000)
    args = parser.parse_args(argv)

    run_id = args.run_id or datetime.now().strftime("phase4_contact_%Y%m%d_%H%M%S")
    output_dir = args.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    gain_profile, gains = load_task_space_impedance_gains(args.gain_config, args.gain_profile)

    summaries = []
    for case in _selected_cases(args.case, args.offset_sweep):
        summary = run_case(
            case,
            config_path=args.config,
            output_dir=output_dir,
            approach_hold_steps=args.approach_hold_steps,
            descend_steps=args.descend_steps,
            insert_steps=args.insert_steps,
            final_hold_steps=args.final_hold_steps,
            approach_height=args.approach_height,
            descend_height=args.descend_height,
            insert_depth_target=args.insert_depth,
            gain_profile=gain_profile,
            gains=gains,
            jam_normal_force=args.jam_normal_force,
            jam_depth_window=args.jam_depth_window,
            jam_window_steps=args.jam_window_steps,
            print_every=args.print_every,
        )
        summaries.append(summary)
        print(
            f"case={summary['case_name']} termination={summary['termination_reason']} "
            f"gain={summary['gain_profile']} "
            f"steps={summary['steps']} final_depth={summary['final_depth']:.6f} "
            f"final_lat={summary['final_lateral_error']:.6f} "
            f"contact={summary['contact_detected']} hole_contact={summary['hole_contact_detected']} "
            f"max_normal={summary['max_normal_force']:.3f} max_tau={summary['max_abs_commanded_torque']:.3f}"
        )

    with (output_dir / "summary.jsonl").open("w", encoding="utf-8") as handle:
        for summary in summaries:
            handle.write(json.dumps(summary, sort_keys=True) + "\n")
    run_config = {
        "config": str(args.config),
        "gain_config": str(args.gain_config),
        "gain_profile": gain_profile,
        "position_stiffness": list(gains.position_stiffness),
        "orientation_stiffness": list(gains.orientation_stiffness),
        "damping_ratio": gains.damping_ratio,
        "cases": [summary["case_name"] for summary in summaries],
        "approach_hold_steps": args.approach_hold_steps,
        "descend_steps": args.descend_steps,
        "insert_steps": args.insert_steps,
        "final_hold_steps": args.final_hold_steps,
        "approach_height": args.approach_height,
        "descend_height": args.descend_height,
        "insert_depth": args.insert_depth,
        "jam_normal_force": args.jam_normal_force,
        "jam_depth_window": args.jam_depth_window,
        "jam_window_steps": args.jam_window_steps,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
