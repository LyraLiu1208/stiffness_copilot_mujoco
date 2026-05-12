from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_scene_xml import DEFAULT_CONFIG, render_config_file
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_position import orientation_error, q_target_for_site_pose, site_rotation
from stiffness_copilot_mujoco.panda_control import hold_current_arm_position, panda_arm_ids, set_arm_position_ctrl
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
    peg_tip_position,
)


class Phase(str, Enum):
    APPROACH = "approach"
    ALIGN = "align"
    DESCEND = "descend"
    INSERT = "insert"
    DONE = "done"


@dataclass(frozen=True)
class Metrics:
    step: int
    phase: Phase
    position_error: float
    lateral_error: float
    insertion_depth: float
    axis_alignment: float
    orientation_error: float
    peg_contact_count: int
    peg_hole_contact_count: int
    peg_normal_force: float
    min_peg_contact_dist: float | None


@dataclass(frozen=True)
class RunOutcome:
    metrics: Metrics
    reached_depth: bool
    within_radial_clearance: bool
    finished_fsm: bool
    contact_detected: bool
    hole_contact_detected: bool

    @property
    def success(self) -> bool:
        return self.finished_fsm and self.reached_depth and self.within_radial_clearance


def reset_from_config(model: mujoco.MjModel, data: mujoco.MjData, config: dict) -> None:
    initial_keyframe = str(config["scene"].get("initial_keyframe", ""))
    if initial_keyframe:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, initial_keyframe)
        if key_id < 0:
            raise KeyError(f"MuJoCo keyframe {initial_keyframe!r} was not found.")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)


def collect_metrics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    step: int,
    phase: Phase,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    task_ids,
) -> Metrics:
    peg_tip_site_id = model.site("peg_tip").id
    contacts = contact_metrics(model, data, task_ids)
    return Metrics(
        step=step,
        phase=phase,
        position_error=float(np.linalg.norm(peg_tip_position(data, task_ids) - target_position)),
        lateral_error=lateral_error(data, task_ids),
        insertion_depth=insertion_depth(data, task_ids),
        axis_alignment=peg_axis_alignment(data, task_ids, hole_insertion_axis_world()),
        orientation_error=float(np.linalg.norm(orientation_error(site_rotation(data, peg_tip_site_id), target_rotation))),
        peg_contact_count=contacts.peg_contact_count,
        peg_hole_contact_count=contacts.peg_hole_contact_count,
        peg_normal_force=contacts.peg_normal_force,
        min_peg_contact_dist=contacts.min_peg_contact_dist,
    )


def print_metrics(metrics: Metrics) -> None:
    min_dist = "none" if metrics.min_peg_contact_dist is None else f"{metrics.min_peg_contact_dist:.6g}"
    print(
        " ".join(
            [
                f"step={metrics.step}",
                f"phase={metrics.phase.value}",
                f"pos_err={metrics.position_error:.6g}",
                f"lat={metrics.lateral_error:.6g}",
                f"depth={metrics.insertion_depth:.6g}",
                f"axis={metrics.axis_alignment:.6g}",
                f"ori={metrics.orientation_error:.6g}",
                f"contacts={metrics.peg_contact_count}",
                f"hole_contacts={metrics.peg_hole_contact_count}",
                f"normal_force={metrics.peg_normal_force:.6g}",
                f"min_dist={min_dist}",
            ]
        ),
        flush=True,
    )


def print_outcome(outcome: RunOutcome) -> None:
    print(
        " ".join(
            [
                f"outcome_success={outcome.success}",
                f"finished_fsm={outcome.finished_fsm}",
                f"reached_depth={outcome.reached_depth}",
                f"within_radial_clearance={outcome.within_radial_clearance}",
                f"contact_detected={outcome.contact_detected}",
                f"hole_contact_detected={outcome.hole_contact_detected}",
            ]
        ),
        flush=True,
    )


def phase_target(
    *,
    phase: Phase,
    phase_step: int,
    hole_center: np.ndarray,
    approach_height: float,
    descend_height: float,
    insert_depth_target: float,
    descend_steps: int,
    insert_steps: int,
) -> np.ndarray:
    if phase in (Phase.APPROACH, Phase.ALIGN):
        z_offset = approach_height
    elif phase == Phase.DESCEND:
        progress = min(max(phase_step / max(descend_steps, 1), 0.0), 1.0)
        z_offset = approach_height + progress * (descend_height - approach_height)
    elif phase == Phase.INSERT:
        progress = min(max(phase_step / max(insert_steps, 1), 0.0), 1.0)
        z_offset = descend_height + progress * (-insert_depth_target - descend_height)
    elif phase == Phase.DONE:
        z_offset = -insert_depth_target
    else:
        raise ValueError(f"Unsupported phase {phase}.")
    return hole_center + np.array([0.0, 0.0, z_offset])


def next_phase(
    metrics: Metrics,
    *,
    phase: Phase,
    phase_step: int,
    max_phase_steps: int,
    lateral_threshold: float,
    axis_threshold: float,
    orientation_threshold: float,
    descend_height: float,
    insert_depth_target: float,
    descend_steps: int,
    insert_steps: int,
) -> Phase:
    aligned = (
        metrics.lateral_error <= lateral_threshold
        and metrics.axis_alignment >= axis_threshold
        and metrics.orientation_error <= orientation_threshold
    )
    timed_out = phase_step >= max_phase_steps

    if phase == Phase.APPROACH:
        if (metrics.position_error <= 0.012 and aligned) or timed_out:
            return Phase.ALIGN
    elif phase == Phase.ALIGN:
        if (aligned and phase_step >= 200) or timed_out:
            return Phase.DESCEND
    elif phase == Phase.DESCEND:
        descend_complete = phase_step >= descend_steps and metrics.insertion_depth >= -descend_height - 0.01
        if (descend_complete and aligned) or timed_out:
            return Phase.INSERT
    elif phase == Phase.INSERT:
        insert_complete = phase_step >= insert_steps and metrics.insertion_depth >= insert_depth_target
        if (insert_complete and aligned) or timed_out:
            return Phase.DONE
    return phase


def run_fsm(
    *,
    config_path: Path,
    steps: int,
    approach_height: float,
    descend_height: float,
    insert_depth_target: float,
    position_gain: float,
    orientation_gain: float,
    integration_dt: float,
    damping: float,
    max_delta_norm: float,
    insert_max_delta_norm: float,
    print_every: int,
    max_phase_steps: int,
    descend_steps: int,
    insert_steps: int,
    lateral_threshold: float,
    viewer: bool,
) -> RunOutcome:
    scene_path = render_config_file(config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    config = load_scene_config(config_path if config_path.is_absolute() else ROOT / config_path)
    reset_from_config(model, data, config)

    geometry = geometry_from_config(config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    arm_ids = panda_arm_ids(model)
    hold_current_arm_position(model, data, arm_ids)

    peg_tip_site_id = model.site("peg_tip").id
    target_rotation = site_rotation(data, peg_tip_site_id)
    hole_center = hole_center_position(data, task_ids)
    phase = Phase.APPROACH
    phase_start = 0
    contact_detected = False
    hole_contact_detected = False
    metrics = collect_metrics(
        model,
        data,
        step=0,
        phase=phase,
        target_position=phase_target(
            phase=phase,
            phase_step=0,
            hole_center=hole_center,
            approach_height=approach_height,
            descend_height=descend_height,
            insert_depth_target=insert_depth_target,
            descend_steps=descend_steps,
            insert_steps=insert_steps,
        ),
        target_rotation=target_rotation,
        task_ids=task_ids,
    )
    print_metrics(metrics)

    def current_target(step: int) -> np.ndarray:
        return phase_target(
            phase=phase,
            phase_step=max(step - phase_start, 0),
            hole_center=hole_center,
            approach_height=approach_height,
            descend_height=descend_height,
            insert_depth_target=insert_depth_target,
            descend_steps=descend_steps,
            insert_steps=insert_steps,
        )

    def step_once(step: int) -> None:
        nonlocal phase, phase_start, metrics, contact_detected, hole_contact_detected
        target_position = current_target(step)
        q_target, _ = q_target_for_site_pose(
            model,
            data,
            "peg_tip",
            target_position,
            target_rotation,
            arm_ids,
            position_gain=position_gain,
            orientation_gain=orientation_gain,
            integration_dt=integration_dt,
            damping=damping,
            max_delta_norm=insert_max_delta_norm if phase == Phase.INSERT else max_delta_norm,
        )
        set_arm_position_ctrl(model, data, arm_ids, q_target)
        mujoco.mj_step(model, data)

        metrics = collect_metrics(
            model,
            data,
            step=step,
            phase=phase,
            target_position=target_position,
            target_rotation=target_rotation,
            task_ids=task_ids,
        )
        if metrics.peg_contact_count > 0 and not contact_detected:
            contact_detected = True
            print(f"event=contact_onset step={step} phase={phase.value}", flush=True)
            print_metrics(metrics)
        if metrics.peg_hole_contact_count > 0 and not hole_contact_detected:
            hole_contact_detected = True
            print(f"event=hole_contact_onset step={step} phase={phase.value}", flush=True)
            print_metrics(metrics)
        if print_every and step % print_every == 0:
            print_metrics(metrics)

        updated_phase = next_phase(
            metrics,
            phase=phase,
            phase_step=step - phase_start,
            max_phase_steps=max_phase_steps,
            lateral_threshold=lateral_threshold,
            axis_threshold=0.998,
            orientation_threshold=0.04,
            descend_height=descend_height,
            insert_depth_target=insert_depth_target,
            descend_steps=descend_steps,
            insert_steps=insert_steps,
        )
        if updated_phase != phase:
            print_metrics(metrics)
            print(f"transition {phase.value} -> {updated_phase.value} at step={step}", flush=True)
            phase = updated_phase
            phase_start = step
            metrics = collect_metrics(
                model,
                data,
                step=step,
                phase=phase,
                target_position=current_target(step),
                target_rotation=target_rotation,
                task_ids=task_ids,
            )

    if viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as handle:
            for step in range(1, steps + 1):
                if phase == Phase.DONE or not handle.is_running():
                    break
                step_once(step)
                handle.sync()
                time.sleep(model.opt.timestep)
    else:
        for step in range(1, steps + 1):
            if phase == Phase.DONE:
                break
            step_once(step)

    print_metrics(metrics)
    reached_depth = metrics.insertion_depth >= insert_depth_target
    within_radial_clearance = metrics.lateral_error <= geometry.radial_clearance
    outcome = RunOutcome(
        metrics=metrics,
        reached_depth=reached_depth,
        within_radial_clearance=within_radial_clearance,
        finished_fsm=metrics.phase == Phase.DONE,
        contact_detected=contact_detected,
        hole_contact_detected=hole_contact_detected,
    )
    print_outcome(outcome)
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run staged scripted peg-in-hole insertion.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--approach-height", type=float, default=0.18)
    parser.add_argument("--descend-height", type=float, default=0.012)
    parser.add_argument("--insert-depth", type=float, default=0.03)
    parser.add_argument("--position-gain", type=float, default=0.95)
    parser.add_argument("--orientation-gain", type=float, default=0.95)
    parser.add_argument("--integration-dt", type=float, default=1.0)
    parser.add_argument("--damping", type=float, default=0.0001)
    parser.add_argument("--max-delta-norm", type=float, default=0.04)
    parser.add_argument("--insert-max-delta-norm", type=float, default=0.006)
    parser.add_argument("--print-every", type=int, default=500)
    parser.add_argument("--max-phase-steps", type=int, default=18000)
    parser.add_argument("--descend-steps", type=int, default=6000)
    parser.add_argument("--insert-steps", type=int, default=12000)
    parser.add_argument("--lateral-threshold", type=float, default=0.004)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args(argv)

    outcome = run_fsm(
        config_path=args.config,
        steps=args.steps,
        approach_height=args.approach_height,
        descend_height=args.descend_height,
        insert_depth_target=args.insert_depth,
        position_gain=args.position_gain,
        orientation_gain=args.orientation_gain,
        integration_dt=args.integration_dt,
        damping=args.damping,
        max_delta_norm=args.max_delta_norm,
        insert_max_delta_norm=args.insert_max_delta_norm,
        print_every=args.print_every,
        max_phase_steps=args.max_phase_steps,
        descend_steps=args.descend_steps,
        insert_steps=args.insert_steps,
        lateral_threshold=args.lateral_threshold,
        viewer=args.viewer,
    )
    if args.strict and not outcome.success:
        raise RuntimeError("Scripted insertion did not satisfy strict success criteria.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
