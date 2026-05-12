from __future__ import annotations

import argparse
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

from scripts.render_scene_xml import render_config_file
from stiffness_copilot_mujoco.episode import (
    DEFAULT_SCENARIO_CONFIG,
    PHASE_TO_ID,
    _write_temp_scene_config,
    apply_contact_friction_scale,
    collect_step,
    load_scenario_config,
    next_phase,
    phase_target,
    reset_from_config,
    sample_scenario,
)
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_position import q_target_for_site_pose, site_rotation
from stiffness_copilot_mujoco.panda_control import hold_current_arm_position, panda_arm_ids, set_arm_position_ctrl
from stiffness_copilot_mujoco.scene_metrics import geometry_from_config, hole_center_position, peg_hole_ids, peg_tip_position


def print_step(
    *,
    step: int,
    phase: str,
    info: np.ndarray,
    contact_onset: bool = False,
    hole_contact_onset: bool = False,
) -> None:
    fields = [
        f"step={step}",
        f"phase={phase}",
        f"depth={float(info[0]):.6g}",
        f"lat={float(info[1]):.6g}",
        f"axis={float(info[2]):.6g}",
        f"ori={float(info[3]):.6g}",
        f"contacts={int(info[4])}",
        f"hole_contacts={int(info[5])}",
        f"normal_force={float(info[6]):.6g}",
    ]
    if contact_onset:
        fields.append("event=contact_onset")
    if hole_contact_onset:
        fields.append("event=hole_contact_onset")
    print(" ".join(fields), flush=True)


def run_viewed_episode(
    *,
    scenario_name: str,
    seed: int,
    scenario_config_path: Path,
    max_steps: int | None,
    print_every: int,
    viewer: bool,
    realtime_speed: float,
) -> None:
    scenario_config = load_scenario_config(scenario_config_path)
    defaults = scenario_config["defaults"]
    scene_config, scenario, sampled = sample_scenario(scenario_name, seed, scenario_config)
    thresholds = {**defaults["thresholds"], **scenario.get("thresholds", {})}

    temp_config_path = _write_temp_scene_config(scene_config)
    scene_path = render_config_file(temp_config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)

    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    apply_contact_friction_scale(model, task_ids, float(sampled["friction_scale"]))
    arm_ids = panda_arm_ids(model)
    hold_current_arm_position(model, data, arm_ids)

    peg_tip_site_id = model.site("peg_tip").id
    target_rotation = site_rotation(data, peg_tip_site_id)
    hole_center = hole_center_position(data, task_ids)
    reference_xy_offset = np.array(sampled["reference_xy_offset"], dtype=float)

    phase = "approach"
    phase_start = 0
    contact_detected = False
    hole_contact_detected = False
    steps = int(max_steps if max_steps is not None else scenario.get("max_steps", defaults["max_steps"]))

    print(
        " ".join(
            [
                f"scenario={scenario_name}",
                f"seed={seed}",
                f"sampled_hole_xy={sampled['hole_xy']}",
                f"sampled_ref_xy={sampled['reference_xy_offset']}",
                f"friction_scale={sampled['friction_scale']:.6g}",
            ]
        ),
        flush=True,
    )

    def step_once(step: int) -> bool:
        nonlocal phase, phase_start, contact_detected, hole_contact_detected
        phase_step = step - phase_start
        target_position = phase_target(
            phase=phase,
            phase_step=phase_step,
            hole_center=hole_center,
            reference_xy_offset=reference_xy_offset,
            approach_height=float(defaults["approach_height"]),
            descend_height=float(defaults["descend_height"]),
            insert_depth_target=float(defaults["insert_depth"]),
            descend_steps=int(defaults["descend_steps"]),
            insert_steps=int(defaults["insert_steps"]),
        )
        _, _, info = collect_step(
            model,
            data,
            arm_ids=arm_ids,
            task_ids=task_ids,
            target_position=target_position,
            target_rotation=target_rotation,
            phase=phase,
        )

        contact_onset = int(info[4]) > 0 and not contact_detected
        hole_contact_onset = int(info[5]) > 0 and not hole_contact_detected
        contact_detected = contact_detected or int(info[4]) > 0
        hole_contact_detected = hole_contact_detected or int(info[5]) > 0
        if step == 0 or contact_onset or hole_contact_onset or (print_every > 0 and step % print_every == 0):
            print_step(
                step=step,
                phase=phase,
                info=info,
                contact_onset=contact_onset,
                hole_contact_onset=hole_contact_onset,
            )

        next_name = next_phase(
            phase=phase,
            phase_step=phase_step,
            position_error=float(np.linalg.norm(target_position - peg_tip_position(data, task_ids))),
            lateral=float(info[1]),
            axis_alignment=float(info[2]),
            orient_error=float(info[3]),
            max_phase_steps=int(defaults["max_phase_steps"]),
            lateral_threshold=float(thresholds["lateral_success"]),
            axis_threshold=float(thresholds["axis_success"]),
            orientation_threshold=float(thresholds["orientation_success"]),
            insertion=float(info[0]),
            descend_height=float(defaults["descend_height"]),
            insert_depth_target=float(defaults["insert_depth"]),
            descend_steps=int(defaults["descend_steps"]),
            insert_steps=int(defaults["insert_steps"]),
        )
        if next_name != phase:
            print(f"transition {phase} -> {next_name} at step={step}", flush=True)
            phase = next_name
            phase_start = step
        if phase == "done" or step >= steps:
            return False

        q_target, _ = q_target_for_site_pose(
            model,
            data,
            "peg_tip",
            target_position,
            target_rotation,
            arm_ids,
            position_gain=float(defaults["position_gain"]),
            orientation_gain=float(defaults["orientation_gain"]),
            integration_dt=float(defaults["integration_dt"]),
            damping=float(defaults["damping"]),
            max_delta_norm=float(defaults["insert_max_delta_norm"] if phase == "insert" else defaults["max_delta_norm"]),
        )
        set_arm_position_ctrl(model, data, arm_ids, q_target)
        mujoco.mj_step(model, data)
        return True

    if viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as handle:
            for step in range(steps + 1):
                if not handle.is_running():
                    break
                keep_running = step_once(step)
                handle.sync()
                if not keep_running:
                    break
                time.sleep(model.opt.timestep / max(realtime_speed, 1e-6))
    else:
        for step in range(steps + 1):
            if not step_once(step):
                break

    print(
        " ".join(
            [
                f"final_phase={phase}",
                f"contact_detected={contact_detected}",
                f"hole_contact_detected={hole_contact_detected}",
            ]
        ),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View one sampled Phase 3 scripted episode.")
    parser.add_argument("--scenario-config", type=Path, default=DEFAULT_SCENARIO_CONFIG)
    parser.add_argument("--scenario", default="nominal_initial_noise")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--print-every", type=int, default=500)
    parser.add_argument("--realtime-speed", type=float, default=1.0)
    parser.add_argument("--no-viewer", action="store_true", help="Run the same rollout without opening MuJoCo viewer.")
    args = parser.parse_args(argv)

    scenario_config = args.scenario_config if args.scenario_config.is_absolute() else ROOT / args.scenario_config
    run_viewed_episode(
        scenario_name=args.scenario,
        seed=args.seed,
        scenario_config_path=scenario_config,
        max_steps=args.max_steps,
        print_every=args.print_every,
        viewer=not args.no_viewer,
        realtime_speed=args.realtime_speed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
