from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.render_scene_xml import ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.episode import (
    FsmState,
    apply_contact_friction_scale,
    collect_step,
    load_scenario_config,
    next_phase,
    phase_target,
    reset_from_config,
    sample_scenario,
)
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_impedance import TaskSpaceImpedanceGains, task_space_impedance_torque
from stiffness_copilot_mujoco.opspace_position import site_rotation
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.scene_metrics import (
    contact_metrics,
    geometry_from_config,
    hole_center_position,
    hole_insertion_axis_world,
    insertion_depth,
    lateral_error,
    peg_axis_alignment,
    peg_hole_ids,
    peg_tip_position,
)


DEFAULT_SCENARIO_CONFIG = PROJECT_ROOT / "configs" / "scenarios" / "scripted_data.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one scripted FSM episode with fixed task-space impedance.")
    parser.add_argument("--scenario", default="nominal_initial_noise")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario-config", type=Path, default=DEFAULT_SCENARIO_CONFIG)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--print-every", type=int, default=500)
    args = parser.parse_args(argv)

    scenario_config = load_scenario_config(args.scenario_config)
    defaults = scenario_config["defaults"]
    scene_config, scenario, sampled = sample_scenario(args.scenario, args.seed, scenario_config)
    scene_config["scene"] = dict(scene_config["scene"])
    scene_config["scene"]["actuator_mode"] = "torque"
    scene_config["scene"]["output"] = "models/generated/fixed_impedance_episode_scene.xml"
    thresholds = {**defaults["thresholds"], **scenario.get("thresholds", {})}

    temp_config_path = PROJECT_ROOT / "models" / "generated" / "fixed_impedance_episode_scene.yaml"
    temp_config_path.parent.mkdir(parents=True, exist_ok=True)
    temp_config_path.write_text(yaml.safe_dump(scene_config, sort_keys=False), encoding="utf-8")
    scene_path = render_config_file(temp_config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)

    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    apply_contact_friction_scale(model, task_ids, float(sampled["friction_scale"]))
    arm_ids = panda_arm_ids(model)
    nullspace_target_qpos = arm_qpos(data, arm_ids)
    target_rotation = site_rotation(data, model.site("peg_tip").id)
    hole_center = hole_center_position(data, task_ids)
    reference_xy_offset = np.array(sampled["reference_xy_offset"], dtype=float)
    gains = TaskSpaceImpedanceGains()
    fsm = FsmState()

    max_steps = int(args.max_steps if args.max_steps is not None else scenario.get("max_steps", defaults["max_steps"]))
    contact_detected = False
    hole_contact_detected = False
    max_normal_force = 0.0
    max_abs_torque = 0.0
    final_info = None
    for step in range(max_steps + 1):
        phase_step = step - fsm.phase_start
        target_position = phase_target(
            phase=fsm.phase,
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
            phase=fsm.phase,
        )
        final_info = info
        contacts = contact_metrics(model, data, task_ids)
        contact_detected = contact_detected or contacts.peg_contact_count > 0
        hole_contact_detected = hole_contact_detected or contacts.peg_hole_contact_count > 0
        max_normal_force = max(max_normal_force, contacts.peg_normal_force)

        lateral = lateral_error(data, task_ids)
        axis = peg_axis_alignment(data, task_ids, hole_insertion_axis_world())
        insertion = insertion_depth(data, task_ids)
        next_name = next_phase(
            phase=fsm.phase,
            phase_step=phase_step,
            position_error=float(np.linalg.norm(target_position - peg_tip_position(data, task_ids))),
            lateral=lateral,
            axis_alignment=axis,
            orient_error=float(info[3]),
            max_phase_steps=int(defaults["max_phase_steps"]),
            lateral_threshold=float(thresholds["lateral_success"]),
            axis_threshold=float(thresholds["axis_success"]),
            orientation_threshold=float(thresholds["orientation_success"]),
            insertion=insertion,
            descend_height=float(defaults["descend_height"]),
            insert_depth_target=float(defaults["insert_depth"]),
            descend_steps=int(defaults["descend_steps"]),
            insert_steps=int(defaults["insert_steps"]),
        )
        if next_name != fsm.phase:
            fsm.phase = next_name
            fsm.phase_start = step
        if fsm.phase == "done" or step >= max_steps:
            break

        command = task_space_impedance_torque(
            model,
            data,
            site_name="peg_tip",
            target_position=target_position,
            target_rotation=target_rotation,
            arm_ids=arm_ids,
            gains=gains,
            nullspace_target_qpos=nullspace_target_qpos,
        )
        max_abs_torque = max(max_abs_torque, float(np.max(np.abs(command.torque))))
        set_arm_torque_ctrl(model, data, arm_ids, command.torque)
        mujoco.mj_step(model, data)

        if args.print_every and step % args.print_every == 0:
            print(
                f"step={step} phase={fsm.phase} "
                f"pos_err={np.linalg.norm(command.position_error):.6f} "
                f"lat={lateral:.6f} depth={insertion:.6f} "
                f"hole_contacts={contacts.peg_hole_contact_count} "
                f"normal={contacts.peg_normal_force:.3f}"
            )

    assert final_info is not None
    print(f"rendered_scene={scene_path}")
    print(f"scenario={args.scenario} seed={args.seed} steps={step} final_phase={fsm.phase}")
    print(f"final_depth={float(final_info[0]):.6f}")
    print(f"final_lateral_error={float(final_info[1]):.6f}")
    print(f"final_axis_alignment={float(final_info[2]):.6f}")
    print(f"final_orientation_error={float(final_info[3]):.6f}")
    print(f"contact_detected={contact_detected}")
    print(f"hole_contact_detected={hole_contact_detected}")
    print(f"max_normal_force={max_normal_force:.3f}")
    print(f"max_abs_commanded_torque={max_abs_torque:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
