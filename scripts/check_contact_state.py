from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from stiffness_copilot_mujoco.contact.state import ContactQuery, extract_contact_state
from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains, task_space_impedance_torque
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.pose_math import site_rotation
from stiffness_copilot_mujoco.rollout_observation import reset_from_config
from stiffness_copilot_mujoco.metrics.task_metrics import geometry_from_config, hole_center_position, load_scene_config
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids
from stiffness_copilot_mujoco.sim.scene import ROOT as PROJECT_ROOT, render_config_file


DEFAULT_TORQUE_CONFIG = PROJECT_ROOT / "configs" / "scenes" / "panda_peg_in_hole_torque.yaml"
DEFAULT_GAIN_CONFIG = PROJECT_ROOT / "configs" / "controllers" / "fixed_impedance.yaml"


def _assert_no_contact(state) -> None:
    if state.in_contact:
        raise AssertionError("Expected no contact.")
    if state.normal_force != 0.0 or state.tangential_force != 0.0 or state.penetration_depth != 0.0:
        raise AssertionError("No-contact state has nonzero force or penetration.")
    if np.linalg.norm(state.contact_point_world) != 0.0 or np.linalg.norm(state.contact_normal_world) != 0.0:
        raise AssertionError("No-contact state has nonzero point or normal.")


def _assert_contact(state) -> None:
    if not state.in_contact:
        raise AssertionError("Expected contact.")
    if state.normal_force < 0.0 or state.tangential_force < 0.0 or state.penetration_depth < 0.0:
        raise AssertionError("Contact state has negative force or penetration.")
    normal_norm = float(np.linalg.norm(state.contact_normal_world))
    if abs(normal_norm - 1.0) > 1e-5:
        raise AssertionError(f"Contact normal norm must be 1, got {normal_norm}.")
    if not np.all(np.isfinite(state.contact_point_world)) or not np.all(np.isfinite(state.contact_normal_world)):
        raise AssertionError("Contact point or normal contains non-finite values.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sanity-check world-frame ContactState extraction.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TORQUE_CONFIG)
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    parser.add_argument("--max-steps", type=int, default=5000)
    args = parser.parse_args(argv)

    scene_path = render_config_file(args.config)
    scene_config = load_scene_config(args.config)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)

    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    arm_ids = panda_arm_ids(model)
    nullspace_target_qpos = arm_qpos(data, arm_ids)
    _, gains = load_task_space_impedance_gains(args.gain_config, "nominal")
    hole_center = hole_center_position(data, task_ids)
    target_rotation = site_rotation(data, model.site("peg_tip").id)

    no_contact = extract_contact_state(ContactQuery(model=model, data=data, task_ids=task_ids))
    _assert_no_contact(no_contact)

    contact_state = None
    for step in range(args.max_steps):
        progress = min(step / max(args.max_steps - 1, 1), 1.0)
        z_offset = 0.18 + progress * (-0.03 - 0.18)
        target_position = hole_center + np.array([0.030, 0.0, z_offset], dtype=float)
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
        set_arm_torque_ctrl(model, data, arm_ids, command.torque)
        mujoco.mj_step(model, data)
        state = extract_contact_state(ContactQuery(model=model, data=data, task_ids=task_ids))
        if state.in_contact:
            contact_state = state
            break

    if contact_state is None:
        raise AssertionError("Did not observe peg-hole contact during contact-state check.")
    _assert_contact(contact_state)
    print(
        "contact_state_check_ok "
        f"normal_force={contact_state.normal_force:.6f} "
        f"tangential_force={contact_state.tangential_force:.6f} "
        f"penetration={contact_state.penetration_depth:.8f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
