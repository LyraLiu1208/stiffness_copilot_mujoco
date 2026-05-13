from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.render_scene_xml import ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_impedance import load_task_space_impedance_gains, task_space_impedance_torque
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.pose_math import site_rotation
from stiffness_copilot_mujoco.rollout_observation import reset_from_config
from stiffness_copilot_mujoco.scene_metrics import hole_center_position, load_scene_config, peg_hole_ids, peg_tip_position


DEFAULT_TORQUE_CONFIG = PROJECT_ROOT / "configs" / "scenes" / "panda_peg_in_hole_torque.yaml"
DEFAULT_GAIN_CONFIG = PROJECT_ROOT / "configs" / "controllers" / "fixed_impedance.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate fixed task-space impedance in free space.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TORQUE_CONFIG)
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    parser.add_argument("--gain-profile", default=None)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--target-offset", type=float, nargs=3, default=[0.0, 0.0, 0.16])
    parser.add_argument("--print-every", type=int, default=250)
    args = parser.parse_args(argv)

    scene_path = render_config_file(args.config)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    scene_config = load_scene_config(args.config)
    reset_from_config(model, data, scene_config)

    arm_ids = panda_arm_ids(model)
    nullspace_target_qpos = arm_qpos(data, arm_ids)
    task_ids = peg_hole_ids(model, segments=int(scene_config["hole"]["segments"]))
    target_position = hole_center_position(data, task_ids) + np.asarray(args.target_offset, dtype=float)
    target_rotation = site_rotation(data, model.site("peg_tip").id)
    gain_profile, gains = load_task_space_impedance_gains(args.gain_config, args.gain_profile)

    initial_error = float(np.linalg.norm(target_position - peg_tip_position(data, task_ids)))
    max_torque = 0.0
    for step in range(args.steps):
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
        max_torque = max(max_torque, float(np.max(np.abs(command.torque))))
        set_arm_torque_ctrl(model, data, arm_ids, command.torque)
        mujoco.mj_step(model, data)

        if args.print_every and step % args.print_every == 0:
            print(
                f"step={step} "
                f"pos_err={np.linalg.norm(command.position_error):.6f} "
                f"ori_err={np.linalg.norm(command.orientation_error):.6f} "
                f"max_tau={max_torque:.3f}"
            )

    final_error = float(np.linalg.norm(target_position - peg_tip_position(data, task_ids)))
    print(f"rendered_scene={scene_path}")
    print(f"gain_profile={gain_profile}")
    print(f"initial_position_error={initial_error:.6f}")
    print(f"final_position_error={final_error:.6f}")
    print(f"max_abs_commanded_torque={max_torque:.3f}")
    return 0 if np.isfinite(final_error) and final_error < initial_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
