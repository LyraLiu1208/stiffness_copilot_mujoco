from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.render_scene_xml import DEFAULT_CONFIG, ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.episode import reset_from_config
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_position import q_target_for_site_pose, site_rotation
from stiffness_copilot_mujoco.panda_control import panda_arm_ids, set_arm_position_ctrl
from stiffness_copilot_mujoco.scene_metrics import hole_center_position, load_scene_config, peg_hole_ids, peg_tip_position


DEFAULT_CONTROLLER_CONFIG = PROJECT_ROOT / "configs" / "controllers" / "kinematic_pose.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the kinematic pose controller in free space.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--controller-config", type=Path, default=DEFAULT_CONTROLLER_CONFIG)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--target-offset", type=float, nargs=3, default=[0.0, 0.0, 0.18])
    parser.add_argument("--position-gain", type=float)
    parser.add_argument("--orientation-gain", type=float)
    parser.add_argument("--integration-dt", type=float)
    parser.add_argument("--damping", type=float)
    parser.add_argument("--max-delta-norm", type=float)
    parser.add_argument("--print-every", type=int, default=500)
    args = parser.parse_args(argv)
    controller_config = args.controller_config if args.controller_config.is_absolute() else PROJECT_ROOT / args.controller_config
    defaults = yaml.safe_load(controller_config.read_text(encoding="utf-8"))["controller"]
    position_gain = float(defaults["position_gain"] if args.position_gain is None else args.position_gain)
    orientation_gain = float(defaults["orientation_gain"] if args.orientation_gain is None else args.orientation_gain)
    integration_dt = float(defaults["integration_dt"] if args.integration_dt is None else args.integration_dt)
    damping = float(defaults["damping"] if args.damping is None else args.damping)
    max_delta_norm = float(defaults["max_delta_norm"] if args.max_delta_norm is None else args.max_delta_norm)

    scene_path = render_config_file(args.config)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    scene_config = load_scene_config(config_path)
    reset_from_config(model, data, scene_config)

    arm_ids = panda_arm_ids(model)
    task_ids = peg_hole_ids(model, segments=int(scene_config["hole"]["segments"]))
    target_position = hole_center_position(data, task_ids) + np.asarray(args.target_offset, dtype=float)
    target_rotation = site_rotation(data, model.site("peg_tip").id)
    initial_error = float(np.linalg.norm(target_position - peg_tip_position(data, task_ids)))

    for step in range(args.steps):
        q_target, twist = q_target_for_site_pose(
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
            max_delta_norm=max_delta_norm,
        )
        set_arm_position_ctrl(model, data, arm_ids, q_target)
        mujoco.mj_step(model, data)

        if args.print_every and step % args.print_every == 0:
            print(
                f"step={step} "
                f"pos_err={np.linalg.norm(target_position - peg_tip_position(data, task_ids)):.6f} "
                f"twist_norm={np.linalg.norm(twist):.6f}"
            )

    final_error = float(np.linalg.norm(target_position - peg_tip_position(data, task_ids)))
    print(f"rendered_scene={scene_path}")
    print(f"initial_position_error={initial_error:.6f}")
    print(f"final_position_error={final_error:.6f}")
    return 0 if np.isfinite(final_error) and final_error < initial_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
