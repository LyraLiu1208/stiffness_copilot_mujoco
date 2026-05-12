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

from scripts.render_scene_xml import DEFAULT_CONFIG, render_config_file
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.panda_control import hold_current_arm_position, panda_arm_ids, set_arm_position_ctrl
from stiffness_copilot_mujoco.opspace_position import orientation_error, q_target_for_site_pose, site_rotation
from stiffness_copilot_mujoco.scene_metrics import (
    geometry_from_config,
    hole_center_position,
    hole_insertion_axis_world,
    lateral_error,
    load_scene_config,
    peg_axis_alignment,
    peg_hole_ids,
    peg_tip_position,
)


def run_demo(
    *,
    config_path: Path,
    steps: int,
    approach_height: float,
    position_gain: float,
    orientation_gain: float,
    integration_dt: float,
    damping: float,
    max_delta_norm: float,
    viewer: bool,
) -> dict[str, float]:
    scene_path = render_config_file(config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)

    config = load_scene_config(config_path if config_path.is_absolute() else ROOT / config_path)
    initial_keyframe = str(config["scene"].get("initial_keyframe", ""))
    if initial_keyframe:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, initial_keyframe)
        if key_id < 0:
            raise KeyError(f"MuJoCo keyframe {initial_keyframe!r} was not found.")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    geometry = geometry_from_config(config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    arm_ids = panda_arm_ids(model)
    hold_current_arm_position(model, data, arm_ids)

    peg_tip_site_id = model.site("peg_tip").id
    target = hole_center_position(data, task_ids) + np.array([0.0, 0.0, approach_height])
    target_rotation = site_rotation(data, peg_tip_site_id)
    target_axis = hole_insertion_axis_world()
    initial_error = float(np.linalg.norm(peg_tip_position(data, task_ids) - target))
    initial_alignment = peg_axis_alignment(data, task_ids, target_axis)
    initial_orientation_error = float(
        np.linalg.norm(orientation_error(site_rotation(data, peg_tip_site_id), target_rotation))
    )

    def step_once() -> None:
        q_target, _ = q_target_for_site_pose(
            model,
            data,
            "peg_tip",
            target,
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

    if viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as handle:
            for _ in range(steps):
                if not handle.is_running():
                    break
                step_once()
                handle.sync()
                time.sleep(model.opt.timestep)
    else:
        for _ in range(steps):
            step_once()

    final_error = float(np.linalg.norm(peg_tip_position(data, task_ids) - target))
    final_alignment = peg_axis_alignment(data, task_ids, target_axis)
    final_orientation_error = float(
        np.linalg.norm(orientation_error(site_rotation(data, peg_tip_site_id), target_rotation))
    )
    return {
        "initial_error": initial_error,
        "final_error": final_error,
        "initial_axis_alignment": initial_alignment,
        "final_axis_alignment": final_alignment,
        "initial_orientation_error": initial_orientation_error,
        "final_orientation_error": final_orientation_error,
        "lateral_error_to_hole": lateral_error(data, task_ids),
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "target_z": float(target[2]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Move Panda-held peg_tip toward a pre-insertion target.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--approach-height", type=float, default=0.18)
    parser.add_argument("--position-gain", type=float, default=0.7)
    parser.add_argument("--orientation-gain", type=float, default=0.7)
    parser.add_argument("--integration-dt", type=float, default=1.0)
    parser.add_argument("--damping", type=float, default=0.0001)
    parser.add_argument("--max-delta-norm", type=float, default=0.08)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args(argv)

    result = run_demo(
        config_path=args.config,
        steps=args.steps,
        approach_height=args.approach_height,
        position_gain=args.position_gain,
        orientation_gain=args.orientation_gain,
        integration_dt=args.integration_dt,
        damping=args.damping,
        max_delta_norm=args.max_delta_norm,
        viewer=args.viewer,
    )
    for key, value in result.items():
        print(f"{key}: {value:.6g}")
    if result["final_error"] >= result["initial_error"]:
        raise RuntimeError("Approach demo did not reduce peg_tip target error.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
