from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from stiffness_copilot_mujoco.paths import FR3_SCENE, PANDA_SCENE


def _joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, joint_id: int) -> float:
    return float(data.qpos[model.jnt_qposadr[joint_id]])


def _arm_actuator_joint_ids(model: mujoco.MjModel, *, arm_dofs: int = 7) -> list[int]:
    joint_ids: list[int] = []
    for actuator_id in range(model.nu):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if joint_id < 0:
            continue
        joint_type = int(model.jnt_type[joint_id])
        if joint_type == mujoco.mjtJoint.mjJNT_HINGE:
            joint_ids.append(joint_id)
        if len(joint_ids) == arm_dofs:
            break
    if len(joint_ids) != arm_dofs:
        raise RuntimeError(f"Expected {arm_dofs} arm actuators, found {len(joint_ids)}.")
    return joint_ids


def run_joint_control_smoke(
    scene_path: Path,
    *,
    steps: int = 500,
    delta: float = 0.05,
    arm_dofs: int = 7,
) -> dict[str, float | int | str]:
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Franka scene not found: {scene_path}. Run scripts/fetch_menagerie.sh first."
        )

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    joint_ids = _arm_actuator_joint_ids(model, arm_dofs=arm_dofs)
    initial = np.array([_joint_qpos(model, data, joint_id) for joint_id in joint_ids])
    target = initial.copy()
    target[0] += delta

    for actuator_id in range(arm_dofs):
        low, high = model.actuator_ctrlrange[actuator_id]
        target[actuator_id] = np.clip(target[actuator_id], low, high)
        data.ctrl[actuator_id] = target[actuator_id]

    for _ in range(steps):
        mujoco.mj_step(model, data)

    final = np.array([_joint_qpos(model, data, joint_id) for joint_id in joint_ids])
    motion_norm = float(np.linalg.norm(final - initial))
    commanded_motion = float(abs(target[0] - initial[0]))

    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("Franka MuJoCo state became non-finite during joint-control smoke test.")
    if commanded_motion > 1e-9 and motion_norm <= 1e-4:
        raise RuntimeError("Joint-control smoke test did not produce measurable arm motion.")

    return {
        "scene": str(scene_path),
        "mujoco_version": mujoco.__version__,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "steps": int(steps),
        "time": float(data.time),
        "commanded_joint0_delta": commanded_motion,
        "arm_motion_norm": motion_norm,
        "qvel_norm": float(np.linalg.norm(data.qvel)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a small arm joint command to a Franka scene.")
    parser.add_argument("--robot", choices=("panda", "fr3"), default="panda")
    parser.add_argument("--scene", type=Path, help="Optional explicit MJCF scene path.")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--delta", type=float, default=0.05)
    args = parser.parse_args(argv)

    scene = args.scene or (PANDA_SCENE if args.robot == "panda" else FR3_SCENE)
    result = run_joint_control_smoke(scene, steps=args.steps, delta=args.delta)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

