from __future__ import annotations

import mujoco
import numpy as np

from stiffness_copilot_mujoco.panda_control import PandaArmIds, arm_qpos, site_jacobians


def site_rotation(data, site_id: int) -> np.ndarray:
    return np.array(data.site_xmat[site_id], dtype=float).reshape(3, 3)


def orientation_error(current_rotation: np.ndarray, target_rotation: np.ndarray) -> np.ndarray:
    current = np.asarray(current_rotation, dtype=float).reshape(3, 3)
    target = np.asarray(target_rotation, dtype=float).reshape(3, 3)
    return 0.5 * (
        np.cross(current[:, 0], target[:, 0])
        + np.cross(current[:, 1], target[:, 1])
        + np.cross(current[:, 2], target[:, 2])
    )


def site_twist_error(
    data,
    site_id: int,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    *,
    position_gain: float = 0.95,
    orientation_gain: float = 0.95,
    integration_dt: float = 1.0,
) -> np.ndarray:
    position_error = np.asarray(target_position, dtype=float) - np.array(data.site_xpos[site_id], dtype=float)
    rotation_error = orientation_error(site_rotation(data, site_id), np.asarray(target_rotation, dtype=float))
    return np.concatenate(
        [
            position_gain * position_error / integration_dt,
            orientation_gain * rotation_error / integration_dt,
        ]
    )


def differential_ik_delta_q(
    jacobian: np.ndarray,
    twist_error: np.ndarray,
    *,
    damping: float = 1e-4,
    max_delta_norm: float = 0.04,
) -> np.ndarray:
    """Differential IK step adapted from the mjctrl reference controllers."""
    jacobian = np.asarray(jacobian, dtype=float)
    twist_error = np.asarray(twist_error, dtype=float)
    if jacobian.shape[0] != twist_error.shape[0]:
        raise ValueError(f"Jacobian rows {jacobian.shape[0]} do not match twist shape {twist_error.shape}.")

    if damping > 0.0:
        lhs = jacobian @ jacobian.T + (damping**2) * np.eye(jacobian.shape[0])
        delta_q = jacobian.T @ np.linalg.solve(lhs, twist_error)
    else:
        delta_q = np.linalg.pinv(jacobian) @ twist_error

    norm = float(np.linalg.norm(delta_q))
    if norm > max_delta_norm:
        delta_q *= max_delta_norm / norm
    return delta_q


def q_target_for_site_pose(
    model,
    data,
    site_name: str,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    ids: PandaArmIds,
    *,
    position_gain: float = 0.95,
    orientation_gain: float = 0.95,
    integration_dt: float = 1.0,
    damping: float = 1e-4,
    max_delta_norm: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    site_id = model.site(site_name).id
    jacp, jacr = site_jacobians(model, data, site_name, ids)
    jacobian = np.vstack([jacp, jacr])
    twist_error = site_twist_error(
        data,
        site_id,
        target_position,
        target_rotation,
        position_gain=position_gain,
        orientation_gain=orientation_gain,
        integration_dt=integration_dt,
    )
    delta_q = differential_ik_delta_q(
        jacobian,
        twist_error,
        damping=damping,
        max_delta_norm=max_delta_norm,
    )
    return arm_qpos(data, ids) + delta_q, twist_error


def solve_site_pose_ik(
    model,
    data,
    site_name: str,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    ids: PandaArmIds,
    *,
    iterations: int = 12,
    position_gain: float = 0.95,
    orientation_gain: float = 0.95,
    integration_dt: float = 1.0,
    damping: float = 1e-4,
    max_delta_norm: float = 0.04,
) -> np.ndarray:
    ik_data = type(data)(model)
    ik_data.qpos[:] = data.qpos
    ik_data.qvel[:] = 0.0

    mujoco.mj_forward(model, ik_data)
    for _ in range(iterations):
        q_target, _ = q_target_for_site_pose(
            model,
            ik_data,
            site_name,
            target_position,
            target_rotation,
            ids,
            position_gain=position_gain,
            orientation_gain=orientation_gain,
            integration_dt=integration_dt,
            damping=damping,
            max_delta_norm=max_delta_norm,
        )
        for idx, qpos_addr in enumerate(ids.qpos_addrs):
            joint_id = ids.joint_ids[idx]
            low, high = model.jnt_range[joint_id]
            ik_data.qpos[qpos_addr] = np.clip(q_target[idx], low, high)
        ik_data.qvel[:] = 0.0
        mujoco.mj_forward(model, ik_data)

    return arm_qpos(ik_data, ids)
