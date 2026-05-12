from __future__ import annotations

import numpy as np
import mujoco

from stiffness_copilot_mujoco.panda_control import PandaArmIds, arm_qpos, site_jacobians


def damped_least_squares_delta_q(
    jacobian: np.ndarray,
    dx: np.ndarray,
    *,
    damping: float = 0.05,
    max_delta_norm: float = 0.04,
) -> np.ndarray:
    jacobian = np.asarray(jacobian, dtype=float)
    dx = np.asarray(dx, dtype=float)
    if jacobian.shape[0] != dx.shape[0]:
        raise ValueError(f"Jacobian rows {jacobian.shape[0]} do not match dx shape {dx.shape}.")

    lhs = jacobian @ jacobian.T + (damping**2) * np.eye(jacobian.shape[0])
    delta_q = jacobian.T @ np.linalg.solve(lhs, dx)
    norm = float(np.linalg.norm(delta_q))
    if norm > max_delta_norm:
        delta_q *= max_delta_norm / norm
    return delta_q


def q_target_for_site_position(
    model,
    data,
    site_name: str,
    target_position: np.ndarray,
    ids: PandaArmIds,
    *,
    gain: float = 0.35,
    damping: float = 0.05,
    max_delta_norm: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    site_id = model.site(site_name).id
    current_position = np.array(data.site_xpos[site_id], dtype=float)
    dx = gain * (np.asarray(target_position, dtype=float) - current_position)
    delta_q = damped_least_squares_delta_q(
        site_jacobians(model, data, site_name, ids)[0],
        dx,
        damping=damping,
        max_delta_norm=max_delta_norm,
    )
    return arm_qpos(data, ids) + delta_q, dx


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


def q_target_for_site_pose(
    model,
    data,
    site_name: str,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    ids: PandaArmIds,
    *,
    position_gain: float = 0.35,
    orientation_gain: float = 0.35,
    orientation_weight: float = 0.5,
    damping: float = 0.05,
    max_delta_norm: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    site_id = model.site(site_name).id
    current_position = np.array(data.site_xpos[site_id], dtype=float)
    position_error = position_gain * (np.asarray(target_position, dtype=float) - current_position)
    rotation_error = orientation_gain * orientation_error(site_rotation(data, site_id), target_rotation)
    jacp, jacr = site_jacobians(model, data, site_name, ids)
    jacobian = np.vstack([jacp, orientation_weight * jacr])
    dx = np.concatenate([position_error, orientation_weight * rotation_error])
    delta_q = damped_least_squares_delta_q(
        jacobian,
        dx,
        damping=damping,
        max_delta_norm=max_delta_norm,
    )
    return arm_qpos(data, ids) + delta_q, dx


def solve_site_pose_ik(
    model,
    data,
    site_name: str,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    ids: PandaArmIds,
    *,
    iterations: int = 12,
    position_gain: float = 0.7,
    orientation_gain: float = 0.7,
    orientation_weight: float = 1.0,
    damping: float = 0.05,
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
            orientation_weight=orientation_weight,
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
