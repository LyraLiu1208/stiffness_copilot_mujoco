from __future__ import annotations

import numpy as np

from stiffness_copilot_mujoco.panda_control import PandaArmIds, arm_qpos, site_jacobian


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
        site_jacobian(model, data, site_name, ids),
        dx,
        damping=damping,
        max_delta_norm=max_delta_norm,
    )
    return arm_qpos(data, ids) + delta_q, dx

