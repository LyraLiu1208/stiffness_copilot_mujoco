from __future__ import annotations

import mujoco
import numpy as np

from stiffness_copilot_mujoco.metrics.task_metrics import (
    hole_center_position,
    hole_insertion_axis_world,
    insertion_depth,
    peg_axis_error,
    peg_tip_position,
)
from stiffness_copilot_mujoco.sim.ids import PegHoleIds


TASK_STATE_DIM = 8


def _body_rotation(data: mujoco.MjData, body_id: int) -> np.ndarray:
    return np.asarray(data.xmat[body_id], dtype=float).reshape(3, 3)


def _peg_yaw_world(data: mujoco.MjData, ids: PegHoleIds) -> float:
    rotation = _body_rotation(data, ids.peg_body)
    x_axis = rotation[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


def peg_hole_task_state(data: mujoco.MjData, ids: PegHoleIds, *, hole_clearance_delta: float = 0.0) -> np.ndarray:
    """Return the privileged peg-in-hole state used for non-vision labels.

    The current hole frame is aligned with the world frame in the active scene,
    so the relative position is represented directly in world axes.
    """

    relative_tip = peg_tip_position(data, ids) - hole_center_position(data, ids)
    tilt_error = peg_axis_error(data, ids, hole_insertion_axis_world())
    return np.array(
        [
            relative_tip[0],
            relative_tip[1],
            relative_tip[2],
            tilt_error[0],
            tilt_error[1],
            _peg_yaw_world(data, ids),
            insertion_depth(data, ids),
            hole_clearance_delta,
        ],
        dtype=float,
    )
