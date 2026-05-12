from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Field:
    name: str
    width: int
    unit: str
    description: str


OBS_FIELDS = (
    Field("ee_position", 3, "m", "peg_tip site position in world frame"),
    Field("ee_rotation_matrix", 9, "unitless", "peg_tip site rotation matrix, row-major"),
    Field("ee_linear_velocity", 3, "m/s", "peg_tip translational velocity in world frame"),
    Field("ee_angular_velocity", 3, "rad/s", "peg_tip angular velocity in world frame"),
    Field("peg_position", 3, "m", "peg body position in world frame"),
    Field("peg_rotation_matrix", 9, "unitless", "peg body rotation matrix, row-major"),
    Field("hole_position", 3, "m", "hole_center site position in world frame"),
    Field("relative_peg_hole_position", 3, "m", "peg_tip minus hole_center in world frame"),
    Field("insertion_depth", 1, "m", "positive depth along the hole insertion axis"),
    Field("lateral_error", 1, "m", "radial peg_tip error around the hole axis"),
    Field("axis_alignment", 1, "unitless", "dot product between peg local axis and hole axis"),
    Field("orientation_error", 1, "rad", "norm of task-space orientation error vector"),
    Field("contact_state", 1, "id", "0 no peg contact, 1 peg non-hole contact, 2 peg-hole contact"),
    Field("normal_force_proxy", 1, "N", "sum of MuJoCo normal contact force magnitudes on peg contacts"),
)

U_REF_FIELDS = (
    Field("target_position", 3, "m", "scripted FSM desired peg_tip position in world frame"),
    Field("target_rotation_matrix", 9, "unitless", "scripted desired peg_tip rotation, row-major"),
    Field("delta_position", 3, "m", "target_position minus current ee_position"),
    Field("delta_orientation_error", 3, "rad", "task-space orientation error vector"),
    Field("phase_id", 1, "id", "scripted FSM phase id"),
)

INFO_FIELDS = (
    Field("insertion_depth", 1, "m", "positive depth along the hole insertion axis"),
    Field("lateral_error", 1, "m", "radial peg_tip error around the hole axis"),
    Field("axis_alignment", 1, "unitless", "dot product between peg local axis and hole axis"),
    Field("orientation_error", 1, "rad", "norm of task-space orientation error vector"),
    Field("peg_contact_count", 1, "count", "number of active peg contacts"),
    Field("peg_hole_contact_count", 1, "count", "number of active peg-hole contacts"),
    Field("normal_force_proxy", 1, "N", "sum of MuJoCo normal contact force magnitudes on peg contacts"),
    Field("min_contact_distance", 1, "m", "minimum peg contact distance, NaN if no peg contact"),
    Field("contact_state", 1, "id", "0 no peg contact, 1 peg non-hole contact, 2 peg-hole contact"),
)

REQUIRED_ARRAY_KEYS = ("obs", "u_ref", "info", "phase", "time")
REQUIRED_SUMMARY_KEYS = (
    "scenario",
    "seed",
    "success",
    "failure_mode",
    "steps",
    "final_depth",
    "final_lateral_error",
    "final_axis_alignment",
    "final_orientation_error",
    "contact_detected",
    "hole_contact_detected",
    "contact_onset_step",
    "max_normal_force",
    "jam_detected",
    "jam_onset_step",
    "sampled_parameters",
)


def field_dim(fields: tuple[Field, ...]) -> int:
    return sum(field.width for field in fields)


OBS_DIM = field_dim(OBS_FIELDS)
U_REF_DIM = field_dim(U_REF_FIELDS)
INFO_DIM = field_dim(INFO_FIELDS)


def _require_2d(name: str, value: np.ndarray, width: int) -> None:
    if value.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {value.shape}.")
    if value.shape[1] != width:
        raise ValueError(f"{name} width must be {width}, got shape {value.shape}.")


def validate_episode_arrays(arrays: dict[str, np.ndarray], summary: dict[str, Any] | None = None) -> None:
    missing = [key for key in REQUIRED_ARRAY_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"Episode arrays missing keys: {missing}.")

    obs = np.asarray(arrays["obs"])
    u_ref = np.asarray(arrays["u_ref"])
    info = np.asarray(arrays["info"])
    phase = np.asarray(arrays["phase"])
    time = np.asarray(arrays["time"])

    _require_2d("obs", obs, OBS_DIM)
    _require_2d("u_ref", u_ref, U_REF_DIM)
    _require_2d("info", info, INFO_DIM)

    length = obs.shape[0]
    if length == 0:
        raise ValueError("Episode arrays must contain at least one timestep.")
    for name, value in (("u_ref", u_ref), ("info", info), ("phase", phase), ("time", time)):
        if value.shape[0] != length:
            raise ValueError(f"{name} length {value.shape[0]} does not match obs length {length}.")
    if phase.ndim != 1:
        raise ValueError(f"phase must be a 1D array, got shape {phase.shape}.")
    if time.ndim != 1:
        raise ValueError(f"time must be a 1D array, got shape {time.shape}.")

    if summary is not None:
        missing_summary = [key for key in REQUIRED_SUMMARY_KEYS if key not in summary]
        if missing_summary:
            raise ValueError(f"Episode summary missing keys: {missing_summary}.")
