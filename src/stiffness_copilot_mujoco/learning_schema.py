from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


STATE_DIM = 54
ACTION_DIM = 26
CONTACT_DIM = 11
STIFFNESS_TARGET_DIM = 3
REQUIRED_LEARNING_KEYS = (
    "state",
    "action",
    "contact_state",
    "reward_proxy",
    "timestamp",
    "episode_id",
    "stiffness_target",
)


@dataclass(frozen=True)
class LearningDatasetSchema:
    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    contact_dim: int = CONTACT_DIM
    stiffness_target_dim: int = STIFFNESS_TARGET_DIM


def validate_learning_dataset(arrays: dict[str, np.ndarray], metadata: dict[str, Any] | None = None) -> None:
    missing = [key for key in REQUIRED_LEARNING_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"Learning dataset missing keys: {missing}.")

    state = np.asarray(arrays["state"])
    action = np.asarray(arrays["action"])
    contact = np.asarray(arrays["contact_state"])
    reward = np.asarray(arrays["reward_proxy"])
    timestamp = np.asarray(arrays["timestamp"])
    episode_id = np.asarray(arrays["episode_id"])
    stiffness = np.asarray(arrays["stiffness_target"])

    checks = (
        ("state", state, STATE_DIM),
        ("action", action, ACTION_DIM),
        ("contact_state", contact, CONTACT_DIM),
        ("stiffness_target", stiffness, STIFFNESS_TARGET_DIM),
    )
    for name, value, width in checks:
        if value.ndim != 2 or value.shape[1] != width:
            raise ValueError(f"{name} must have shape [N, {width}], got {value.shape}.")

    length = state.shape[0]
    if length == 0:
        raise ValueError("Learning dataset must contain at least one sample.")
    for name, value in (("action", action), ("contact_state", contact), ("reward_proxy", reward), ("timestamp", timestamp), ("episode_id", episode_id), ("stiffness_target", stiffness)):
        if value.shape[0] != length:
            raise ValueError(f"{name} length {value.shape[0]} does not match state length {length}.")
    for name, value in arrays.items():
        if np.issubdtype(np.asarray(value).dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values.")

    if metadata is not None:
        if int(metadata.get("num_samples", -1)) != length:
            raise ValueError("metadata num_samples does not match array length.")
