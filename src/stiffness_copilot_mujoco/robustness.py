from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np

from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutPerturbation
from stiffness_copilot_mujoco.scenes import SceneName, scene_names


DifficultyName = Literal["nominal", "easy", "medium", "hard", "frontier"]
DIFFICULTY_NAMES: tuple[str, ...] = ("nominal", "easy", "medium", "hard", "frontier")


@dataclass(frozen=True)
class RobustnessDifficultyPreset:
    scene: str
    difficulty: DifficultyName
    hole_xy_radius: float
    hole_yaw_max_deg: float
    teleop_noise_xy_amplitude: float
    teleop_noise_cycles_min: float
    teleop_noise_cycles_max: float
    clearance_delta_min: float
    clearance_delta_max: float
    friction_scale_min: float
    friction_scale_max: float
    peg_tilt_max_deg: float

    def to_metadata(self) -> dict[str, float | str]:
        return {
            "scene": self.scene,
            "difficulty": self.difficulty,
            "hole_xy_radius": self.hole_xy_radius,
            "hole_yaw_max_deg": self.hole_yaw_max_deg,
            "teleop_noise_xy_amplitude": self.teleop_noise_xy_amplitude,
            "teleop_noise_cycles_min": self.teleop_noise_cycles_min,
            "teleop_noise_cycles_max": self.teleop_noise_cycles_max,
            "clearance_delta_min": self.clearance_delta_min,
            "clearance_delta_max": self.clearance_delta_max,
            "friction_scale_min": self.friction_scale_min,
            "friction_scale_max": self.friction_scale_max,
            "peg_tilt_max_deg": self.peg_tilt_max_deg,
        }


def _preset(
    scene: str,
    difficulty: DifficultyName,
    *,
    xy: float,
    yaw: float,
    noise: float,
    clearance: tuple[float, float],
    friction: tuple[float, float],
    tilt: float,
) -> RobustnessDifficultyPreset:
    return RobustnessDifficultyPreset(
        scene=scene,
        difficulty=difficulty,
        hole_xy_radius=xy,
        hole_yaw_max_deg=yaw,
        teleop_noise_xy_amplitude=noise,
        teleop_noise_cycles_min=0.5,
        teleop_noise_cycles_max=1.5,
        clearance_delta_min=clearance[0],
        clearance_delta_max=clearance[1],
        friction_scale_min=friction[0],
        friction_scale_max=friction[1],
        peg_tilt_max_deg=tilt,
    )


_PRESETS: dict[tuple[str, str], RobustnessDifficultyPreset] = {
    ("circle", "nominal"): _preset("circle", "nominal", xy=0.0003, yaw=0.0, noise=0.0000, clearance=(0.0, 0.0), friction=(1.0, 1.0), tilt=0.0),
    ("circle", "easy"): _preset("circle", "easy", xy=0.0010, yaw=0.5, noise=0.0002, clearance=(-0.0002, 0.0003), friction=(0.85, 1.15), tilt=0.0),
    ("circle", "medium"): _preset("circle", "medium", xy=0.0015, yaw=0.5, noise=0.0004, clearance=(-0.0004, 0.0004), friction=(0.70, 1.30), tilt=0.5),
    ("circle", "hard"): _preset("circle", "hard", xy=0.0022, yaw=1.0, noise=0.0007, clearance=(-0.0006, 0.0004), friction=(0.55, 1.50), tilt=1.0),
    ("circle", "frontier"): _preset("circle", "frontier", xy=0.0030, yaw=1.5, noise=0.0010, clearance=(-0.0008, 0.0003), friction=(0.45, 1.70), tilt=1.5),
    ("polygon", "nominal"): _preset("polygon", "nominal", xy=0.0003, yaw=0.3, noise=0.0000, clearance=(0.0, 0.0), friction=(1.0, 1.0), tilt=0.0),
    ("polygon", "easy"): _preset("polygon", "easy", xy=0.0010, yaw=1.5, noise=0.0002, clearance=(-0.0002, 0.0003), friction=(0.85, 1.15), tilt=0.0),
    ("polygon", "medium"): _preset("polygon", "medium", xy=0.0017, yaw=3.0, noise=0.0005, clearance=(-0.0005, 0.0004), friction=(0.70, 1.30), tilt=0.75),
    ("polygon", "hard"): _preset("polygon", "hard", xy=0.0025, yaw=5.0, noise=0.0008, clearance=(-0.0007, 0.0003), friction=(0.55, 1.50), tilt=1.25),
    ("polygon", "frontier"): _preset("polygon", "frontier", xy=0.0033, yaw=7.0, noise=0.0011, clearance=(-0.0009, 0.0002), friction=(0.45, 1.70), tilt=1.75),
    ("star", "nominal"): _preset("star", "nominal", xy=0.0003, yaw=0.5, noise=0.0000, clearance=(0.0, 0.0), friction=(1.0, 1.0), tilt=0.0),
    ("star", "easy"): _preset("star", "easy", xy=0.0009, yaw=2.5, noise=0.0002, clearance=(-0.0002, 0.0003), friction=(0.85, 1.15), tilt=0.0),
    ("star", "medium"): _preset("star", "medium", xy=0.0014, yaw=5.0, noise=0.0005, clearance=(-0.0006, 0.0003), friction=(0.70, 1.30), tilt=1.0),
    ("star", "hard"): _preset("star", "hard", xy=0.0020, yaw=8.0, noise=0.0008, clearance=(-0.0008, 0.0002), friction=(0.55, 1.50), tilt=1.5),
    ("star", "frontier"): _preset("star", "frontier", xy=0.0028, yaw=11.0, noise=0.0011, clearance=(-0.0010, 0.0001), friction=(0.45, 1.70), tilt=2.0),
}


def difficulty_names() -> tuple[str, ...]:
    return DIFFICULTY_NAMES


def get_difficulty_preset(scene: str, difficulty: str) -> RobustnessDifficultyPreset:
    if scene not in scene_names():
        raise KeyError(f"Unknown scene {scene!r}.")
    if difficulty not in DIFFICULTY_NAMES:
        raise KeyError(f"Unknown difficulty {difficulty!r}.")
    return _PRESETS[(scene, difficulty)]


def sample_robustness_perturbations(
    *,
    scene: SceneName | str,
    difficulty: DifficultyName | str,
    episodes: int,
    seed: int,
) -> tuple[RolloutPerturbation, ...]:
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    preset = get_difficulty_preset(str(scene), str(difficulty))
    rng = np.random.default_rng(seed)
    perturbations: list[RolloutPerturbation] = []
    for _ in range(episodes):
        radius = float(rng.uniform(0.0, preset.hole_xy_radius))
        angle = float(rng.uniform(-np.pi, np.pi))
        tilt_radius = float(rng.uniform(0.0, np.deg2rad(preset.peg_tilt_max_deg)))
        tilt_angle = float(rng.uniform(-np.pi, np.pi))
        perturbations.append(
            RolloutPerturbation(
                hole_xy_offset=(radius * float(np.cos(angle)), radius * float(np.sin(angle))),
                hole_yaw_offset=float(rng.uniform(-np.deg2rad(preset.hole_yaw_max_deg), np.deg2rad(preset.hole_yaw_max_deg))),
                teleop_noise_xy_amplitude=float(preset.teleop_noise_xy_amplitude),
                teleop_noise_cycles=float(rng.uniform(preset.teleop_noise_cycles_min, preset.teleop_noise_cycles_max)),
                teleop_noise_phase_x=float(rng.uniform(-np.pi, np.pi)),
                teleop_noise_phase_y=float(rng.uniform(-np.pi, np.pi)),
                clearance_delta=float(rng.uniform(preset.clearance_delta_min, preset.clearance_delta_max)),
                friction_scale=float(rng.uniform(preset.friction_scale_min, preset.friction_scale_max)),
                peg_tilt_x=tilt_radius * float(np.cos(tilt_angle)),
                peg_tilt_y=tilt_radius * float(np.sin(tilt_angle)),
            )
        )
    return tuple(perturbations)


def apply_perturbation_to_scene_config(base_config: dict, perturbation: RolloutPerturbation | None) -> dict:
    config = copy.deepcopy(base_config)
    if perturbation is None:
        return config

    hole = config["hole"]
    hole_pos = list(hole["pos"])
    hole_pos[0] = float(hole_pos[0]) + float(perturbation.hole_xy_offset[0])
    hole_pos[1] = float(hole_pos[1]) + float(perturbation.hole_xy_offset[1])
    hole["pos"] = hole_pos
    hole["rotation"] = float(hole.get("rotation", 0.0)) + float(perturbation.hole_yaw_offset)

    clearance_delta = float(perturbation.clearance_delta)
    if abs(clearance_delta) > 0.0:
        if "wall_center_radius" in hole:
            hole["wall_center_radius"] = float(hole["wall_center_radius"]) + clearance_delta
        if "outer_radius" in hole:
            hole["outer_radius"] = float(hole["outer_radius"]) + clearance_delta
        if "inner_radius" in hole:
            hole["inner_radius"] = float(hole["inner_radius"]) + clearance_delta
        hole["completion_lateral_tolerance"] = max(0.0005, float(hole.get("completion_lateral_tolerance", 0.002)) + clearance_delta)

    contact = config.setdefault("contact", {})
    friction = np.asarray(contact.get("friction", [0.9, 0.02, 0.002]), dtype=float)
    contact["friction"] = (friction * float(perturbation.friction_scale)).tolist()
    return config


__all__ = [
    "DifficultyName",
    "RobustnessDifficultyPreset",
    "apply_perturbation_to_scene_config",
    "difficulty_names",
    "get_difficulty_preset",
    "sample_robustness_perturbations",
]
