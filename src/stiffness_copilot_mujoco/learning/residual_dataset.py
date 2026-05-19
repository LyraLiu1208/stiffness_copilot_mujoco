from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from stiffness_copilot_mujoco.contact.state import ContactQuery, contact_state_vector, extract_contact_state, extract_net_peg_hole_contact_force_world
from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains, task_space_impedance_torque
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.learning.dataset_collection import _action_row, _clip_torque, _state_row
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec
from stiffness_copilot_mujoco.learning.stiffness_labels import StiffnessLabelConfig, build_stiffness_labels_with_diagnostics
from stiffness_copilot_mujoco.learning.supervised_policy import scale_normalized_stiffness
from stiffness_copilot_mujoco.learning.stiffness_labels import matrix_to_cholesky_params
from stiffness_copilot_mujoco.learning.task_state import peg_hole_task_state
from stiffness_copilot_mujoco.metrics.task_metrics import geometry_from_config, hole_center_position, load_scene_config
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.pose_math import site_rotation
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config
from stiffness_copilot_mujoco.rollouts.fixed_impedance import phase_for_step, target_position_for_phase, target_position_with_teleop_noise
from stiffness_copilot_mujoco.scenes import get_scene_spec, parse_active_groups
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids
from stiffness_copilot_mujoco.sim.scene import ROOT, render_config_file, render_config_to_file


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "datasets" / "residual_bc"
DEFAULT_GAIN_CONFIG = ROOT / "configs" / "controllers" / "fixed_impedance.yaml"


def _randomized_scene_config(
    base_config: dict,
    rng: np.random.Generator,
    *,
    hole_xy_radius: float,
    hole_yaw_max_deg: float,
    clearance_delta_range: tuple[float, float],
    friction_scale_range: tuple[float, float],
) -> tuple[dict, dict[str, float | list[float]]]:
    config = copy.deepcopy(base_config)
    hole = config["hole"]
    radius = float(rng.uniform(0.0, hole_xy_radius))
    angle = float(rng.uniform(-np.pi, np.pi))
    offset = [radius * float(np.cos(angle)), radius * float(np.sin(angle))]
    hole["pos"] = [float(hole["pos"][0]) + offset[0], float(hole["pos"][1]) + offset[1], float(hole["pos"][2])]
    yaw = float(rng.uniform(-np.deg2rad(hole_yaw_max_deg), np.deg2rad(hole_yaw_max_deg)))
    hole["rotation"] = float(hole.get("rotation", 0.0)) + yaw

    clearance_delta = float(rng.uniform(clearance_delta_range[0], clearance_delta_range[1]))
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
    friction_scale = float(rng.uniform(friction_scale_range[0], friction_scale_range[1]))
    contact["friction"] = (friction * friction_scale).tolist()

    return config, {
        "hole_xy_offset": offset,
        "hole_yaw_offset": yaw,
        "clearance_delta": clearance_delta,
        "friction_scale": friction_scale,
    }


def validate_residual_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    required = (
        "state",
        "action",
        "contact_state",
        "task_state",
        "contact_force_world",
        "stiffness_matrix_target",
        "stiffness_cholesky_target",
        "residual_group_target",
        "residual_theta_target",
        "theta_base",
        "episode_id",
    )
    missing = [key for key in required if key not in arrays]
    if missing:
        raise ValueError(f"Residual dataset missing keys: {missing}")
    n = arrays["task_state"].shape[0]
    if n <= 0:
        raise ValueError("Residual dataset must contain at least one sample.")
    for key, value in arrays.items():
        if key in {"theta_base", "base_stiffness_matrix"}:
            continue
        if np.asarray(value).shape[0] != n:
            raise ValueError(f"{key} length does not match task_state length.")
        if np.issubdtype(np.asarray(value).dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"{key} contains non-finite values.")
    eigvals = np.linalg.eigvalsh(arrays["stiffness_matrix_target"])
    if np.any(eigvals <= 0.0):
        raise ValueError("stiffness_matrix_target must be SPD.")
    return metadata


def collect_residual_dataset(
    *,
    scene: str,
    output_path: Path | None = None,
    episodes: int = 20,
    seed: int = 0,
    sample_stride: int = 20,
    gain_config: Path = DEFAULT_GAIN_CONFIG,
    base_profile: str | None = None,
    active_dims: str | None = None,
    residual_bound: float | None = None,
    approach_hold_steps: int = 600,
    descend_steps: int = 1200,
    insert_steps: int = 1800,
    final_hold_steps: int = 400,
    approach_height: float = 0.18,
    descend_height: float = 0.012,
    insert_depth: float = 0.03,
    command_xy_radius: float = 0.0015,
    hole_xy_radius: float = 0.001,
    hole_yaw_max_deg: float = 1.0,
    teleop_noise_xy_amplitude: float = 0.0003,
    clearance_delta_min: float = -0.0003,
    clearance_delta_max: float = 0.0005,
    friction_scale_min: float = 0.75,
    friction_scale_max: float = 1.25,
    label_neighbors: int = 32,
    label_k_min: float = 180.0,
    label_k_max: float = 360.0,
) -> Path:
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    spec = get_scene_spec(scene)
    base_profile = base_profile or spec.base_profile
    active_groups = parse_active_groups(active_dims, spec.active_groups)
    _, gains = load_task_space_impedance_gains(gain_config, base_profile)
    base_spec = BaseStiffnessSpec.from_stiffness_diag(
        gains.position_stiffness,
        active_groups=active_groups,
        active_group_names=spec.active_group_names if active_dims is None else None,
        residual_bound=residual_bound if residual_bound is not None else spec.residual_bound,
    )

    rng = np.random.default_rng(seed)
    scene_config = load_scene_config(spec.config_path)
    nominal_scene_path = render_config_file(spec.config_path)
    randomized_scene_path = ROOT / "models" / "scenes" / f"residual_bc_{scene}_learning.xml"
    total_steps = approach_hold_steps + descend_steps + insert_steps + final_hold_steps

    state_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    contact_rows: list[np.ndarray] = []
    task_state_rows: list[np.ndarray] = []
    force_rows: list[np.ndarray] = []
    episode_rows: list[int] = []
    timestamp_rows: list[float] = []
    randomization_rows: list[np.ndarray] = []

    for episode_id in range(episodes):
        randomized_config, randomization = _randomized_scene_config(
            scene_config,
            rng,
            hole_xy_radius=hole_xy_radius,
            hole_yaw_max_deg=hole_yaw_max_deg,
            clearance_delta_range=(clearance_delta_min, clearance_delta_max),
            friction_scale_range=(friction_scale_min, friction_scale_max),
        )
        scene_path = render_config_to_file(randomized_config, randomized_scene_path) if randomization else nominal_scene_path
        model = load_model(scene_path)
        data = mujoco.MjData(model)
        reset_from_config(model, data, randomized_config)
        geometry = geometry_from_config(randomized_config)
        task_ids = peg_hole_ids(model, segments=geometry.segments)
        arm_ids = panda_arm_ids(model)
        nullspace_target_qpos = arm_qpos(data, arm_ids)
        hole_center = hole_center_position(data, task_ids)
        target_rotation = site_rotation(data, model.site("peg_tip").id)
        command_radius = float(rng.uniform(0.0, command_xy_radius))
        command_angle = float(rng.uniform(-np.pi, np.pi))
        xy_offset = command_radius * np.array([np.cos(command_angle), np.sin(command_angle)], dtype=float)
        noise_cycles = float(rng.uniform(0.5, 1.5))
        noise_phase_x = float(rng.uniform(-np.pi, np.pi))
        noise_phase_y = float(rng.uniform(-np.pi, np.pi))

        for step in range(total_steps + 1):
            phase, phase_step, phase_length = phase_for_step(
                step,
                type(
                    "Cfg",
                    (),
                    {
                        "approach_hold_steps": approach_hold_steps,
                        "descend_steps": descend_steps,
                        "insert_steps": insert_steps,
                        "final_hold_steps": final_hold_steps,
                    },
                )(),
            )
            target_position = target_position_for_phase(
                phase=phase,
                phase_step=phase_step,
                phase_length=phase_length,
                hole_center=hole_center,
                xy_offset=xy_offset,
                config=type(
                    "Cfg",
                    (),
                    {
                        "approach_height": approach_height,
                        "descend_height": descend_height,
                        "insert_depth": insert_depth,
                    },
                )(),
            )
            perturbation = type(
                "Perturb",
                (),
                {
                    "teleop_noise_xy_amplitude": teleop_noise_xy_amplitude,
                    "teleop_noise_cycles": noise_cycles,
                    "teleop_noise_phase_x": noise_phase_x,
                    "teleop_noise_phase_y": noise_phase_y,
                },
            )()
            target_position = target_position_with_teleop_noise(
                target_position,
                step=step,
                config=type("Cfg", (), {"total_steps": total_steps})(),
                perturbation=perturbation,
            )
            command = task_space_impedance_torque(
                model,
                data,
                site_name="peg_tip",
                target_position=target_position,
                target_rotation=target_rotation,
                arm_ids=arm_ids,
                gains=gains,
                position_stiffness_matrix=base_spec.base_matrix,
                nullspace_target_qpos=nullspace_target_qpos,
                clip_to_ctrlrange=False,
            )
            torque = _clip_torque(model, arm_ids, command.torque)
            obs, u_ref, _ = collect_step(
                model,
                data,
                arm_ids=arm_ids,
                task_ids=task_ids,
                target_position=target_position,
                target_rotation=target_rotation,
                phase_id={"approach_hold": 0, "descend": 1, "insert": 2, "final_hold": 3}.get(phase, 3),
            )
            query = ContactQuery(model=model, data=data, task_ids=task_ids)
            if step % sample_stride == 0:
                state_rows.append(_state_row(obs, data, arm_ids))
                action_rows.append(_action_row(u_ref, torque))
                contact_rows.append(contact_state_vector(extract_contact_state(query)))
                task_state_rows.append(peg_hole_task_state(data, task_ids, hole_clearance_delta=float(randomization["clearance_delta"])))
                force_rows.append(extract_net_peg_hole_contact_force_world(query))
                episode_rows.append(episode_id)
                timestamp_rows.append(float(data.time))
                randomization_rows.append(
                    np.array(
                        [
                            randomization["hole_xy_offset"][0],
                            randomization["hole_xy_offset"][1],
                            randomization["hole_yaw_offset"],
                            randomization["clearance_delta"],
                            randomization["friction_scale"],
                        ],
                        dtype=float,
                    )
                )
            set_arm_torque_ctrl(model, data, arm_ids, torque)
            mujoco.mj_step(model, data)

    task_state = np.vstack(task_state_rows)
    contact_force_world = np.vstack(force_rows)
    stiffness_matrix_target, stiffness_cholesky_target, diagnostics = build_stiffness_labels_with_diagnostics(
        task_state,
        contact_force_world,
        config=StiffnessLabelConfig(neighbors=label_neighbors),
    )
    physical_stiffness_matrix_target = np.stack(
        [
            scale_normalized_stiffness(matrix, k_min=label_k_min, k_max=label_k_max)
            for matrix in stiffness_matrix_target
        ],
        axis=0,
    )
    physical_stiffness_cholesky_target = np.stack(
        [matrix_to_cholesky_params(matrix) for matrix in physical_stiffness_matrix_target],
        axis=0,
    )
    residual_group = np.vstack([base_spec.target_to_group_delta(theta) for theta in physical_stiffness_cholesky_target])
    residual_theta = np.vstack([base_spec.expand_group_delta(delta, clip=True) for delta in residual_group])
    arrays = {
        "state": np.vstack(state_rows),
        "action": np.vstack(action_rows),
        "contact_state": np.vstack(contact_rows),
        "task_state": task_state,
        "contact_force_world": contact_force_world,
        "stiffness_matrix_target": stiffness_matrix_target,
        "stiffness_cholesky_target": stiffness_cholesky_target,
        "physical_stiffness_matrix_target": physical_stiffness_matrix_target,
        "physical_stiffness_cholesky_target": physical_stiffness_cholesky_target,
        "residual_group_target": residual_group,
        "residual_theta_target": residual_theta,
        "theta_base": base_spec.theta_base,
        "base_stiffness_matrix": base_spec.base_matrix,
        "episode_id": np.asarray(episode_rows, dtype=np.int32),
        "timestamp": np.asarray(timestamp_rows, dtype=float),
        "randomization": np.vstack(randomization_rows),
        **diagnostics,
    }
    metadata = {
        "schema_version": "residual_bc_v1",
        "scene": scene,
        "scene_config": str(spec.config_path),
        "num_episodes": episodes,
        "num_samples": int(task_state.shape[0]),
        "seed": seed,
        "sample_stride": sample_stride,
        "base_profile": base_profile,
        "gain_config": str(gain_config),
        "base_stiffness_spec": base_spec.to_metadata(),
        "target": "residual_cholesky_group_delta",
        "label_k_min": label_k_min,
        "label_k_max": label_k_max,
        "task_state_dim": int(task_state.shape[1]),
        "residual_dim": int(residual_group.shape[1]),
        "randomization_fields": ["hole_x", "hole_y", "hole_yaw", "clearance_delta", "friction_scale"],
        "label_neighbors": label_neighbors,
    }
    output = output_path or DEFAULT_OUTPUT_ROOT / f"{scene}_residual_bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, metadata=json.dumps(metadata, sort_keys=True))
    validate_residual_dataset(output)
    return output


__all__ = ["DEFAULT_OUTPUT_ROOT", "collect_residual_dataset", "validate_residual_dataset"]
