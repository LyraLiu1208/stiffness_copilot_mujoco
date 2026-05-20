from __future__ import annotations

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
from stiffness_copilot_mujoco.robustness import apply_perturbation_to_scene_config, get_difficulty_preset, sample_robustness_perturbations
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config
from stiffness_copilot_mujoco.rollouts.fixed_impedance import phase_for_step, target_position_for_phase, target_position_with_teleop_noise, target_rotation_with_peg_tilt
from stiffness_copilot_mujoco.scenes import get_scene_spec, parse_active_groups
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids
from stiffness_copilot_mujoco.sim.scene import ROOT, render_config_to_file


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "datasets" / "residual_bc"
DEFAULT_GAIN_CONFIG = ROOT / "configs" / "controllers" / "fixed_impedance.yaml"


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
    spec = metadata.get("base_stiffness_spec", {})
    bounds = np.asarray(spec.get("residual_bounds", []), dtype=float)
    if bounds.size:
        residual = np.asarray(arrays["residual_group_target"], dtype=float)
        if residual.shape[1] != bounds.size:
            raise ValueError(f"residual_group_target dim {residual.shape[1]} does not match residual bounds {bounds.size}.")
        if np.any(np.abs(residual) > bounds[None, :] + 1e-9):
            raise ValueError("residual_group_target exceeds residual bounds.")
    return metadata


def relabel_residual_dataset(
    input_path: Path,
    output_path: Path,
    *,
    label_k_min: float,
    label_k_max: float,
    residual_bound: float | None = None,
) -> Path:
    """Reuse rollout samples while changing physical label scale or residual bounds."""
    validate_residual_dataset(input_path)
    with np.load(input_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}
        metadata = json.loads(str(data["metadata"]))

    base_spec = BaseStiffnessSpec.from_metadata(metadata["base_stiffness_spec"])
    if residual_bound is not None:
        if residual_bound <= 0.0:
            raise ValueError("residual_bound must be positive.")
        base_spec = BaseStiffnessSpec(
            base_matrix=base_spec.base_matrix,
            theta_base=base_spec.theta_base,
            active_groups=base_spec.active_groups,
            active_group_names=base_spec.active_group_names,
            residual_bounds=np.full(len(base_spec.active_groups), float(residual_bound), dtype=float),
        )

    normalized_target = np.asarray(arrays["stiffness_matrix_target"], dtype=float)
    physical_matrix_target = np.stack(
        [scale_normalized_stiffness(matrix, k_min=label_k_min, k_max=label_k_max) for matrix in normalized_target],
        axis=0,
    )
    physical_cholesky_target = np.stack(
        [matrix_to_cholesky_params(matrix) for matrix in physical_matrix_target],
        axis=0,
    )
    residual_group = np.vstack([base_spec.target_to_group_delta(theta) for theta in physical_cholesky_target])
    residual_theta = np.vstack([base_spec.expand_group_delta(delta, clip=True) for delta in residual_group])

    arrays["physical_stiffness_matrix_target"] = physical_matrix_target
    arrays["physical_stiffness_cholesky_target"] = physical_cholesky_target
    arrays["residual_group_target"] = residual_group
    arrays["residual_theta_target"] = residual_theta
    arrays["theta_base"] = base_spec.theta_base
    arrays["base_stiffness_matrix"] = base_spec.base_matrix

    updated_metadata = dict(metadata)
    updated_metadata.update(
        {
            "schema_version": "residual_bc_v1",
            "base_stiffness_spec": base_spec.to_metadata(),
            "label_k_min": float(label_k_min),
            "label_k_max": float(label_k_max),
            "residual_dim": int(residual_group.shape[1]),
            "relabel_version": "residual_bc_relabel_v1",
            "relabel_source_dataset": str(input_path),
            "relabel_source_label_k_min": metadata.get("label_k_min"),
            "relabel_source_label_k_max": metadata.get("label_k_max"),
        }
    )
    if residual_bound is not None:
        updated_metadata["relabel_residual_bound"] = float(residual_bound)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays, metadata=json.dumps(updated_metadata, sort_keys=True))
    validate_residual_dataset(output_path)
    return output_path


def collect_residual_dataset(
    *,
    scene: str,
    output_path: Path | None = None,
    episodes: int = 200,
    seed: int = 0,
    difficulty: str = "medium",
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
    label_neighbors: int = 32,
    knn_block_size: int = 1024,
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
    randomized_scene_path = ROOT / "models" / "scenes" / f"residual_bc_{scene}_{difficulty}_learning.xml"
    total_steps = approach_hold_steps + descend_steps + insert_steps + final_hold_steps
    preset = get_difficulty_preset(scene, difficulty)
    perturbations = sample_robustness_perturbations(scene=scene, difficulty=difficulty, episodes=episodes, seed=seed)

    state_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    contact_rows: list[np.ndarray] = []
    task_state_rows: list[np.ndarray] = []
    force_rows: list[np.ndarray] = []
    episode_rows: list[int] = []
    timestamp_rows: list[float] = []
    randomization_rows: list[np.ndarray] = []

    for episode_id in range(episodes):
        perturbation = perturbations[episode_id]
        randomized_config = apply_perturbation_to_scene_config(scene_config, perturbation)
        randomization = perturbation.to_dict()
        scene_path = render_config_to_file(randomized_config, randomized_scene_path)
        model = load_model(scene_path)
        data = mujoco.MjData(model)
        reset_from_config(model, data, randomized_config)
        geometry = geometry_from_config(randomized_config)
        task_ids = peg_hole_ids(model, segments=geometry.segments)
        arm_ids = panda_arm_ids(model)
        nullspace_target_qpos = arm_qpos(data, arm_ids)
        hole_center = hole_center_position(data, task_ids)
        target_rotation = target_rotation_with_peg_tilt(site_rotation(data, model.site("peg_tip").id), perturbation)
        command_radius = float(rng.uniform(0.0, command_xy_radius))
        command_angle = float(rng.uniform(-np.pi, np.pi))
        xy_offset = command_radius * np.array([np.cos(command_angle), np.sin(command_angle)], dtype=float)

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
                            randomization["peg_tilt_x"],
                            randomization["peg_tilt_y"],
                            randomization["teleop_noise_xy_amplitude"],
                            randomization["teleop_noise_cycles"],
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
        config=StiffnessLabelConfig(neighbors=label_neighbors, knn_block_size=knn_block_size),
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
        "difficulty": difficulty,
        "difficulty_preset": preset.to_metadata(),
        "sample_stride": sample_stride,
        "base_profile": base_profile,
        "gain_config": str(gain_config),
        "base_stiffness_spec": base_spec.to_metadata(),
        "target": "residual_cholesky_group_delta",
        "label_k_min": label_k_min,
        "label_k_max": label_k_max,
        "task_state_dim": int(task_state.shape[1]),
        "residual_dim": int(residual_group.shape[1]),
        "randomization_fields": [
            "hole_x",
            "hole_y",
            "hole_yaw",
            "clearance_delta",
            "friction_scale",
            "peg_tilt_x",
            "peg_tilt_y",
            "teleop_noise_xy_amplitude",
            "teleop_noise_cycles",
        ],
        "label_neighbors": label_neighbors,
        "knn_block_size": knn_block_size,
    }
    output = output_path or DEFAULT_OUTPUT_ROOT / f"{scene}_{difficulty}_{episodes}ep_seed{seed}_residual_bc.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, metadata=json.dumps(metadata, sort_keys=True))
    validate_residual_dataset(output)
    return output


__all__ = ["DEFAULT_OUTPUT_ROOT", "collect_residual_dataset", "relabel_residual_dataset", "validate_residual_dataset"]
