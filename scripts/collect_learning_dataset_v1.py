from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.render_scene_xml import ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.contact_state import ContactQuery, contact_state_vector, extract_contact_state
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.learning_schema import validate_learning_dataset
from stiffness_copilot_mujoco.opspace_impedance import load_gain_profiles, load_task_space_impedance_gains, task_space_impedance_torque
from stiffness_copilot_mujoco.panda_control import arm_qpos, arm_qvel, panda_arm_ids, set_arm_torque_ctrl
from stiffness_copilot_mujoco.pose_math import site_rotation
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config
from stiffness_copilot_mujoco.scene_metrics import geometry_from_config, hole_center_position, load_scene_config, peg_hole_ids


DEFAULT_TORQUE_CONFIG = PROJECT_ROOT / "configs" / "scenes" / "panda_peg_in_hole_torque.yaml"
DEFAULT_GAIN_CONFIG = PROJECT_ROOT / "configs" / "controllers" / "fixed_impedance.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "learning_datasets"


def _phase_for_step(step: int, approach_steps: int, descend_steps: int, insert_steps: int, hold_steps: int) -> tuple[int, int, int]:
    lengths = (approach_steps, descend_steps, insert_steps, hold_steps)
    cursor = 0
    for phase_id, length in enumerate(lengths):
        if step < cursor + length:
            return phase_id, step - cursor, length
        cursor += length
    return 3, max(step - cursor, 0), 1


def _target_position(
    hole_center: np.ndarray,
    xy_offset: np.ndarray,
    phase_id: int,
    phase_step: int,
    phase_length: int,
    *,
    approach_height: float,
    descend_height: float,
    insert_depth: float,
) -> np.ndarray:
    if phase_id == 0:
        z_offset = approach_height
    elif phase_id == 1:
        progress = min(max(phase_step / max(phase_length - 1, 1), 0.0), 1.0)
        z_offset = approach_height + progress * (descend_height - approach_height)
    elif phase_id == 2:
        progress = min(max(phase_step / max(phase_length - 1, 1), 0.0), 1.0)
        z_offset = descend_height + progress * (-insert_depth - descend_height)
    else:
        z_offset = -insert_depth
    return hole_center + np.array([xy_offset[0], xy_offset[1], z_offset], dtype=float)


def _clip_torque(model: mujoco.MjModel, arm_ids, torque: np.ndarray) -> np.ndarray:
    clipped = np.asarray(torque, dtype=float).copy()
    for idx, actuator_id in enumerate(arm_ids.actuator_ids):
        low, high = model.actuator_ctrlrange[actuator_id]
        clipped[idx] = np.clip(clipped[idx], low, high)
    return clipped


def _state_row(obs: np.ndarray, data: mujoco.MjData, arm_ids) -> np.ndarray:
    return np.concatenate([arm_qpos(data, arm_ids), arm_qvel(data, arm_ids), obs[:40]])


def _action_row(u_ref: np.ndarray, torque: np.ndarray) -> np.ndarray:
    return np.concatenate([u_ref, torque])


def collect_dataset(
    *,
    output_path: Path,
    episodes: int,
    seed: int,
    sample_stride: int,
    config_path: Path,
    gain_config: Path,
    approach_steps: int,
    descend_steps: int,
    insert_steps: int,
    hold_steps: int,
) -> Path:
    rng = np.random.default_rng(seed)
    scene_path = render_config_file(config_path)
    scene_config = load_scene_config(config_path)
    profiles = tuple(sorted(load_gain_profiles(gain_config)))

    state_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    contact_rows: list[np.ndarray] = []
    reward_rows: list[float] = []
    time_rows: list[float] = []
    episode_rows: list[int] = []
    stiffness_rows: list[np.ndarray] = []

    total_steps = approach_steps + descend_steps + insert_steps + hold_steps
    for episode_id in range(episodes):
        profile = profiles[episode_id % len(profiles)]
        _, gains = load_task_space_impedance_gains(gain_config, profile)
        model = load_model(scene_path)
        data = mujoco.MjData(model)
        reset_from_config(model, data, scene_config)

        geometry = geometry_from_config(scene_config)
        task_ids = peg_hole_ids(model, segments=geometry.segments)
        arm_ids = panda_arm_ids(model)
        nullspace_target_qpos = arm_qpos(data, arm_ids)
        hole_center = hole_center_position(data, task_ids)
        target_rotation = site_rotation(data, model.site("peg_tip").id)
        offset_radius = rng.uniform(0.0, 0.018)
        offset_angle = rng.uniform(-np.pi, np.pi)
        xy_offset = offset_radius * np.array([np.cos(offset_angle), np.sin(offset_angle)], dtype=float)
        last_depth = 0.0

        for step in range(total_steps + 1):
            phase_id, phase_step, phase_length = _phase_for_step(step, approach_steps, descend_steps, insert_steps, hold_steps)
            target_position = _target_position(
                hole_center,
                xy_offset,
                phase_id,
                phase_step,
                phase_length,
                approach_height=0.18,
                descend_height=0.012,
                insert_depth=0.03,
            )
            command = task_space_impedance_torque(
                model,
                data,
                site_name="peg_tip",
                target_position=target_position,
                target_rotation=target_rotation,
                arm_ids=arm_ids,
                gains=gains,
                nullspace_target_qpos=nullspace_target_qpos,
                clip_to_ctrlrange=False,
            )
            torque = _clip_torque(model, arm_ids, command.torque)
            obs, u_ref, info = collect_step(
                model,
                data,
                arm_ids=arm_ids,
                task_ids=task_ids,
                target_position=target_position,
                target_rotation=target_rotation,
                phase_id=phase_id,
            )
            contact = extract_contact_state(ContactQuery(model=model, data=data, task_ids=task_ids))
            depth = float(info[0])
            normal_force = float(contact.normal_force)
            reward_proxy = (depth - last_depth) - 0.0005 * normal_force
            last_depth = depth

            if step % sample_stride == 0:
                state_rows.append(_state_row(obs, data, arm_ids))
                action_rows.append(_action_row(u_ref, torque))
                contact_rows.append(contact_state_vector(contact))
                reward_rows.append(reward_proxy)
                time_rows.append(float(data.time))
                episode_rows.append(episode_id)
                stiffness_rows.append(np.asarray(gains.position_stiffness, dtype=float))

            set_arm_torque_ctrl(model, data, arm_ids, torque)
            mujoco.mj_step(model, data)

    arrays = {
        "state": np.vstack(state_rows),
        "action": np.vstack(action_rows),
        "contact_state": np.vstack(contact_rows),
        "reward_proxy": np.asarray(reward_rows, dtype=float),
        "timestamp": np.asarray(time_rows, dtype=float),
        "episode_id": np.asarray(episode_rows, dtype=np.int32),
        "stiffness_target": np.vstack(stiffness_rows),
    }
    metadata = {
        "schema_version": "learning_v1",
        "num_episodes": episodes,
        "num_samples": int(arrays["state"].shape[0]),
        "sample_stride": sample_stride,
        "seed": seed,
        "profiles": profiles,
        "state_dim": int(arrays["state"].shape[1]),
        "action_dim": int(arrays["action"].shape[1]),
        "contact_dim": int(arrays["contact_state"].shape[1]),
        "target": "stiffness_target_diag_xyz",
    }
    validate_learning_dataset(arrays, metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays, metadata=json.dumps(metadata, sort_keys=True))
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect minimal offline supervised learning dataset v1.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=20)
    parser.add_argument("--config", type=Path, default=DEFAULT_TORQUE_CONFIG)
    parser.add_argument("--gain-config", type=Path, default=DEFAULT_GAIN_CONFIG)
    parser.add_argument("--approach-steps", type=int, default=600)
    parser.add_argument("--descend-steps", type=int, default=1200)
    parser.add_argument("--insert-steps", type=int, default=1800)
    parser.add_argument("--hold-steps", type=int, default=400)
    args = parser.parse_args(argv)

    output = args.output or DEFAULT_OUTPUT_ROOT / f"learning_v1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    output_path = collect_dataset(
        output_path=output,
        episodes=args.episodes,
        seed=args.seed,
        sample_stride=args.sample_stride,
        config_path=args.config,
        gain_config=args.gain_config,
        approach_steps=args.approach_steps,
        descend_steps=args.descend_steps,
        insert_steps=args.insert_steps,
        hold_steps=args.hold_steps,
    )
    with np.load(output_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    print(f"wrote: {output_path}")
    print(f"episodes={metadata['num_episodes']} samples={metadata['num_samples']} state_dim={metadata['state_dim']} action_dim={metadata['action_dim']} contact_dim={metadata['contact_dim']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
