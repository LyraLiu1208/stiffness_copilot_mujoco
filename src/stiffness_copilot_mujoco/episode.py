from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import mujoco
import numpy as np
import yaml

from scripts.render_scene_xml import DEFAULT_CONFIG, ROOT as PROJECT_ROOT, render_config_file
from stiffness_copilot_mujoco.franka_viewer import load_model
from stiffness_copilot_mujoco.opspace_position import orientation_error, q_target_for_site_pose, site_rotation
from stiffness_copilot_mujoco.panda_control import (
    PandaArmIds,
    arm_qvel,
    hold_current_arm_position,
    panda_arm_ids,
    set_arm_position_ctrl,
    site_jacobians,
)
from stiffness_copilot_mujoco.scene_metrics import (
    contact_metrics,
    geometry_from_config,
    hole_center_position,
    hole_insertion_axis_world,
    insertion_depth,
    lateral_error,
    load_scene_config,
    peg_axis_alignment,
    peg_hole_ids,
    peg_tip_position,
)
from stiffness_copilot_mujoco.schema import validate_episode_arrays


DEFAULT_SCENARIO_CONFIG = PROJECT_ROOT / "configs" / "scenarios" / "scripted_data.yaml"
PHASES = ("approach", "align", "descend", "insert", "done")
PHASE_TO_ID = {phase: idx for idx, phase in enumerate(PHASES)}


@dataclass(frozen=True)
class EpisodeResult:
    timesteps: int
    arrays: dict[str, np.ndarray]
    summary: dict[str, Any]
    scenario: str
    seed: int
    success: bool
    failure_mode: str


@dataclass
class FsmState:
    phase: str = "approach"
    phase_start: int = 0


def load_scenario_config(path: Path = DEFAULT_SCENARIO_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _as_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _uniform_vector(rng: np.random.Generator, value_range: list[float], size: int) -> np.ndarray:
    low, high = float(value_range[0]), float(value_range[1])
    return rng.uniform(low, high, size=size)


def sample_scenario(
    scenario_name: str,
    seed: int,
    scenario_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    scenarios = scenario_config["scenarios"]
    if scenario_name not in scenarios:
        raise KeyError(f"Unknown scenario {scenario_name!r}. Available: {', '.join(sorted(scenarios))}")

    rng = np.random.default_rng(seed)
    base_config_path = _as_path(scenario_config.get("base_scene_config", DEFAULT_CONFIG))
    scene_config = load_scene_config(base_config_path)
    scenario = scenarios[scenario_name]

    hole_xy = _uniform_vector(rng, scenario["hole_xy_range"], 2)
    reference_xy_offset = _uniform_vector(rng, scenario["reference_xy_offset_range"], 2)
    friction_scale_range = scenario.get("friction_scale_range", scenario_config["defaults"].get("friction_scale_range", [1.0, 1.0]))
    friction_scale = float(_uniform_vector(rng, friction_scale_range, 1)[0])

    scene_config = dict(scene_config)
    scene_config["scene"] = dict(scene_config["scene"])
    scene_config["visual"] = dict(scene_config["visual"])
    scene_config["table"] = dict(scene_config["table"])
    scene_config["peg"] = dict(scene_config["peg"])
    scene_config["hole"] = dict(scene_config["hole"])

    hole_pos = list(scene_config["hole"]["pos"])
    hole_pos[0] = float(hole_pos[0] + hole_xy[0])
    hole_pos[1] = float(hole_pos[1] + hole_xy[1])
    scene_config["hole"]["pos"] = hole_pos

    sampled = {
        "hole_xy": hole_xy.tolist(),
        "reference_xy_offset": reference_xy_offset.tolist(),
        "friction_scale": friction_scale,
        "base_scene_config": str(base_config_path),
    }
    return scene_config, scenario, sampled


def _write_temp_scene_config(scene_config: dict[str, Any]) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="scm_episode_"))
    config_path = tmp_dir / "scene.yaml"
    generated_dir = PROJECT_ROOT / "models" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(
        suffix=".xml",
        prefix="episode_scene_",
        dir=generated_dir,
        delete=True,
    )
    output_path = Path(output.name)
    output.close()
    scene_config = dict(scene_config)
    scene_config["scene"] = dict(scene_config["scene"])
    scene_config["scene"]["output"] = str(output_path)
    config_path.write_text(yaml.safe_dump(scene_config, sort_keys=False), encoding="utf-8")
    return config_path


def reset_from_config(model: mujoco.MjModel, data: mujoco.MjData, config: dict[str, Any]) -> None:
    initial_keyframe = str(config["scene"].get("initial_keyframe", ""))
    if initial_keyframe:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, initial_keyframe)
        if key_id < 0:
            raise KeyError(f"MuJoCo keyframe {initial_keyframe!r} was not found.")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)


def apply_contact_friction_scale(model: mujoco.MjModel, task_ids, friction_scale: float) -> None:
    geom_ids = (task_ids.peg_geom, *task_ids.hole_wall_geoms)
    model.geom_friction[list(geom_ids), :] *= friction_scale


def phase_target(
    *,
    phase: str,
    phase_step: int,
    hole_center: np.ndarray,
    reference_xy_offset: np.ndarray,
    approach_height: float,
    descend_height: float,
    insert_depth_target: float,
    descend_steps: int,
    insert_steps: int,
) -> np.ndarray:
    if phase in ("approach", "align"):
        z_offset = approach_height
    elif phase == "descend":
        progress = min(max(phase_step / max(descend_steps, 1), 0.0), 1.0)
        z_offset = approach_height + progress * (descend_height - approach_height)
    elif phase == "insert":
        progress = min(max(phase_step / max(insert_steps, 1), 0.0), 1.0)
        z_offset = descend_height + progress * (-insert_depth_target - descend_height)
    elif phase == "done":
        z_offset = -insert_depth_target
    else:
        raise ValueError(f"Unsupported phase {phase!r}.")
    return hole_center + np.array([reference_xy_offset[0], reference_xy_offset[1], z_offset])


def next_phase(
    *,
    phase: str,
    phase_step: int,
    position_error: float,
    lateral: float,
    axis_alignment: float,
    orient_error: float,
    max_phase_steps: int,
    lateral_threshold: float,
    axis_threshold: float,
    orientation_threshold: float,
    insertion: float,
    descend_height: float,
    insert_depth_target: float,
    descend_steps: int,
    insert_steps: int,
) -> str:
    aligned = lateral <= lateral_threshold and axis_alignment >= axis_threshold and orient_error <= orientation_threshold
    timed_out = phase_step >= max_phase_steps
    if phase == "approach" and ((position_error <= 0.012 and aligned) or timed_out):
        return "align"
    if phase == "align" and ((aligned and phase_step >= 200) or timed_out):
        return "descend"
    if phase == "descend":
        descend_complete = phase_step >= descend_steps and insertion >= -descend_height - 0.01
        if (descend_complete and aligned) or timed_out:
            return "insert"
    if phase == "insert":
        insert_complete = phase_step >= insert_steps and insertion >= insert_depth_target
        if (insert_complete and aligned) or timed_out:
            return "done"
    return phase


def _body_rotation(data: mujoco.MjData, body_id: int) -> np.ndarray:
    return np.array(data.xmat[body_id], dtype=float).reshape(3, 3)


def _site_velocity(model: mujoco.MjModel, data: mujoco.MjData, site_name: str, arm_ids: PandaArmIds) -> tuple[np.ndarray, np.ndarray]:
    jacp, jacr = site_jacobians(model, data, site_name, arm_ids)
    qvel = arm_qvel(data, arm_ids)
    return jacp @ qvel, jacr @ qvel


def collect_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    arm_ids: PandaArmIds,
    task_ids,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    phase: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    peg_tip_site_id = model.site("peg_tip").id
    ee_pos = np.array(data.site_xpos[peg_tip_site_id], dtype=float)
    ee_rot = site_rotation(data, peg_tip_site_id)
    ee_lin_vel, ee_ang_vel = _site_velocity(model, data, "peg_tip", arm_ids)
    peg_pos = np.array(data.xpos[task_ids.peg_body], dtype=float)
    peg_rot = _body_rotation(data, task_ids.peg_body)
    hole_pos = hole_center_position(data, task_ids)
    rel = peg_tip_position(data, task_ids) - hole_pos
    contacts = contact_metrics(model, data, task_ids)
    contact_state = 2.0 if contacts.peg_hole_contact_count > 0 else 1.0 if contacts.peg_contact_count > 0 else 0.0
    orient_vec = orientation_error(ee_rot, target_rotation)
    orient_norm = float(np.linalg.norm(orient_vec))
    insert_depth = insertion_depth(data, task_ids)
    lateral = lateral_error(data, task_ids)
    axis = peg_axis_alignment(data, task_ids, hole_insertion_axis_world())
    obs = np.concatenate(
        [
            ee_pos,
            ee_rot.reshape(-1),
            ee_lin_vel,
            ee_ang_vel,
            peg_pos,
            peg_rot.reshape(-1),
            hole_pos,
            rel,
            np.array(
                [
                    insert_depth,
                    lateral,
                    axis,
                    orient_norm,
                    contact_state,
                    contacts.peg_normal_force,
                ],
                dtype=float,
            ),
        ]
    )
    u_ref = np.concatenate(
        [
            target_position,
            target_rotation.reshape(-1),
            target_position - ee_pos,
            orient_vec,
            np.array([PHASE_TO_ID[phase]], dtype=float),
        ]
    )
    min_dist = np.nan if contacts.min_peg_contact_dist is None else contacts.min_peg_contact_dist
    info = np.array(
        [
            insert_depth,
            lateral,
            axis,
            orient_norm,
            contacts.peg_contact_count,
            contacts.peg_hole_contact_count,
            contacts.peg_normal_force,
            min_dist,
            contact_state,
        ],
        dtype=float,
    )
    return obs, u_ref, info


def _failure_mode(
    *,
    success: bool,
    reached_depth: bool,
    final_lateral: float,
    radial_clearance: float,
    pre_contact_max_lateral: float,
    free_space_lateral_failure: float,
    max_normal_force: float,
    jam_normal_force: float,
    jam_detected: bool,
    final_phase: str,
) -> str:
    if success:
        return "success"
    if jam_detected and max_normal_force >= jam_normal_force:
        return "contact_jamming"
    if reached_depth and final_lateral > radial_clearance:
        return "lateral_offset_failure"
    if pre_contact_max_lateral > free_space_lateral_failure:
        return "free_space_drift"
    if not reached_depth:
        return "incomplete_insertion"
    if final_phase != "done":
        return "timeout"
    return "timeout"


def run_episode(
    scenario_name: str,
    seed: int,
    *,
    scenario_config_path: Path = DEFAULT_SCENARIO_CONFIG,
) -> EpisodeResult:
    scenario_config = load_scenario_config(scenario_config_path)
    defaults = scenario_config["defaults"]
    scene_config, scenario, sampled = sample_scenario(scenario_name, seed, scenario_config)
    thresholds = {**defaults["thresholds"], **scenario.get("thresholds", {})}
    temp_config_path = _write_temp_scene_config(scene_config)
    scene_path = render_config_file(temp_config_path)
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)

    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    apply_contact_friction_scale(model, task_ids, float(sampled["friction_scale"]))
    arm_ids = panda_arm_ids(model)
    hold_current_arm_position(model, data, arm_ids)
    peg_tip_site_id = model.site("peg_tip").id
    target_rotation = site_rotation(data, peg_tip_site_id)
    hole_center = hole_center_position(data, task_ids)
    reference_xy_offset = np.array(sampled["reference_xy_offset"], dtype=float)
    fsm = FsmState()

    obs_rows: list[np.ndarray] = []
    u_ref_rows: list[np.ndarray] = []
    info_rows: list[np.ndarray] = []
    phase_rows: list[int] = []
    time_rows: list[float] = []

    contact_detected = False
    hole_contact_detected = False
    contact_onset_step = -1
    max_normal_force = 0.0
    pre_contact_max_lateral = 0.0
    jam_detected = False
    jam_onset_step = -1
    jam_depth_window = float(thresholds["jam_depth_window"])
    jam_window_steps = int(thresholds["jam_window_steps"])
    jam_normal_force = float(thresholds["jam_normal_force"])

    max_steps = int(scenario.get("max_steps", defaults["max_steps"]))
    for step in range(max_steps + 1):
        phase_step = step - fsm.phase_start
        target_position = phase_target(
            phase=fsm.phase,
            phase_step=phase_step,
            hole_center=hole_center,
            reference_xy_offset=reference_xy_offset,
            approach_height=float(defaults["approach_height"]),
            descend_height=float(defaults["descend_height"]),
            insert_depth_target=float(defaults["insert_depth"]),
            descend_steps=int(defaults["descend_steps"]),
            insert_steps=int(defaults["insert_steps"]),
        )
        obs, u_ref, info = collect_step(
            model,
            data,
            arm_ids=arm_ids,
            task_ids=task_ids,
            target_position=target_position,
            target_rotation=target_rotation,
            phase=fsm.phase,
        )
        obs_rows.append(obs)
        u_ref_rows.append(u_ref)
        info_rows.append(info)
        phase_rows.append(PHASE_TO_ID[fsm.phase])
        time_rows.append(float(data.time))

        lateral = float(info[1])
        axis = float(info[2])
        orient = float(info[3])
        peg_contacts = int(info[4])
        hole_contacts = int(info[5])
        normal_force = float(info[6])
        insertion = float(info[0])
        max_normal_force = max(max_normal_force, normal_force)
        if not contact_detected and fsm.phase in ("descend", "insert"):
            pre_contact_max_lateral = max(pre_contact_max_lateral, lateral)
        if peg_contacts > 0 and not contact_detected:
            contact_detected = True
            contact_onset_step = step
        if hole_contacts > 0:
            hole_contact_detected = True

        if not jam_detected and len(info_rows) > jam_window_steps:
            window = np.vstack(info_rows[-jam_window_steps:])
            window_hole_contact = np.any(window[:, 5] > 0)
            window_max_force = float(np.max(window[:, 6]))
            window_depth_gain = float(window[-1, 0] - window[0, 0])
            if window_hole_contact and window_max_force >= jam_normal_force and window_depth_gain <= jam_depth_window:
                jam_detected = True
                jam_onset_step = step

        next_name = next_phase(
            phase=fsm.phase,
            phase_step=phase_step,
            position_error=float(np.linalg.norm(target_position - peg_tip_position(data, task_ids))),
            lateral=lateral,
            axis_alignment=axis,
            orient_error=orient,
            max_phase_steps=int(defaults["max_phase_steps"]),
            lateral_threshold=float(thresholds["lateral_success"]),
            axis_threshold=float(thresholds["axis_success"]),
            orientation_threshold=float(thresholds["orientation_success"]),
            insertion=insertion,
            descend_height=float(defaults["descend_height"]),
            insert_depth_target=float(defaults["insert_depth"]),
            descend_steps=int(defaults["descend_steps"]),
            insert_steps=int(defaults["insert_steps"]),
        )
        if next_name != fsm.phase:
            fsm.phase = next_name
            fsm.phase_start = step
        if fsm.phase == "done" or step >= max_steps:
            break

        q_target, _ = q_target_for_site_pose(
            model,
            data,
            "peg_tip",
            target_position,
            target_rotation,
            arm_ids,
            position_gain=float(defaults["position_gain"]),
            orientation_gain=float(defaults["orientation_gain"]),
            integration_dt=float(defaults["integration_dt"]),
            damping=float(defaults["damping"]),
            max_delta_norm=float(defaults["insert_max_delta_norm"] if fsm.phase == "insert" else defaults["max_delta_norm"]),
        )
        set_arm_position_ctrl(model, data, arm_ids, q_target)
        mujoco.mj_step(model, data)

    obs_arr = np.vstack(obs_rows)
    u_ref_arr = np.vstack(u_ref_rows)
    info_arr = np.vstack(info_rows)
    phase_arr = np.array(phase_rows, dtype=np.int32)
    time_arr = np.array(time_rows, dtype=float)

    final = info_arr[-1]
    reached_depth = float(final[0]) >= float(defaults["insert_depth"])
    within_radial_clearance = float(final[1]) <= geometry.radial_clearance
    success = (
        reached_depth
        and float(final[1]) <= float(thresholds["lateral_success"])
        and float(final[2]) >= float(thresholds["axis_success"])
        and float(final[3]) <= float(thresholds["orientation_success"])
    )
    failure_mode = _failure_mode(
        success=success,
        reached_depth=reached_depth,
        final_lateral=float(final[1]),
        radial_clearance=geometry.radial_clearance,
        pre_contact_max_lateral=pre_contact_max_lateral,
        free_space_lateral_failure=float(thresholds["free_space_lateral_failure"]),
        max_normal_force=max_normal_force,
        jam_normal_force=float(thresholds["jam_normal_force"]),
        jam_detected=jam_detected,
        final_phase=fsm.phase,
    )
    summary = {
        "scenario": scenario_name,
        "seed": seed,
        "success": success,
        "failure_mode": failure_mode,
        "steps": int(len(time_arr) - 1),
        "final_depth": float(final[0]),
        "final_lateral_error": float(final[1]),
        "final_axis_alignment": float(final[2]),
        "final_orientation_error": float(final[3]),
        "contact_detected": contact_detected,
        "hole_contact_detected": hole_contact_detected,
        "contact_onset_step": contact_onset_step,
        "max_normal_force": max_normal_force,
        "jam_detected": jam_detected,
        "jam_onset_step": jam_onset_step,
        "reached_depth": reached_depth,
        "within_radial_clearance": within_radial_clearance,
        "radial_clearance": geometry.radial_clearance,
        "final_phase": fsm.phase,
        "sampled_parameters": sampled,
    }
    arrays = {
        "obs": obs_arr,
        "u_ref": u_ref_arr,
        "info": info_arr,
        "phase": phase_arr,
        "time": time_arr,
    }
    validate_episode_arrays(arrays, summary)
    return EpisodeResult(
        timesteps=len(time_arr),
        arrays=arrays,
        summary=summary,
        scenario=scenario_name,
        seed=seed,
        success=success,
        failure_mode=failure_mode,
    )
