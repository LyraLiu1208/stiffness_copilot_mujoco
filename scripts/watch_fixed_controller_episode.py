#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import queue
import struct
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.contact.state import extract_contact_state  # noqa: E402
from stiffness_copilot_mujoco.controllers.impedance import task_space_impedance_torque  # noqa: E402
from stiffness_copilot_mujoco.controllers.stiffness_command_smoothing import (  # noqa: E402
    StiffnessCommandSmoother,
    resolve_deployment_stiffness_smoothing_config,
)
from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    load_track_a_controller_runtime,
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.evaluation.force_metrics import ForceMetricThresholds  # noqa: E402
from stiffness_copilot_mujoco.franka_viewer import load_model  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import (  # noqa: E402
    geometry_from_config,
    hole_center_position,
    insertion_depth,
    lateral_error,
    load_scene_config,
)
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl  # noqa: E402
from stiffness_copilot_mujoco.pose_math import site_rotation  # noqa: E402
from stiffness_copilot_mujoco.robustness import get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import (  # noqa: E402
    RolloutConfig,
    cleanup_runtime_scene,
    clip_torque,
    phase_for_step,
    scene_for_rollout,
    target_position_for_phase,
    target_position_stiffness_matrix,
    target_position_with_teleop_noise,
    target_rotation_with_peg_tilt,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import (  # noqa: E402
    DEFAULT_EYE_IN_HAND_CAMERA_FORWARD,
    DEFAULT_EYE_IN_HAND_CAMERA_FOVY,
    DEFAULT_EYE_IN_HAND_CAMERA_NAME,
    DEFAULT_EYE_IN_HAND_CAMERA_POS,
    DEFAULT_EYE_IN_HAND_CAMERA_UP,
    validate_canonical_eye_in_hand_camera_config,
)
from stiffness_copilot_mujoco.vision.rendering import MujocoRgbRenderer  # noqa: E402
from stiffness_copilot_mujoco.episodes.teleop_proxy import nominal_hole_rotation, validate_teleop_mode  # noqa: E402


PHASE_IDS = {
    "approach_hold": 0,
    "descend": 1,
    "insert": 2,
    "final_hold": 3,
    "done": 4,
}

DEFAULT_VIEWER_PYTHON = Path("/opt/anaconda3/bin/python")
LIVE_IMAGE_WINDOW_SCRIPT = ROOT / "scripts" / "live_image_window.py"
TUNED_CIRCLE_CAMERA_CONFIG = ROOT / "configs" / "scenes" / "residual_bc" / "circle_tuned_camera.yaml"


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write PNG frame to {path}")


def _unique_dir(path: Path) -> Path:
    candidate = path
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = path.with_name(f"{path.name}_rerun{suffix}")
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


class _EyeInHandWindow:
    def __init__(self, *, python_path: Path, script_path: Path, title: str) -> None:
        if not python_path.exists():
            raise FileNotFoundError(f"Image viewer Python not found: {python_path}")
        if not script_path.exists():
            raise FileNotFoundError(f"Image viewer script not found: {script_path}")
        self._proc = subprocess.Popen(
            [str(python_path), "-u", str(script_path), "--title", title],
            stdin=subprocess.PIPE,
        )
        if self._proc.stdin is None:
            raise RuntimeError("Failed to open stdin for eye-in-hand image viewer.")
        self._stdin = self._proc.stdin
        self._closed = False

    def send(self, image: np.ndarray) -> None:
        if self._closed:
            return
        frame = np.asarray(image, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Failed to encode eye-in-hand frame as PNG.")
        payload = encoded.tobytes()
        try:
            self._stdin.write(struct.pack("!I", len(payload)))
            self._stdin.write(payload)
            self._stdin.flush()
        except BrokenPipeError as exc:
            self._closed = True
            raise RuntimeError("Eye-in-hand image window closed.") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._stdin.write(struct.pack("!I", 0))
            self._stdin.flush()
        except Exception:
            pass
        try:
            self._stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=1.0)
        except Exception:
            try:
                self._proc.terminate()
            except Exception:
                pass


def _viewer_running(viewer: Any) -> bool:
    try:
        return bool(viewer.is_running())
    except Exception:
        return True


def _build_third_person_camera(lookat: np.ndarray) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.asarray(lookat, dtype=float)
    camera.distance = 0.90
    camera.azimuth = 135.0
    camera.elevation = -25.0
    camera.orthographic = 0
    camera.fixedcamid = -1
    camera.trackbodyid = -1
    return camera


def _print_step(*, step: int, phase: str, depth: float, contact_force: float, contact_state: bool, final: bool = False) -> None:
    prefix = "[final]" if final else "[step]"
    print(
        f"{prefix} step={step} phase={phase} depth={depth:.6f} "
        f"contact_force={contact_force:.6f} contact={int(contact_state)}",
        flush=True,
    )


def _default_scene_config_path(scene: str, scene_spec_path: Path | None) -> Path:
    if scene == "circle" and TUNED_CIRCLE_CAMERA_CONFIG.exists():
        return TUNED_CIRCLE_CAMERA_CONFIG
    if scene_spec_path is None:
        raise ValueError(f"Scene spec for {scene!r} does not provide a config_path.")
    return scene_spec_path


def _camera_pose_from_config(scene_config: dict[str, Any], *, camera_name: str) -> tuple[np.ndarray, np.ndarray, float]:
    vision = scene_config.get("vision", {})
    if not isinstance(vision, dict):
        raise TypeError("vision must be a mapping when provided.")
    camera_cfg = vision.get("eye_in_hand_camera", {})
    if not isinstance(camera_cfg, dict):
        raise TypeError("vision.eye_in_hand_camera must be a mapping when provided.")
    if str(camera_cfg.get("name", DEFAULT_EYE_IN_HAND_CAMERA_NAME)) != camera_name:
        raise ValueError(
            f"Scene config camera name {camera_cfg.get('name')!r} does not match requested camera {camera_name!r}."
        )
    local_position = np.asarray(camera_cfg.get("pos", DEFAULT_EYE_IN_HAND_CAMERA_POS), dtype=np.float64)
    forward = np.asarray(camera_cfg.get("forward", DEFAULT_EYE_IN_HAND_CAMERA_FORWARD), dtype=np.float64)
    up = np.asarray(camera_cfg.get("up", DEFAULT_EYE_IN_HAND_CAMERA_UP), dtype=np.float64)
    right = np.cross(forward, up)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    true_up = np.cross(right, forward)
    true_up /= max(float(np.linalg.norm(true_up)), 1e-12)
    rotation = np.column_stack([right, true_up, forward])
    fovy = float(camera_cfg.get("fovy", DEFAULT_EYE_IN_HAND_CAMERA_FOVY))
    return local_position, rotation, fovy


def _apply_camera_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_id: int,
    local_position: np.ndarray,
    rotation: np.ndarray,
    fovy: float,
) -> None:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=np.float64).reshape(9))
    model.cam_pos[camera_id] = np.asarray(local_position, dtype=np.float64)
    model.cam_quat[camera_id] = quat
    model.cam_fovy[camera_id] = float(fovy)
    mujoco.mj_forward(model, data)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch one fixed-controller Track A episode with the tuned raw eye-in-hand camera.")
    parser.add_argument("--scene", choices=("circle", "polygon", "star"), default="circle")
    parser.add_argument(
        "--scene-config-path",
        type=Path,
        default=None,
        help="Optional explicit scene config YAML. Defaults to the tuned circle config when scene=circle.",
    )
    parser.add_argument("--controller-id", default="track_a_c600")
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--perturbation-mode",
        choices=("nominal", "robustness"),
        default="robustness",
        help="Nominal uses the unperturbed scene; robustness samples one randomized perturbation.",
    )
    parser.add_argument("--view", choices=("third_person", "eye_in_hand", "both"), default="eye_in_hand")
    parser.add_argument("--realtime", action="store_true", help="Sleep to approximate wall-clock playback.")
    parser.add_argument("--slowdown", type=float, default=1.0, help="Multiply the simulation timestep sleep.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Optionally save sampled PNG frames outside experiment artifact directories.",
    )
    parser.add_argument(
        "--save-frames-dir",
        type=Path,
        default=None,
        help="Directory used when --save-frames is set. Defaults to ./visual_watch_frames/...",
    )
    parser.add_argument("--save-frame-stride", type=int, default=250)
    parser.add_argument("--camera-name", type=str, default=DEFAULT_EYE_IN_HAND_CAMERA_NAME)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    scenario = get_track_a_scenario(args.scene, scenarios_yaml=args.scenarios_yaml)
    expected_controller_id = scenario.main_controller_id or scenario.observation_controller_id
    if expected_controller_id is None:
        raise ValueError(f"Scenario {scenario.scenario_id!r} does not define a controller_id to evaluate.")
    if args.controller_id != expected_controller_id:
        raise ValueError(
            f"Scenario {scenario.scenario_id!r} expects controller_id {expected_controller_id!r}, got {args.controller_id!r}."
        )

    scene_spec = get_scene_spec(args.scene)
    scene_config_path = args.scene_config_path or _default_scene_config_path(args.scene, scene_spec.config_path)
    nominal_scene_config = load_scene_config(scene_config_path)
    validate_canonical_eye_in_hand_camera_config(nominal_scene_config)
    rollout_config = replace(
        RolloutConfig(),
        config_path=scene_config_path,
        max_steps=args.max_steps,
    )
    controller_entry, controller_profile, gains = load_track_a_controller_runtime(
        args.controller_id,
        controllers_yaml=args.controllers_yaml,
    )

    perturbation = None
    sampled_perturbation_or_null: dict[str, Any] | None = None
    if args.perturbation_mode == "robustness":
        preset = get_robustness_preset(args.scene)
        perturbation = sample_robustness_perturbations(scene=args.scene, episodes=1, seed=args.seed, preset=preset)[0]
        sampled_perturbation_or_null = perturbation.to_dict()

    print(
        json.dumps(
            {
                "scene": args.scene,
                "controller_id": args.controller_id,
                "controller_profile": controller_profile,
                "seed": args.seed,
                "view": args.view,
                "realtime": bool(args.realtime),
                "slowdown": float(args.slowdown),
                "camera_name": args.camera_name,
                "image_shape": [args.image_height, args.image_width, 3],
                "perturbation_mode": args.perturbation_mode,
                "sampled_perturbation_or_null": _json_ready(sampled_perturbation_or_null),
                "scene_config_path_used": str(scene_config_path),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )

    scene_path, scene_config = scene_for_rollout(scene_config_path, perturbation)
    model = None
    data = None
    eye_renderer = None
    third_person_renderer = None
    passive_viewer = None
    eye_window = None
    save_root: Path | None = None
    smoother = None

    try:
        model = load_model(scene_path)
        data = mujoco.MjData(model)
        reset_from_config(model, data, scene_config)

        geometry = geometry_from_config(scene_config)
        task_ids = peg_hole_ids(model, segments=geometry.segments)
        arm_ids = panda_arm_ids(model)
        nullspace_target_qpos = arm_qpos(data, arm_ids)
        hole_center = hole_center_position(data, task_ids)
        initial_site_rotation = site_rotation(data, model.site(rollout_config.site_name).id)
        effective_teleop_mode = validate_teleop_mode(scenario.teleop_mode or "position_only")
        if effective_teleop_mode == "position_orientation":
            target_rotation = nominal_hole_rotation(nominal_scene_config)
        else:
            target_rotation = target_rotation_with_peg_tilt(initial_site_rotation, perturbation)

        camera_local_position, camera_rotation, camera_fovy = _camera_pose_from_config(
            scene_config,
            camera_name=args.camera_name,
        )
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera_name)
        if camera_id < 0:
            raise ValueError(f"Unknown camera {args.camera_name!r}.")
        _apply_camera_pose(
            model,
            data,
            camera_id=camera_id,
            local_position=camera_local_position,
            rotation=camera_rotation,
            fovy=camera_fovy,
        )

        smoothing_config = resolve_deployment_stiffness_smoothing_config(None)
        smoother = StiffnessCommandSmoother(
            smoothing_config,
            simulation_dt_seconds=float(scene_config.get("physics", {}).get("timestep", 0.002)),
        )

        eye_stream_active = args.view in {"eye_in_hand", "both"}
        if args.save_frames:
            default_save_root = ROOT / "visual_watch_frames" / f"{args.scene}_seed{args.seed}"
            save_root = _unique_dir(args.save_frames_dir or default_save_root)
            (save_root / "third_person").mkdir(parents=True, exist_ok=True)
            (save_root / "eye_in_hand").mkdir(parents=True, exist_ok=True)
        if eye_stream_active or args.save_frames:
            eye_renderer = MujocoRgbRenderer(
                model,
                camera_name=args.camera_name,
                width=args.image_width,
                height=args.image_height,
                renderer_mode="native",
            )
            eye_renderer.render(data)
        if args.save_frames:
            third_person_renderer = mujoco.Renderer(model, height=args.image_height, width=args.image_width)
        if eye_stream_active:
            eye_window = _EyeInHandWindow(
                python_path=DEFAULT_VIEWER_PYTHON,
                script_path=LIVE_IMAGE_WINDOW_SCRIPT,
                title=f"eye_in_hand_rgb::{args.scene}",
            )

        if args.view in {"third_person", "both"}:
            passive_viewer = mujoco.viewer.launch_passive(model, data)
            third_person_cam = _build_third_person_camera(hole_center)
            passive_viewer.cam.type = third_person_cam.type
            passive_viewer.cam.lookat[:] = third_person_cam.lookat
            passive_viewer.cam.distance = third_person_cam.distance
            passive_viewer.cam.azimuth = third_person_cam.azimuth
            passive_viewer.cam.elevation = third_person_cam.elevation
            passive_viewer.cam.orthographic = third_person_cam.orthographic
            passive_viewer.cam.fixedcamid = third_person_cam.fixedcamid
            passive_viewer.cam.trackbodyid = third_person_cam.trackbodyid
            passive_viewer.sync()

        print(f"renderer_mode: {eye_renderer.mode if eye_renderer is not None else 'mujoco_viewer_only'}", flush=True)
        print(
            f"[state] camera raw stream uses scene_config_path={scene_config_path} camera_name={args.camera_name}",
            flush=True,
        )

        contact_detected = False
        max_contact_force = 0.0
        final_depth = 0.0
        final_lateral_error = 0.0
        final_contact_force = 0.0
        final_contact_state = False
        max_depth_seen = -np.inf
        max_depth_step = 0
        success = False
        steps_run = 0

        def _maybe_render_and_save(step_index: int, *, current_frame: np.ndarray | None = None) -> None:
            nonlocal save_root, third_person_renderer
            if args.save_frames and save_root is not None:
                if step_index == 0 or step_index % max(args.save_frame_stride, 1) == 0 or step_index == final_step:
                    if third_person_renderer is not None:
                        third_person_renderer.update_scene(data, camera=_build_third_person_camera(hole_center))
                        third_frame = third_person_renderer.render()
                        _save_png(save_root / "third_person" / f"step_{step_index:05d}.png", third_frame)
                    if current_frame is not None:
                        _save_png(save_root / "eye_in_hand" / f"step_{step_index:05d}.png", current_frame)

        total_steps = rollout_config.total_steps
        final_step = total_steps

        for step in range(total_steps + 1):
            if passive_viewer is not None and not _viewer_running(passive_viewer):
                print("[stop] third_person viewer closed", flush=True)
                break

            phase, phase_step, phase_length = phase_for_step(step, rollout_config)
            phase_id = PHASE_IDS[phase]
            target_position = target_position_for_phase(
                phase=phase,
                phase_step=phase_step,
                phase_length=phase_length,
                hole_center=hole_center,
                xy_offset=np.zeros(2, dtype=float),
                config=rollout_config,
            )
            if args.perturbation_mode == "robustness":
                target_position = target_position_with_teleop_noise(
                    target_position,
                    step=step,
                    config=rollout_config,
                    perturbation=perturbation,
                )

            target_stiffness = target_position_stiffness_matrix(gains, controller_entry.position_stiffness_matrix)
            smoothing_step = smoother.apply(step=step, target_matrix=target_stiffness)
            command = task_space_impedance_torque(
                model,
                data,
                site_name=rollout_config.site_name,
                target_position=target_position,
                target_rotation=target_rotation,
                arm_ids=arm_ids,
                gains=gains,
                position_stiffness_matrix=smoothing_step.command_matrix,
                nullspace_target_qpos=nullspace_target_qpos,
                clip_to_ctrlrange=False,
            )
            commanded_torque, _saturated = clip_torque(model, arm_ids, command.torque)

            obs, u_ref, info = collect_step(
                model,
                data,
                arm_ids=arm_ids,
                task_ids=task_ids,
                target_position=target_position,
                target_rotation=target_rotation,
                phase_id=phase_id,
            )
            del obs, u_ref

            contact = extract_contact_state((model, data, task_ids))
            depth = float(info[0])
            lateral = float(info[1])
            contact_force = float(contact.normal_force)
            contact_state = bool(contact.in_contact)
            if contact_state and not contact_detected:
                contact_detected = True
                print(f"[contact] step={step} depth={depth:.6f} normal_force={contact_force:.6f}", flush=True)
            max_contact_force = max(max_contact_force, contact_force)
            if depth > max_depth_seen:
                max_depth_seen = depth
                max_depth_step = step

            if step % max(args.print_every, 1) == 0 or step == total_steps:
                _print_step(
                    step=step,
                    phase=phase,
                    depth=depth,
                    contact_force=contact_force,
                    contact_state=contact_state,
                    final=step == total_steps,
                )

            eye_frame = None
            if eye_renderer is not None and (eye_stream_active or args.save_frames):
                eye_frame = np.asarray(eye_renderer.render(data), dtype=np.uint8)
                if eye_stream_active and eye_window is not None:
                    try:
                        eye_window.send(eye_frame)
                    except RuntimeError as exc:
                        print(f"[stop] {exc}", flush=True)
                        break

            _maybe_render_and_save(step, current_frame=eye_frame)

            final_depth = depth
            final_lateral_error = lateral
            final_contact_force = contact_force
            final_contact_state = contact_state
            steps_run = step

            if phase == "done":
                success = bool(final_depth >= 0.95 * rollout_config.insert_depth)
                break

            set_arm_torque_ctrl(model, data, arm_ids, commanded_torque)
            mujoco.mj_step(model, data)
            if passive_viewer is not None:
                passive_viewer.sync()

            if args.realtime:
                sleep_seconds = max(float(model.opt.timestep) * max(float(args.slowdown), 0.0), 0.0)
                if sleep_seconds > 0.0:
                    time.sleep(sleep_seconds)

        success = bool(final_depth >= 0.95 * rollout_config.insert_depth)
        summary = {
            "scene": args.scene,
            "controller_id": args.controller_id,
            "controller_profile": controller_profile,
            "seed": int(args.seed),
            "teleop_mode": effective_teleop_mode,
            "view": args.view,
            "renderer_mode": eye_renderer.mode if eye_renderer is not None else "mujoco_viewer_only",
            "camera_name_used": args.camera_name,
            "image_shape": [args.image_height, args.image_width, 3],
            "num_steps": int(steps_run + 1),
            "success": bool(success),
            "final_depth_or_insertion_metric_if_available": float(final_depth),
            "final_lateral_error_if_available": float(final_lateral_error),
            "max_contact_force_if_available": float(max_contact_force),
            "max_depth_seen": float(max_depth_seen if np.isfinite(max_depth_seen) else final_depth),
            "max_depth_step": int(max_depth_step),
            "contact_detected": bool(contact_detected),
            "third_person_video_path_or_frame_dir": None
            if not args.save_frames
            else str((save_root / "third_person") if save_root is not None else ""),
            "eye_in_hand_video_path_or_frame_dir": None
            if not args.save_frames
            else str((save_root / "eye_in_hand") if save_root is not None else ""),
            "scene_config_path_used": str(scene_config_path),
            "perturbation_mode": args.perturbation_mode,
            "sampled_perturbation_or_null": _json_ready(sampled_perturbation_or_null),
            "notes": [
                "Interactive visual watch only; no training, DINOv3, residual policy, or paired screening.",
                "Eye-in-hand viewing is raw RGB only and uses the same rendering path as the camera tuner.",
                "Third-person viewing uses the passive MuJoCo viewer when requested.",
                "Saving frames is optional and off by default.",
            ]
            + (
                [f"Frames saved under {save_root}"]
                if args.save_frames and save_root is not None
                else ["No frames were saved."]
            ),
        }
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        if args.save_frames and save_root is not None:
            print(f"saved_frames_dir: {save_root}", flush=True)
        print(
            f"final success={int(success)} depth={final_depth:.6f} max_contact_force={max_contact_force:.6f} "
            f"steps={steps_run + 1}",
            flush=True,
        )
        return 0
    finally:
        if passive_viewer is not None:
            try:
                passive_viewer.close()
            except Exception:
                pass
        if eye_window is not None:
            try:
                eye_window.close()
            except Exception:
                pass
        if eye_renderer is not None:
            try:
                eye_renderer.close()
            except Exception:
                pass
        if third_person_renderer is not None:
            try:
                third_person_renderer.close()
            except Exception:
                pass
        if scene_path.name.startswith("runtime_"):
            cleanup_runtime_scene(scene_path)


if __name__ == "__main__":
    raise SystemExit(main())
