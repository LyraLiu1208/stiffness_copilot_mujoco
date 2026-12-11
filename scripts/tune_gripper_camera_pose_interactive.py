#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import queue
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    load_track_a_controller_runtime,
)
from stiffness_copilot_mujoco.controllers.track_a_scenarios import (  # noqa: E402
    DEFAULT_TRACK_A_SCENARIOS_YAML,
    get_track_a_scenario,
)
from stiffness_copilot_mujoco.franka_viewer import load_model  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import (  # noqa: E402
    geometry_from_config,
    hole_center_position,
    load_scene_config,
)
from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    get_robustness_preset,
    sample_robustness_perturbations,
)
from stiffness_copilot_mujoco.rollouts.fixed_impedance import cleanup_runtime_scene, scene_for_rollout  # noqa: E402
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
from stiffness_copilot_mujoco.rollout_observation import reset_from_config  # noqa: E402


DEFAULT_VIEWER_PYTHON = Path("/opt/anaconda3/bin/python")
LIVE_CAMERA_TUNER_WINDOW_SCRIPT = ROOT / "scripts" / "live_camera_tuner_window.py"


@dataclass
class CameraPoseState:
    attachment_parent: str = "hand"
    mount_type: str = "hand_mounted_standoff"
    local_position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    local_yaw_pitch_roll: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    base_rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    fovy: float = 55.0

    def current_rotation(self) -> np.ndarray:
        yaw, pitch, roll = (float(x) for x in self.local_yaw_pitch_roll)
        delta = _rotation_z(yaw) @ _rotation_y(pitch) @ _rotation_x(roll)
        return self.base_rotation @ delta

    def local_forward(self) -> np.ndarray:
        return self.current_rotation()[:, 2]

    def local_up(self) -> np.ndarray:
        return self.current_rotation()[:, 1]

    def to_pose_dict(
        self,
        *,
        scene: str,
        controller_id: str,
        seed: int,
        perturbation_mode: str,
        sampled_perturbation_or_null: dict[str, Any] | None,
        world_position: np.ndarray | None = None,
        world_forward: np.ndarray | None = None,
        world_up: np.ndarray | None = None,
    ) -> dict[str, Any]:
        payload = {
            "camera_name": DEFAULT_EYE_IN_HAND_CAMERA_NAME,
            "attachment_parent": self.attachment_parent,
            "mount_type": self.mount_type,
            "local_position": [float(x) for x in self.local_position],
            "local_yaw_pitch_roll": [float(x) for x in self.local_yaw_pitch_roll],
            "local_forward": [float(x) for x in self.local_forward()],
            "local_up": [float(x) for x in self.local_up()],
            "fovy": float(self.fovy),
            "scene": scene,
            "controller_id": controller_id,
            "seed": int(seed),
            "perturbation_mode": perturbation_mode,
            "sampled_perturbation_or_null": sampled_perturbation_or_null,
        }
        if world_position is not None:
            payload["world_position_at_save_time"] = [float(x) for x in world_position]
        if world_forward is not None:
            payload["world_forward_at_save_time"] = [float(x) for x in world_forward]
        if world_up is not None:
            payload["world_up_at_save_time"] = [float(x) for x in world_up]
        return payload


class _CameraTunerWindow:
    def __init__(
        self,
        *,
        python_path: Path,
        script_path: Path,
        title: str,
        initial_fovy_deg: float,
    ) -> None:
        if not python_path.exists():
            raise FileNotFoundError(f"Control panel Python not found: {python_path}")
        if not script_path.exists():
            raise FileNotFoundError(f"Control panel script not found: {script_path}")
        self._proc = subprocess.Popen(
            [
                str(python_path),
                "-u",
                str(script_path),
                "--title",
                title,
                "--controls-title",
                "camera_pose_controls",
                "--initial-fovy-deg",
                f"{float(initial_fovy_deg):.6f}",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Failed to open pipes for the camera tuner window.")
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout
        self._closed = False
        self._latest_state: dict[str, Any] | None = None
        self._state_dirty = False
        self._events: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read_messages, daemon=True)
        self._reader.start()

    def _read_messages(self) -> None:
        try:
            for line in self._stdout:
                if not line:
                    continue
                try:
                    text = line.decode("utf-8", errors="ignore").strip()
                except Exception:
                    continue
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                kind = payload.get("type")
                if kind == "state":
                    self._latest_state = payload
                    self._state_dirty = True
                elif kind == "event":
                    name = payload.get("name")
                    if isinstance(name, str):
                        self._events.put(name)
        finally:
            self._events.put(None)

    def poll_state(self) -> dict[str, Any] | None:
        if not self._state_dirty:
            return None
        self._state_dirty = False
        return dict(self._latest_state or {})

    def poll_event(self) -> str | None:
        try:
            value = self._events.get_nowait()
        except queue.Empty:
            return None
        return value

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
            raise RuntimeError("Camera tuner window closed.") from exc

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


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(_json_ready(payload), sort_keys=False), encoding="utf-8")


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write PNG image to {path}")


def _unique_run_dir(base_dir: Path, *, prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = base_dir / f"{prefix}_{stamp}"
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = base_dir / f"{prefix}_{stamp}_rerun{suffix}"
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _rotation_x(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rotation_y(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rotation_z(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _normalize(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    return value / norm


def _basis_from_forward_up(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward_vec = _normalize(forward)
    up_vec = _normalize(up)
    right_vec = np.cross(forward_vec, up_vec)
    right_norm = float(np.linalg.norm(right_vec))
    if right_norm <= 1e-12:
        raise ValueError("Camera forward and up vectors must not be collinear.")
    right_vec /= right_norm
    true_up_vec = np.cross(right_vec, forward_vec)
    true_up_vec /= max(float(np.linalg.norm(true_up_vec)), 1e-12)
    return np.column_stack([right_vec, true_up_vec, forward_vec])


def _mat_to_quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=np.float64).reshape(9))
    return quat


def _project_world_point_to_image(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_name: str,
    point_world: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, bool]:
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if camera_id < 0:
        raise ValueError(f"Unknown camera {camera_name!r}.")
    camera_pos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    camera_mat = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    fovy = float(model.cam_fovy[camera_id])
    point_cam = (np.asarray(point_world, dtype=np.float64) - camera_pos[None, :]) @ camera_mat
    depth = float(point_cam[0, 2])
    if depth <= 1e-6:
        return np.array([np.nan, np.nan], dtype=np.float64), False
    focal = 0.5 * height / math.tan(math.radians(fovy) / 2.0)
    x = width * 0.5 + focal * float(point_cam[0, 0]) / depth
    y = height * 0.5 - focal * float(point_cam[0, 1]) / depth
    visible = 0.0 <= x < float(width) and 0.0 <= y < float(height)
    return np.array([x, y], dtype=np.float64), visible


def _overlay_debug(
    frame: np.ndarray,
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_name: str,
    width: int,
    height: int,
    pose_state: CameraPoseState,
) -> np.ndarray:
    overlay = np.asarray(frame, dtype=np.uint8).copy()
    peg_tip_site = model.site("peg_tip").id
    hole_center_site = model.site("hole_center").id
    peg_tip_world = np.asarray(data.site_xpos[peg_tip_site], dtype=np.float64)
    hole_world = np.asarray(data.site_xpos[hole_center_site], dtype=np.float64)
    peg_xy, peg_visible = _project_world_point_to_image(
        model,
        data,
        camera_name=camera_name,
        point_world=peg_tip_world,
        width=width,
        height=height,
    )
    hole_xy, hole_visible = _project_world_point_to_image(
        model,
        data,
        camera_name=camera_name,
        point_world=hole_world,
        width=width,
        height=height,
    )
    if peg_visible:
        cv2.circle(overlay, (int(round(peg_xy[0])), int(round(peg_xy[1]))), 4, (0, 0, 255), -1)
        cv2.putText(overlay, "peg_tip", (8, height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    if hole_visible:
        cv2.circle(overlay, (int(round(hole_xy[0])), int(round(hole_xy[1]))), 4, (255, 255, 0), -1)
        cv2.putText(overlay, "hole_center", (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
    pose_line = (
        f"pos={np.array2string(pose_state.local_position, precision=3, suppress_small=True)} "
        f"ypr={np.array2string(pose_state.local_yaw_pitch_roll, precision=3, suppress_small=True)} "
        f"fovy={pose_state.fovy:.1f}"
    )
    cv2.putText(overlay, pose_line, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def _load_initial_pose(scene_config: dict[str, Any], initial_pose_path: Path | None) -> CameraPoseState:
    camera_cfg = scene_config.get("vision", {}).get("eye_in_hand_camera", {}) if isinstance(scene_config.get("vision", {}), dict) else {}
    if initial_pose_path is not None:
        payload = yaml.safe_load(initial_pose_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Initial camera pose file {initial_pose_path} must contain a mapping.")
        camera_cfg = payload
    local_position = np.asarray(camera_cfg.get("local_position") or camera_cfg.get("pos") or DEFAULT_EYE_IN_HAND_CAMERA_POS, dtype=float)
    local_forward = np.asarray(camera_cfg.get("local_forward") or camera_cfg.get("forward") or DEFAULT_EYE_IN_HAND_CAMERA_FORWARD, dtype=float)
    local_up = np.asarray(camera_cfg.get("local_up") or camera_cfg.get("up") or DEFAULT_EYE_IN_HAND_CAMERA_UP, dtype=float)
    base_rotation = _basis_from_forward_up(local_forward, local_up)
    fovy = float(camera_cfg.get("fovy", DEFAULT_EYE_IN_HAND_CAMERA_FOVY))
    return CameraPoseState(
        local_position=local_position,
        local_yaw_pitch_roll=np.zeros(3, dtype=float),
        base_rotation=base_rotation,
        fovy=fovy,
    )


def _apply_pose_to_model(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    camera_id: int,
    pose_state: CameraPoseState,
) -> None:
    rotation = pose_state.current_rotation()
    model.cam_pos[camera_id] = np.asarray(pose_state.local_position, dtype=np.float64)
    model.cam_quat[camera_id] = _mat_to_quat(rotation)
    model.cam_fovy[camera_id] = float(pose_state.fovy)
    mujoco.mj_forward(model, data)


def _current_world_pose(model: mujoco.MjModel, data: mujoco.MjData, *, camera_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    pos = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
    return pos, rot[:, 2], rot[:, 1]


def _save_selected_pose(
    *,
    run_dir: Path,
    pose_state: CameraPoseState,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_id: int,
    latest_raw_frame: np.ndarray,
    scene: str,
    controller_id: str,
    seed: int,
    perturbation_mode: str,
    sampled_perturbation_or_null: dict[str, Any] | None,
) -> None:
    world_position, world_forward, world_up = _current_world_pose(model, data, camera_id=camera_id)
    payload = pose_state.to_pose_dict(
        scene=scene,
        controller_id=controller_id,
        seed=seed,
        perturbation_mode=perturbation_mode,
        sampled_perturbation_or_null=sampled_perturbation_or_null,
        world_position=world_position,
        world_forward=world_forward,
        world_up=world_up,
    )
    yaml_path = run_dir / "selected_camera_pose.yaml"
    json_path = run_dir / "selected_camera_pose.json"
    preview_path = run_dir / "preview_raw_rgb.png"
    _write_yaml(yaml_path, payload)
    _write_json(json_path, payload)
    _write_png(preview_path, latest_raw_frame)
    print(f"[save] wrote {yaml_path}")
    print(f"[save] wrote {json_path}")
    print(f"[save] wrote {preview_path}")


def _apply_control_state(
    pose_state: CameraPoseState,
    *,
    anchor_position: np.ndarray,
    anchor_rotation: np.ndarray,
    anchor_fovy: float,
    control_state: dict[str, Any],
) -> None:
    dx_mm = float(control_state.get("dx_mm", 200)) - 200.0
    dy_mm = float(control_state.get("dy_mm", 200)) - 200.0
    dz_mm = float(control_state.get("dz_mm", 200)) - 200.0
    yaw_deg = float(control_state.get("yaw_deg", 0.0))
    pitch_deg = float(control_state.get("pitch_deg", 0.0))
    roll_deg = float(control_state.get("roll_deg", 0.0))
    fovy_deg = float(control_state.get("fovy_deg", anchor_fovy))

    pose_state.attachment_parent = "hand"
    pose_state.mount_type = "hand_mounted_standoff"
    pose_state.local_position = np.asarray(anchor_position, dtype=np.float64) + np.array([dx_mm, dy_mm, dz_mm], dtype=np.float64) / 1000.0
    pose_state.local_yaw_pitch_roll = np.deg2rad(np.array([yaw_deg, pitch_deg, roll_deg], dtype=np.float64))
    pose_state.base_rotation = np.asarray(anchor_rotation, dtype=np.float64)
    pose_state.fovy = fovy_deg


def _print_help() -> None:
    print(
        "\n".join(
            [
                "Camera tuning panel:",
                "  dx/dy/dz are offsets in millimeters around the loaded initial pose.",
                "  yaw/pitch/roll are relative offsets in degrees.",
                "  fovy is the raw field of view in degrees.",
                "  debug_overlay toggles peg/hole projection guides on the displayed image.",
                "  Save pose writes YAML/JSON + preview_raw_rgb.png into the run directory.",
                "  Reset pose returns all sliders to the initial pose.",
                "  Quit closes the tuning session.",
                "The MuJoCo viewer stays open with its native right sidebar so you can move the arm manually without stepping the controller.",
            ]
        ),
        flush=True,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactively tune a gripper-mounted eye-in-hand camera pose.")
    parser.add_argument("--scene", choices=("circle", "polygon", "star"), default="circle")
    parser.add_argument("--controller-id", default="track_a_c600")
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--scenarios-yaml", type=Path, default=DEFAULT_TRACK_A_SCENARIOS_YAML)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--perturbation-mode",
        choices=("nominal", "robustness"),
        default="nominal",
        help="Nominal uses the unperturbed scene. Robustness samples one perturbation and reuses it for the whole session.",
    )
    parser.add_argument(
        "--initial-camera-pose",
        type=Path,
        default=None,
        help="Optional JSON/YAML file containing a previously saved camera pose.",
    )
    parser.add_argument("--camera-name", type=str, default=DEFAULT_EYE_IN_HAND_CAMERA_NAME)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--print-every", type=int, default=50, help="How often to print the current pose while tuning.")
    parser.add_argument("--no-third-person", action="store_true", help="Disable the third-person MuJoCo viewer.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "camera_pose_tuning",
        help="Base output directory for selected pose files.",
    )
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
    perturbation = None
    sampled_perturbation_or_null: dict[str, Any] | None = None
    if args.perturbation_mode == "robustness":
        preset = get_robustness_preset(args.scene)
        perturbation = sample_robustness_perturbations(scene=args.scene, episodes=1, seed=args.seed, preset=preset)[0]
        sampled_perturbation_or_null = perturbation.to_dict()

    scene_path, scene_config = scene_for_rollout(scene_spec.config_path, perturbation)
    validate_canonical_eye_in_hand_camera_config(scene_config)
    controller_entry, controller_profile, _ = load_track_a_controller_runtime(
        args.controller_id,
        controllers_yaml=args.controllers_yaml,
    )

    runtime_cleanup_path = scene_path if scene_path.name.startswith("runtime_") else None
    try:
        model = load_model(scene_path)
    finally:
        if runtime_cleanup_path is None:
            pass
        else:
            cleanup_runtime_scene(scene_path)

    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)
    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    hole_center = hole_center_position(data, task_ids)

    initial_pose = _load_initial_pose(scene_config, args.initial_camera_pose)
    pose_state = CameraPoseState(
        attachment_parent=initial_pose.attachment_parent,
        mount_type=initial_pose.mount_type,
        local_position=np.asarray(initial_pose.local_position, dtype=np.float64).copy(),
        local_yaw_pitch_roll=np.asarray(initial_pose.local_yaw_pitch_roll, dtype=np.float64).copy(),
        base_rotation=np.asarray(initial_pose.base_rotation, dtype=np.float64).copy(),
        fovy=float(initial_pose.fovy),
    )
    anchor_position = np.asarray(pose_state.local_position, dtype=np.float64).copy()
    anchor_rotation = np.asarray(pose_state.base_rotation, dtype=np.float64).copy()
    anchor_fovy = float(pose_state.fovy)

    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera_name)
    if camera_id < 0:
        raise ValueError(f"Unknown camera {args.camera_name!r}.")
    hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    if hand_body_id < 0:
        raise ValueError("Could not resolve Panda hand body.")

    run_dir = _unique_run_dir(args.output_root / args.scene, prefix=f"{args.perturbation_mode}_seed{args.seed}")
    run_metadata = {
        "scene": args.scene,
        "controller_id": args.controller_id,
        "controller_profile": controller_profile,
        "seed": int(args.seed),
        "perturbation_mode": args.perturbation_mode,
        "sampled_perturbation_or_null": sampled_perturbation_or_null,
        "scene_config_path_used": str(scene_spec.config_path),
        "initial_camera_pose": str(args.initial_camera_pose) if args.initial_camera_pose is not None else None,
        "output_root": str(run_dir),
        "camera_name": args.camera_name,
        "camera_attachment_parent": "hand",
    }
    _write_json(run_dir / "session_metadata.json", run_metadata)
    print(json.dumps(run_metadata, indent=2, sort_keys=True), flush=True)

    _apply_pose_to_model(model, data, camera_id=camera_id, pose_state=pose_state)
    raw_renderer = MujocoRgbRenderer(
        model,
        camera_name=args.camera_name,
        width=args.image_width,
        height=args.image_height,
        renderer_mode="native",
    )
    tuner_window = _CameraTunerWindow(
        python_path=DEFAULT_VIEWER_PYTHON,
        script_path=LIVE_CAMERA_TUNER_WINDOW_SCRIPT,
        title=f"eye_in_hand_rgb::{args.scene}",
        initial_fovy_deg=anchor_fovy,
    )

    passive_viewer = None
    if not args.no_third_person:
        passive_viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True)
        passive_viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        passive_viewer.cam.lookat[:] = np.asarray(hole_center, dtype=float)
        passive_viewer.cam.distance = 0.95
        passive_viewer.cam.azimuth = 135.0
        passive_viewer.cam.elevation = -30.0
        passive_viewer.cam.fixedcamid = -1
        passive_viewer.cam.trackbodyid = -1
        passive_viewer.sync()

    _print_help()
    print(
        f"Using hand-mounted policy camera. attachment_parent={pose_state.attachment_parent} mount_type={pose_state.mount_type}",
        flush=True,
    )
    print(f"Renderer mode: {raw_renderer.mode}. Use the control panel window to adjust the camera.", flush=True)
    print("[state] static arm mode: no controller stepping; move the arm manually with the MuJoCo right sidebar.", flush=True)

    latest_raw_frame = raw_renderer.render(data)
    debug_overlay = False
    loops = 0
    saved_once = False
    print_every = max(int(args.print_every), 1)
    done = False

    def _print_pose(prefix: str) -> None:
        world_pos, world_forward, world_up = _current_world_pose(model, data, camera_id=camera_id)
        payload = pose_state.to_pose_dict(
            scene=args.scene,
            controller_id=args.controller_id,
            seed=args.seed,
            perturbation_mode=args.perturbation_mode,
            sampled_perturbation_or_null=sampled_perturbation_or_null,
            world_position=world_pos,
            world_forward=world_forward,
            world_up=world_up,
        )
        print(f"{prefix} {json.dumps(_json_ready(payload), sort_keys=True)}", flush=True)

    def _apply_current_control_state(control_state: dict[str, Any]) -> None:
        nonlocal debug_overlay
        debug_overlay = bool(control_state.get("debug_overlay", False))
        _apply_control_state(
            pose_state,
            anchor_position=anchor_position,
            anchor_rotation=anchor_rotation,
            anchor_fovy=anchor_fovy,
            control_state=control_state,
        )
        _apply_pose_to_model(model, data, camera_id=camera_id, pose_state=pose_state)
        print(
            f"[pose] pos={np.array2string(pose_state.local_position, precision=4, suppress_small=True)} "
            f"ypr={np.array2string(pose_state.local_yaw_pitch_roll, precision=4, suppress_small=True)} "
            f"fovy={pose_state.fovy:.2f} debug_overlay={'on' if debug_overlay else 'off'}",
            flush=True,
        )

    def _save_current_pose() -> None:
        nonlocal saved_once
        _save_selected_pose(
            run_dir=run_dir,
            pose_state=pose_state,
            model=model,
            data=data,
            camera_id=camera_id,
            latest_raw_frame=latest_raw_frame,
            scene=args.scene,
            controller_id=args.controller_id,
            seed=args.seed,
            perturbation_mode=args.perturbation_mode,
            sampled_perturbation_or_null=sampled_perturbation_or_null,
        )
        saved_once = True

    # Emit one initial update so the model matches the loaded anchor pose.
    _apply_current_control_state(
        {
            "dx_mm": 200,
            "dy_mm": 200,
            "dz_mm": 200,
            "yaw_deg": 0.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "fovy_deg": anchor_fovy,
            "debug_overlay": False,
        }
    )

    try:
        while True:
            if tuner_window._proc.poll() is not None:
                print("[stop] camera tuner window closed", flush=True)
                break
            if passive_viewer is not None and not passive_viewer.is_running():
                print("[stop] third_person viewer closed", flush=True)
                break

            control_state = tuner_window.poll_state()
            if control_state is not None:
                _apply_current_control_state(control_state)

            event = tuner_window.poll_event()
            while event is not None:
                if event == "save":
                    _save_current_pose()
                elif event == "reset":
                    _apply_current_control_state(
                        {
                            "dx_mm": 200,
                            "dy_mm": 200,
                            "dz_mm": 200,
                            "yaw_deg": 0.0,
                            "pitch_deg": 0.0,
                            "roll_deg": 0.0,
                            "fovy_deg": anchor_fovy,
                            "debug_overlay": False,
                        }
                    )
                elif event == "quit":
                    done = True
                    break
                event = tuner_window.poll_event()
            if done:
                break

            mujoco.mj_forward(model, data)
            if passive_viewer is not None:
                passive_viewer.sync()

            latest_raw_frame = raw_renderer.render(data)
            latest_display_frame = (
                _overlay_debug(
                    latest_raw_frame,
                    model=model,
                    data=data,
                    camera_name=args.camera_name,
                    width=args.image_width,
                    height=args.image_height,
                    pose_state=pose_state,
                )
                if debug_overlay
                else latest_raw_frame
            )
            tuner_window.send(latest_display_frame)

            if loops % print_every == 0:
                _print_pose("[pose]")
            loops += 1
            time.sleep(0.03)
    finally:
        try:
            raw_renderer.close()
        except Exception:
            pass
        try:
            tuner_window.close()
        except Exception:
            pass
        if passive_viewer is not None:
            try:
                passive_viewer.close()
            except Exception:
                pass
        if runtime_cleanup_path is not None:
            try:
                cleanup_runtime_scene(runtime_cleanup_path)
            except Exception:
                pass

    _print_pose("[final]")
    if not saved_once:
        print("[note] no pose was saved; click the Save pose button in the control panel to persist the current camera pose.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
