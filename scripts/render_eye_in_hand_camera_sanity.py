from __future__ import annotations

import argparse
import json
import struct
import zlib
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.contact.state import ContactQuery, extract_contact_state  # noqa: E402
from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains, task_space_impedance_torque  # noqa: E402
from stiffness_copilot_mujoco.franka_viewer import load_model  # noqa: E402
from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    generate_open_loop_trajectory,
)
from stiffness_copilot_mujoco.metrics.task_metrics import geometry_from_config, hole_center_position  # noqa: E402
from stiffness_copilot_mujoco.learning.task_state import peg_hole_task_state  # noqa: E402
from stiffness_copilot_mujoco.panda_control import arm_qpos, panda_arm_ids, set_arm_torque_ctrl  # noqa: E402
from stiffness_copilot_mujoco.pose_math import site_rotation  # noqa: E402
from stiffness_copilot_mujoco.robustness import get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollout_observation import collect_step, reset_from_config  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig, cleanup_runtime_scene, scene_for_rollout, target_rotation_with_peg_tilt  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec  # noqa: E402
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import DEFAULT_EYE_IN_HAND_CAMERA_NAME, canonical_eye_in_hand_camera_pose, validate_canonical_eye_in_hand_camera_config  # noqa: E402
from stiffness_copilot_mujoco.vision.rendering import MujocoRgbRenderer  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_vision_eye_in_hand_camera_sanity"


def _write_png(path: Path, image: np.ndarray) -> None:
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(f"PNG writer expects [H, W, 3/4], got {array.shape}.")

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    height, width, channels = array.shape
    color_type = 2 if channels == 3 else 6
    header = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
    raw_rows = b"".join(b"\x00" + array[row].tobytes() for row in range(height))
    idat = chunk(b"IDAT", zlib.compress(raw_rows, level=9))
    iend = chunk(b"IEND", b"")
    path.write_bytes(header + ihdr + idat + iend)


def _contact_sheet(frames: list[np.ndarray], *, columns: int = 2) -> np.ndarray:
    if not frames:
        raise ValueError("No frames were provided.")
    width = int(frames[0].shape[1])
    height = int(frames[0].shape[0])
    rows = int(np.ceil(len(frames) / columns))
    sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    sheet[:] = 20
    for idx, image in enumerate(frames):
        row = idx // columns
        col = idx % columns
        sheet[row * height : (row + 1) * height, col * width : (col + 1) * width] = image
    return sheet


def _simulate_frames(
    *,
    scene: str,
    camera_name: str,
    width: int,
    height: int,
    seed: int,
    max_steps: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    spec = get_scene_spec(scene)
    gain_config = ROOT / "configs" / "controllers" / "fixed_impedance.yaml"
    base_config = RolloutConfig(config_path=spec.config_path, gain_config_path=gain_config)
    _, gains = load_task_space_impedance_gains(gain_config, spec.base_profile)
    preset = get_robustness_preset(scene)
    perturbation = sample_robustness_perturbations(scene=scene, episodes=1, seed=seed, preset=preset)[0]
    plan_rng = np.random.default_rng(seed)
    plan = generate_open_loop_trajectory(
        family="direct_insertion",
        rng=plan_rng,
        perturbation=perturbation,
        base_config=base_config,
    )
    scene_path, scene_config = scene_for_rollout(spec.config_path, perturbation)
    try:
        model = load_model(scene_path)
    finally:
        cleanup_runtime_scene(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config)
    validate_canonical_eye_in_hand_camera_config(scene_config, camera_name=camera_name)
    geometry = geometry_from_config(scene_config)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    arm_ids = panda_arm_ids(model)
    nullspace_target_qpos = arm_qpos(data, arm_ids)
    hole_center = hole_center_position(data, task_ids)
    target_rotation = target_rotation_with_peg_tilt(site_rotation(data, model.site(base_config.site_name).id), perturbation)

    selected: list[dict[str, object]] = []
    first_contact = None
    deep_insertion = None
    hold_frame = None
    with MujocoRgbRenderer(model, camera_name=camera_name, width=width, height=height) as renderer:
        step_limit = plan.total_steps + 1 if max_steps is None else min(plan.total_steps + 1, max_steps)
        for step in range(step_limit):
            target_position = hole_center + plan.target_offsets[step]
            command = task_space_impedance_torque(
                model,
                data,
                site_name=base_config.site_name,
                target_position=target_position,
                target_rotation=target_rotation,
                arm_ids=arm_ids,
                gains=gains,
                position_stiffness_matrix=np.diag(gains.position_stiffness),
                nullspace_target_qpos=nullspace_target_qpos,
                clip_to_ctrlrange=False,
            )
            torque = command.torque
            obs, u_ref, _ = collect_step(
                model,
                data,
                arm_ids=arm_ids,
                task_ids=task_ids,
                target_position=target_position,
                target_rotation=target_rotation,
                phase_id=int(plan.phase_ids[step]),
            )
            contact_query = ContactQuery(model=model, data=data, task_ids=task_ids)
            contact = extract_contact_state(contact_query)
            frame = renderer.render(data)
            task_state = peg_hole_task_state(
                data,
                task_ids,
                hole_clearance_delta=float(perturbation.clearance_delta),
            )
            depth = float(task_state[2])
            if step == 0:
                selected.append(
                    {
                        "label": "approach",
                        "step": step,
                        "phase_id": int(plan.phase_ids[step]),
                        "contact": bool(contact.in_contact),
                        "depth": depth,
                        "frame": frame,
                    }
                )
            if first_contact is None and contact.in_contact:
                first_contact = {
                    "label": "contact",
                    "step": step,
                    "phase_id": int(plan.phase_ids[step]),
                    "contact": True,
                    "depth": depth,
                    "frame": frame,
                }
            if deep_insertion is None and depth >= 0.018:
                deep_insertion = {
                    "label": "deep_insertion",
                    "step": step,
                    "phase_id": int(plan.phase_ids[step]),
                    "contact": bool(contact.in_contact),
                    "depth": depth,
                    "frame": frame,
                }
            if step == step_limit - 1:
                hold_frame = {
                    "label": "hold",
                    "step": step,
                    "phase_id": int(plan.phase_ids[step]),
                    "contact": bool(contact.in_contact),
                    "depth": depth,
                    "frame": frame,
                }
            if step < plan.total_steps:
                set_arm_torque_ctrl(model, data, arm_ids, torque)
                mujoco.mj_step(model, data)

    if first_contact is not None:
        selected.append(first_contact)
    if deep_insertion is not None:
        selected.append(deep_insertion)
    if hold_frame is not None:
        selected.append(hold_frame)
    canonical_pose = canonical_eye_in_hand_camera_pose(camera_name)
    return selected, {
        "scene": scene,
        "camera_name": camera_name,
        "camera_body": "hand",
        "image_width": width,
        "image_height": height,
        "eye_in_hand_camera_pose_version": canonical_pose["pose_version"],
        "eye_in_hand_camera_canonical": bool(canonical_pose["canonical"]),
        "eye_in_hand_camera_name": canonical_pose["camera_name"],
        "eye_in_hand_camera_attachment_parent": canonical_pose["attachment_parent"],
        "eye_in_hand_camera_mount_type": canonical_pose["mount_type"],
        "camera_pose": canonical_pose,
        "trajectory_family": "direct_insertion",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render and sanity-check the eye-in-hand camera.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scene", type=str, default="circle")
    parser.add_argument("--camera-name", type=str, default=DEFAULT_EYE_IN_HAND_CAMERA_NAME)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    args.output_root.mkdir(parents=True, exist_ok=True)
    frames, pose_summary = _simulate_frames(
        scene=args.scene,
        camera_name=args.camera_name,
        width=args.image_width,
        height=args.image_height,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    contact_sheet = _contact_sheet([frame["frame"] for frame in frames], columns=2)
    contact_sheet_path = args.output_root / "camera_sanity_contact_sheet.png"
    _write_png(contact_sheet_path, contact_sheet)
    for frame in frames:
        _write_png(args.output_root / f"{frame['label']}.png", frame["frame"])
    pose_path = args.output_root / "camera_pose_summary.json"
    pose_path.write_text(json.dumps(pose_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path = args.output_root / "camera_sanity_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# Eye-in-Hand Camera Sanity",
                "",
                f"- Camera name: `{args.camera_name}`",
                "- Attached body: `hand`",
                f"- Resolution: `{args.image_width}x{args.image_height}`",
                "- Status: pending manual visibility review",
                "",
                "Review the contact sheet and confirm whether the peg tip, hole rim, insertion/contact region, and phase progression are visible.",
                "",
                "Frames:",
            ]
            + [
                f"- {frame['label']}: step={frame['step']} phase={frame['phase_id']} contact={frame['contact']} depth={frame['depth']:.6f}"
                for frame in frames
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote: {pose_path}")
    print(f"wrote: {contact_sheet_path}")
    print(f"wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
