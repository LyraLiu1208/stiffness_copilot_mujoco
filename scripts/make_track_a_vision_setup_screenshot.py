#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.episodes.episode_spec import load_episode_specs_jsonl  # noqa: E402
from stiffness_copilot_mujoco.franka_viewer import load_model  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import geometry_from_config, hole_center_position  # noqa: E402
from stiffness_copilot_mujoco.metrics.task_metrics import load_scene_config  # noqa: E402
from stiffness_copilot_mujoco.rollout_observation import reset_from_config  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import perturbation_from_episode_spec, scene_for_rollout  # noqa: E402
from stiffness_copilot_mujoco.rollouts.vision_residual_bc import load_image_only_residual_bc_policy  # noqa: E402
from stiffness_copilot_mujoco.sim.ids import peg_hole_ids  # noqa: E402
from stiffness_copilot_mujoco.sim.scene import ROOT as PROJECT_ROOT, eye_in_hand_camera_pose_from_config  # noqa: E402
from stiffness_copilot_mujoco.vision.rendering import MujocoRgbRenderer  # noqa: E402


DEFAULT_POLICY = (
    PROJECT_ROOT
    / "artifacts"
    / "circle_dino_v3_feasibility_thread3_formal_20260623"
    / "models"
    / "frozen_dinov3_light_aug_residual.npz"
)
DEFAULT_EPISODE_SPECS = (
    PROJECT_ROOT
    / "artifacts"
    / "circle_dino_v3_feasibility_thread2_20260623"
    / "smoke_collection"
    / "circle_calibrated_v1_open_loop_5ep_seed9903_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
    / "frozen_paired_episode_specs.jsonl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "track_a_vision_setup_screenshot"
DEFAULT_SCENE_CONFIG = PROJECT_ROOT / "configs" / "scenes" / "residual_bc" / "circle.yaml"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    try:
        import matplotlib.font_manager as fm

        candidates.append(fm.findfont("DejaVu Sans"))
    except Exception:
        pass
    candidates.extend(
        [
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _rounded_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], *, fill, outline, radius: int = 24, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _fit_copy(image: Image.Image, *, width: int | None = None, height: int | None = None) -> Image.Image:
    src_w, src_h = image.size
    if width is None and height is None:
        return image.copy()
    if width is None:
        scale = height / src_h
    elif height is None:
        scale = width / src_w
    else:
        scale = min(width / src_w, height / src_h)
    new_size = (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _save_image(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def _save_raw_metadata(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _json_ready(value: object) -> object:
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


def _normalized(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize a near-zero vector.")
    return value / norm


def _camera_xyaxes(*, forward: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward_vec = _normalized(forward)
    up_vec = _normalized(up)
    right_vec = np.cross(forward_vec, up_vec)
    right_norm = float(np.linalg.norm(right_vec))
    if right_norm <= 1e-12:
        raise ValueError("Camera forward and up vectors must not be collinear.")
    right_vec /= right_norm
    true_up_vec = np.cross(right_vec, forward_vec)
    true_up_vec /= max(float(np.linalg.norm(true_up_vec)), 1e-12)
    return right_vec, true_up_vec


def _overview_camera_xml(*, name: str, pos: np.ndarray, lookat: np.ndarray, up: np.ndarray, fovy: float) -> str:
    forward = np.asarray(lookat, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    xaxis, yaxis = _camera_xyaxes(forward=forward, up=up)
    return (
        f'<camera name="{name}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
        f'xyaxes="{xaxis[0]:.6f} {xaxis[1]:.6f} {xaxis[2]:.6f} {yaxis[0]:.6f} {yaxis[1]:.6f} {yaxis[2]:.6f}" '
        f'fovy="{fovy:.1f}"/>'
    )


def _inject_overview_camera(scene_path: Path, camera_xml: str) -> None:
    text = scene_path.read_text(encoding="utf-8")
    if camera_xml in text:
        return
    marker = "  <worldbody>\n"
    if marker not in text:
        raise RuntimeError("Could not find <worldbody> in generated scene XML.")
    text = text.replace(marker, f"{marker}    {camera_xml}\n", 1)
    scene_path.write_text(text, encoding="utf-8")


def _project_points(
    points_world: np.ndarray,
    *,
    camera_pos: np.ndarray,
    camera_mat: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    points_world = np.asarray(points_world, dtype=np.float64)
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    camera_mat = np.asarray(camera_mat, dtype=np.float64).reshape(3, 3)
    points_cam = (points_world - camera_pos[None, :]) @ camera_mat
    depth = points_cam[:, 2]
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    x = width * 0.5 + f * (points_cam[:, 0] / np.maximum(depth, 1e-6))
    y = height * 0.5 - f * (points_cam[:, 1] / np.maximum(depth, 1e-6))
    return np.stack([x, y], axis=1), depth


def _points_in_polygon(xs: np.ndarray, ys: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = np.zeros_like(xs, dtype=bool)
    x0, y0 = polygon[-1]
    for x1, y1 in polygon:
        cond = ((y1 > ys) != (y0 > ys)) & ((xs < (x0 - x1) * (ys - y1) / np.maximum(y0 - y1, 1e-12) + x1))
        inside ^= cond
        x0, y0 = x1, y1
    return inside


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] <= 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if hull.size else pts[:1]


def _fill_polygon(
    image: np.ndarray,
    polygon: np.ndarray,
    *,
    color: np.ndarray,
    alpha: float,
) -> None:
    h, w, _ = image.shape
    if polygon.shape[0] < 3:
        return
    xs = polygon[:, 0]
    ys = polygon[:, 1]
    min_x = max(int(np.floor(xs.min())), 0)
    max_x = min(int(np.ceil(xs.max())), w - 1)
    min_y = max(int(np.floor(ys.min())), 0)
    max_y = min(int(np.ceil(ys.max())), h - 1)
    if min_x > max_x or min_y > max_y:
        return
    grid_x, grid_y = np.meshgrid(
        np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5,
        np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5,
    )
    inside = _points_in_polygon(grid_x, grid_y, polygon)
    if not np.any(inside):
        return
    region = image[min_y : max_y + 1, min_x : max_x + 1]
    region[inside] = (1.0 - alpha) * region[inside] + alpha * color


def _draw_circle(
    image: np.ndarray,
    *,
    center: tuple[float, float],
    radius: float,
    color: np.ndarray,
) -> None:
    h, w, _ = image.shape
    cx, cy = center
    min_x = max(int(np.floor(cx - radius)), 0)
    max_x = min(int(np.ceil(cx + radius)), w - 1)
    min_y = max(int(np.floor(cy - radius)), 0)
    max_y = min(int(np.ceil(cy + radius)), h - 1)
    if min_x > max_x or min_y > max_y:
        return
    xs, ys = np.meshgrid(
        np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5,
        np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5,
    )
    mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius**2
    if not np.any(mask):
        return
    region = image[min_y : max_y + 1, min_x : max_x + 1]
    region[mask] = color


def _render_overview_software_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    width: int,
    height: int,
    camera_pos: np.ndarray,
    camera_lookat: np.ndarray,
    up: np.ndarray,
    fovy_deg: float,
) -> np.ndarray:
    top = np.array([178.0, 198.0, 218.0], dtype=np.float32)
    bottom = np.array([40.0, 42.0, 48.0], dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    image = np.broadcast_to((1.0 - ys) * top[None, None, :] + ys * bottom[None, None, :], (height, width, 3)).copy()

    forward = _normalized(np.asarray(camera_lookat, dtype=np.float64) - np.asarray(camera_pos, dtype=np.float64))
    right, true_up = _camera_xyaxes(forward=forward, up=up)
    camera_mat = np.column_stack([right, true_up, forward])
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    fovy = float(fovy_deg)

    drawables: list[tuple[float, np.ndarray, np.ndarray]] = []
    for geom_id in range(model.ngeom):
        rgba = np.array(model.geom_rgba[geom_id, :4], dtype=np.float64)
        if rgba[3] <= 0.01:
            continue
        geom_type = int(model.geom_type[geom_id])
        size = np.array(model.geom_size[geom_id], dtype=np.float64)
        geom_pos = np.array(data.geom_xpos[geom_id], dtype=np.float64)
        geom_mat = np.array(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            corners = np.array(
                [
                    [sx, sy, sz]
                    for sx in (-size[0], size[0])
                    for sy in (-size[1], size[1])
                    for sz in (-size[2], size[2])
                ],
                dtype=np.float64,
            )
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            height_ = size[1]
            radius = size[0]
            theta = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
            ring = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
            top_ring = np.column_stack([ring, np.full(len(ring), height_)])
            bottom_ring = np.column_stack([ring, np.full(len(ring), -height_)])
            corners = np.concatenate([top_ring, bottom_ring], axis=0)
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            radius = size[0]
            theta = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)
            corners = np.stack([radius * np.cos(theta), radius * np.sin(theta), np.zeros_like(theta)], axis=1)
        else:
            if np.all(size > 0.0):
                corners = np.array(
                    [
                        [sx, sy, sz]
                        for sx in (-size[0], size[0])
                        for sy in (-size[1], size[1])
                        for sz in (-size[2], size[2])
                    ],
                    dtype=np.float64,
                )
            else:
                continue
        world_points = corners @ geom_mat.T + geom_pos[None, :]
        screen, depth = _project_points(
            world_points,
            camera_pos=camera_pos,
            camera_mat=camera_mat,
            width=width,
            height=height,
            fovy_deg=fovy,
        )
        if not np.any(depth > 1e-6):
            continue
        visible = np.isfinite(screen).all(axis=1)
        if not np.any(visible):
            continue
        hull = _convex_hull_2d(screen[visible])
        if hull.shape[0] >= 3:
            drawables.append((float(np.mean(depth)), hull, rgba))

    drawables.sort(key=lambda item: item[0], reverse=True)
    for _depth, polygon, rgba in drawables:
        color = np.clip(np.asarray(rgba[:3], dtype=np.float32) * 255.0, 0.0, 255.0)
        alpha = max(0.20, min(float(rgba[3]), 0.85))
        _fill_polygon(image, polygon, color=color, alpha=alpha)

    for site_name, color, radius in (
        ("peg_tip", np.array([235.0, 80.0, 50.0], dtype=np.float32), 3.5),
        ("hole_center", np.array([40.0, 190.0, 200.0], dtype=np.float32), 3.5),
    ):
        try:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        except Exception:
            continue
        if site_id < 0:
            continue
        site_pos = np.array(data.site_xpos[site_id], dtype=np.float64)
        screen, depth = _project_points(
            site_pos[None, :],
            camera_pos=camera_pos,
            camera_mat=camera_mat,
            width=width,
            height=height,
            fovy_deg=fovy,
        )
        if depth[0] > 1e-6 and np.isfinite(screen).all():
            _draw_circle(image, center=(float(screen[0, 0]), float(screen[0, 1])), radius=radius, color=color)

    return np.clip(image, 0.0, 255.0).astype(np.uint8)


def _compose_figure(
    *,
    third_person: Path,
    eye_in_hand: Path,
    output_path: Path,
    title: str,
    pose_text: list[str],
) -> None:
    main = Image.open(third_person).convert("RGB")
    eye = Image.open(eye_in_hand).convert("RGB")

    canvas = Image.new("RGB", (2000, 1140), (14, 23, 42))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(42)
    header_font = _font(28)
    body_font = _font(24)
    mono_font = _font(22)

    draw.text((40, 28), title, font=title_font, fill=(248, 250, 252))
    draw.text((40, 82), "Task setup overview for the current Track A vision DINOv3 small line.", font=body_font, fill=(203, 213, 225))

    main_box = (40, 130, 1440, 1040)
    eye_box = (1490, 130, 1960, 500)
    pose_box = (1490, 540, 1960, 1040)

    main_fit = _fit_copy(main, width=main_box[2] - main_box[0], height=main_box[3] - main_box[1])
    eye_fit = _fit_copy(eye, width=eye_box[2] - eye_box[0] - 24, height=eye_box[3] - eye_box[1] - 72)

    main_pos = (main_box[0] + (main_box[2] - main_box[0] - main_fit.width) // 2, main_box[1] + (main_box[3] - main_box[1] - main_fit.height) // 2)
    eye_pos = (eye_box[0] + (eye_box[2] - eye_box[0] - eye_fit.width) // 2, eye_box[1] + 52)

    _rounded_box(draw, main_box, fill=(22, 32, 51), outline=(71, 85, 105), radius=28, width=3)
    _rounded_box(draw, eye_box, fill=(22, 32, 51), outline=(45, 212, 191), radius=28, width=3)
    _rounded_box(draw, pose_box, fill=(22, 32, 51), outline=(96, 165, 250), radius=28, width=3)

    canvas.paste(main_fit, main_pos)
    canvas.paste(eye_fit, eye_pos)

    draw.text((eye_box[0] + 22, eye_box[1] + 18), "Eye-in-hand camera view", font=header_font, fill=(94, 234, 212))
    draw.text((pose_box[0] + 22, pose_box[1] + 18), "Camera pose", font=header_font, fill=(147, 197, 253))

    # Small camera-frame sketch to make the pose panel visually explicit.
    frame_origin = (pose_box[0] + 80, pose_box[1] + 130)
    axis_colors = {
        "x": (248, 113, 113),
        "y": (74, 222, 128),
        "z": (96, 165, 250),
    }
    axis_vectors = {
        "x": (90, 0),
        "y": (40, -70),
        "z": (-45, 55),
    }
    draw.ellipse((frame_origin[0] - 7, frame_origin[1] - 7, frame_origin[0] + 7, frame_origin[1] + 7), fill=(226, 232, 240))
    for axis_name, vec in axis_vectors.items():
        tip = (frame_origin[0] + vec[0], frame_origin[1] + vec[1])
        draw.line([frame_origin, tip], fill=axis_colors[axis_name], width=4)
        draw.polygon(
            [
                tip,
                (tip[0] - 8, tip[1] - 4),
                (tip[0] - 3, tip[1] + 8),
            ],
            fill=axis_colors[axis_name],
        )
    draw.text((pose_box[0] + 170, pose_box[1] + 92), "x", font=body_font, fill=axis_colors["x"])
    draw.text((pose_box[0] + 112, pose_box[1] + 28), "y", font=body_font, fill=axis_colors["y"])
    draw.text((pose_box[0] + 18, pose_box[1] + 178), "z", font=body_font, fill=axis_colors["z"])

    # Subtle legend labels inside the main frame.
    legend_font = _font(22)
    legend_fill = (15, 23, 42)
    legend_outline = (226, 232, 240)
    labels = [
        ("Franka arm", (main_pos[0] + 80, main_pos[1] + 70)),
        ("peg", (main_pos[0] + 460, main_pos[1] + 590)),
        ("hole", (main_pos[0] + 520, main_pos[1] + 700)),
    ]
    for label, anchor in labels:
        text_box = (int(anchor[0]), int(anchor[1]), int(anchor[0] + 170), int(anchor[1] + 42))
        _rounded_box(draw, text_box, fill=legend_fill, outline=legend_outline, radius=10, width=1)
        draw.text((text_box[0] + 10, text_box[1] + 8), label, font=legend_font, fill=(248, 250, 252))

    # Arrow-like guide from the main frame to the pose box.
    arrow_start = (1360, 520)
    arrow_mid = (1475, 520)
    draw.line([arrow_start, arrow_mid, (1490, 580)], fill=(96, 165, 250), width=5)
    draw.polygon([(1476, 520), (1460, 512), (1460, 528)], fill=(96, 165, 250))

    y = pose_box[1] + 72
    for line in pose_text:
        draw.text((pose_box[0] + 22, y), line, font=mono_font, fill=(226, 232, 240))
        y += 34

    footer = "Captured from a single episode reset, using the current DINOv3 small Track A camera contract."
    draw.text((40, 1080), footer, font=body_font, fill=(203, 213, 225))
    canvas.save(output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Track A vision episode and save a setup screenshot.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--episode-specs", type=Path, default=DEFAULT_EPISODE_SPECS)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--scene-config", type=Path, default=DEFAULT_SCENE_CONFIG)
    parser.add_argument("--policy-image-width", type=int, default=128)
    parser.add_argument("--policy-image-height", type=int, default=128)
    parser.add_argument("--third-person-width", type=int, default=640)
    parser.add_argument("--third-person-height", type=int, default=360)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy = load_image_only_residual_bc_policy(args.policy)
    policy_metadata = dict(policy.metadata)
    if str(policy_metadata.get("camera_name") or args.camera_name) != args.camera_name:
        raise ValueError(f"Policy camera mismatch: expected {policy_metadata.get('camera_name')!r}, got {args.camera_name!r}.")

    episode_specs = load_episode_specs_jsonl(args.episode_specs)
    if args.episode_index < 0 or args.episode_index >= len(episode_specs):
        raise IndexError(f"episode_index {args.episode_index} out of range for {len(episode_specs)} episode specs.")
    episode_spec = episode_specs[args.episode_index]
    scene_config = load_scene_config(args.scene_config)
    camera_local_position, camera_rotation, camera_fovy = eye_in_hand_camera_pose_from_config(scene_config, camera_name=args.camera_name)

    scene_path, scene_config_for_rollout = scene_for_rollout(args.scene_config, perturbation_from_episode_spec(episode_spec))
    geometry = geometry_from_config(scene_config_for_rollout)
    camera_name_overview = "overview_cam"
    hole_center_for_camera = np.asarray(scene_config_for_rollout["hole"]["pos"], dtype=float)
    if scene_config_for_rollout["hole"].get("shape", "regular") == "regular":
        hole_center_for_camera = np.asarray(scene_config_for_rollout["hole"]["pos"], dtype=float)
    _inject_overview_camera(
        scene_path,
        _overview_camera_xml(
            name=camera_name_overview,
            pos=hole_center_for_camera + np.asarray([1.05, -0.78, 0.92], dtype=float),
            lookat=hole_center_for_camera + np.asarray([0.0, 0.0, 0.08], dtype=float),
            up=np.asarray([0.0, 0.0, 1.0], dtype=float),
            fovy=45.0,
        ),
    )
    model = load_model(scene_path)
    data = mujoco.MjData(model)
    reset_from_config(model, data, scene_config_for_rollout)
    task_ids = peg_hole_ids(model, segments=geometry.segments)
    hole_center = hole_center_position(data, task_ids)
    overview_camera_pos = hole_center + np.asarray([1.05, -0.78, 0.92], dtype=float)
    overview_camera_lookat = hole_center + np.asarray([0.0, 0.0, 0.08], dtype=float)
    eye_renderer = None
    raw_eye_path = args.output_dir / "raw_eye_in_hand.png"
    raw_third_path = args.output_dir / "raw_third_person.png"
    pose_json_path = args.output_dir / "camera_pose.json"

    try:
        if eye_renderer is None:
            eye_renderer = MujocoRgbRenderer(
                model,
                camera_name=args.camera_name,
                width=args.policy_image_width,
                height=args.policy_image_height,
                renderer_mode="legacy_debug_only",
            )
        eye_frame = np.asarray(eye_renderer.render(data), dtype=np.uint8)
        overview_frame = _render_overview_software_frame(
            model,
            data,
            width=args.third_person_width,
            height=args.third_person_height,
            camera_pos=overview_camera_pos,
            camera_lookat=overview_camera_lookat,
            up=np.asarray([0.0, 0.0, 1.0], dtype=float),
            fovy_deg=45.0,
        )
        policy_raw, policy_bounded, position_stiffness, theta, theta_delta = policy.predict_image_only(eye_frame)
        _save_image(raw_eye_path, eye_frame)
        _save_image(raw_third_path, overview_frame)
        _save_raw_metadata(
            pose_json_path,
            {
                "camera_name": args.camera_name,
                "scene": episode_spec.scene,
                "episode_index": int(args.episode_index),
                "episode_spec_id": episode_spec.episode_spec_id,
                "policy_path": str(args.policy),
                "scene_config_path": str(args.scene_config),
                "camera_local_position": [float(v) for v in camera_local_position],
                "camera_forward": [float(v) for v in camera_rotation[:, 2]],
                "camera_up": [float(v) for v in camera_rotation[:, 1]],
                "camera_fovy": float(camera_fovy),
                "camera_pose_version": str(policy_metadata.get("eye_in_hand_camera_pose_version", "canonical_eye_in_hand_camera_v1")),
                "camera_attachment_parent": str(policy_metadata.get("eye_in_hand_camera_attachment_parent", "hand")),
                "camera_mount_type": str(policy_metadata.get("eye_in_hand_camera_mount_type", "hand_mounted_standoff")),
                "overview_camera_name": camera_name_overview,
                "overview_camera_position": [float(v) for v in overview_camera_pos],
                "overview_camera_lookat": [float(v) for v in overview_camera_lookat],
                "policy_residual_pred": float(np.asarray(policy_raw, dtype=float).reshape(-1)[0]),
                "policy_residual_after_bound": float(np.asarray(policy_bounded, dtype=float).reshape(-1)[0]),
                "policy_theta": [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)],
                "policy_theta_delta": [float(v) for v in np.asarray(theta_delta, dtype=float).reshape(-1)],
            },
        )
        summary = {
            "episode_id": int(episode_spec.episode_id),
            "episode_spec_id": episode_spec.episode_spec_id,
            "seed": int(episode_spec.seed),
            "policy_path": str(args.policy),
            "scene_config": str(args.scene_config),
            "raw_eye_in_hand": str(raw_eye_path),
            "raw_third_person": str(raw_third_path),
            "output_image": str(args.output_dir / "track_a_vision_setup_overview.png"),
            "camera_pose": json.loads(pose_json_path.read_text(encoding="utf-8")),
            "policy_output": {
                "residual_pred": float(np.asarray(policy_raw, dtype=float).reshape(-1)[0]),
                "residual_after_bound": float(np.asarray(policy_bounded, dtype=float).reshape(-1)[0]),
                "theta": [float(v) for v in np.asarray(theta, dtype=float).reshape(-1)],
            },
        }
        _compose_figure(
            third_person=raw_third_path,
            eye_in_hand=raw_eye_path,
            output_path=args.output_dir / "track_a_vision_setup_overview.png",
            title="Track A vision DINOv3 small setup",
            pose_text=[
                f"pose_version: {policy_metadata.get('eye_in_hand_camera_pose_version', 'canonical_eye_in_hand_camera_v1')}",
                f"attachment_parent: {policy_metadata.get('eye_in_hand_camera_attachment_parent', 'hand')}",
                f"mount_type: {policy_metadata.get('eye_in_hand_camera_mount_type', 'hand_mounted_standoff')}",
                f"camera_name: {args.camera_name}",
                f"pos = [{camera_local_position[0]:.3f}, {camera_local_position[1]:.3f}, {camera_local_position[2]:.3f}] m",
                f"forward = [{camera_rotation[0, 2]:.3f}, {camera_rotation[1, 2]:.3f}, {camera_rotation[2, 2]:.3f}]",
                f"up = [{camera_rotation[0, 1]:.3f}, {camera_rotation[1, 1]:.3f}, {camera_rotation[2, 1]:.3f}]",
                f"fovy = {camera_fovy:.1f} deg",
            ],
        )
    finally:
        if eye_renderer is not None:
            eye_renderer.close()
        try:
            if scene_path.is_file():
                scene_path.unlink()
        except OSError:
            pass
    if not raw_eye_path.is_file() or not raw_third_path.is_file():
        raise RuntimeError("Failed to capture raw frames.")

    _save_raw_metadata(
        args.output_dir / "run_summary.json",
        summary,
    )
    print(args.output_dir / "track_a_vision_setup_overview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
