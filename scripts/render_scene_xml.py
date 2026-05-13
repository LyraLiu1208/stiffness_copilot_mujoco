from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "scenes" / "panda_peg_in_hole_torque.yaml"
PANDA_XML = ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
GENERATED_DIR = ROOT / "models" / "generated"
GENERATED_PANDA_WITH_PEG = GENERATED_DIR / "panda_with_peg.xml"
GENERATED_PANDA_WITH_PEG_TORQUE = GENERATED_DIR / "panda_with_peg_torque.xml"


def fmt(values: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{value:g}" for value in values)


def wall_geoms(hole: dict[str, object]) -> str:
    segments = int(hole["segments"])
    radius = float(hole["wall_center_radius"])
    tangent_half_length = float(hole["wall_tangent_half_length"])
    radial_half_thickness = float(hole["wall_radial_half_thickness"])
    half_height = float(hole["wall_half_height"])
    z = half_height / 2.0

    lines = []
    for idx in range(segments):
        theta = 2.0 * math.pi * idx / segments
        x = radius * math.cos(theta)
        y = radius * math.sin(theta)
        tangent_angle = theta + math.pi / 2.0
        qw = math.cos(tangent_angle / 2.0)
        qz = math.sin(tangent_angle / 2.0)
        lines.append(
            "      "
            f'<geom name="hole_wall_{idx:02d}" type="box" '
            f'pos="{x:.5f} {y:.5f} {z:.5f}" '
            f'quat="{qw:.6f} 0 0 {qz:.6f}" '
            f'size="{tangent_half_length:g} {radial_half_thickness:g} {half_height:g}" '
            'material="hole_mat" class="task_collision"/>'
        )
    return "\n".join(lines)


def peg_body_xml(peg: dict[str, object]) -> str:
    attachment = str(peg.get("attachment", "free"))
    if attachment == "hand":
        raise ValueError("Hand-attached peg must be rendered inside the Panda hand body.")
    pos_key = "pos"
    peg_tip_z = -float(peg["half_height"])
    return f"""    <body name="peg" pos="{fmt(peg[pos_key])}">
      <freejoint name="peg_freejoint"/>
      <site name="peg_tip" pos="0 0 {peg_tip_z:g}" size="0.007" rgba="0.92 0.42 0.24 1"/>
      <geom name="peg_body" type="cylinder" size="{peg["radius"]:g} {peg["half_height"]:g}" material="peg_mat" mass="{peg["mass"]:g}" class="task_collision"/>
    </body>"""


def peg_equality_xml(peg: dict[str, object]) -> str:
    attachment = str(peg.get("attachment", "free"))
    if attachment == "free":
        return ""
    if attachment != "hand":
        raise ValueError(f"Unsupported peg.attachment {attachment!r}. Use 'free' or 'hand'.")
    return ""


def hand_peg_body_xml(peg: dict[str, object]) -> str:
    peg_tip_z = float(peg["half_height"])
    return f"""                      <body name="peg" pos="{fmt(peg["hand_local_pos"])}">
                        <inertial mass="{peg["mass"]:g}" pos="0 0 0" diaginertia="0.00004 0.00004 0.00002"/>
                        <site name="peg_tip" pos="0 0 {peg_tip_z:g}" size="0.007" rgba="0.92 0.42 0.24 1"/>
                        <geom name="peg_body" type="cylinder" size="{peg["radius"]:g} {peg["half_height"]:g}" material="peg_mat"
                          condim="4" friction="0.9 0.02 0.002" solref="0.004 1" solimp="0.95 0.99 0.001"/>
                      </body>"""


def _convert_arm_actuators_to_torque(xml: str) -> str:
    root = ET.fromstring(xml)
    actuator = root.find("actuator")
    if actuator is None:
        raise RuntimeError("Could not find Panda actuator block.")

    torque_limits = {
        "actuator1": "-87 87",
        "actuator2": "-87 87",
        "actuator3": "-87 87",
        "actuator4": "-87 87",
        "actuator5": "-12 12",
        "actuator6": "-12 12",
        "actuator7": "-12 12",
    }
    for idx, child in enumerate(list(actuator)):
        name = child.get("name")
        if name not in torque_limits:
            continue
        motor = ET.Element(
            "motor",
            {
                "name": name,
                "joint": f"joint{name.removeprefix('actuator')}",
                "ctrlrange": torque_limits[name],
                "forcerange": torque_limits[name],
            },
        )
        actuator[idx] = motor

    keyframe = root.find("keyframe")
    if keyframe is not None:
        for key in keyframe.findall("key"):
            ctrl = key.get("ctrl")
            if ctrl is None:
                continue
            values = ctrl.split()
            if len(values) >= 7:
                values[:7] = ["0"] * 7
                key.set("ctrl", " ".join(values))

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def render_panda_with_attached_peg(peg: dict[str, object], *, actuator_mode: str = "position") -> Path:
    panda_xml = PANDA_XML.read_text(encoding="utf-8")
    panda_xml = panda_xml.replace('meshdir="assets"', 'meshdir="../../third_party/mujoco_menagerie/franka_emika_panda/assets"', 1)
    insertion_marker = '                      <body name="left_finger" pos="0 0 0.0584">'
    if insertion_marker not in panda_xml:
        raise RuntimeError("Could not find Panda hand insertion point in Menagerie panda.xml.")
    patched = panda_xml.replace(insertion_marker, f"{hand_peg_body_xml(peg)}\n{insertion_marker}", 1)
    if actuator_mode == "position":
        output_path = GENERATED_PANDA_WITH_PEG
    elif actuator_mode == "torque":
        output_path = GENERATED_PANDA_WITH_PEG_TORQUE
        patched = _convert_arm_actuators_to_torque(patched)
    else:
        raise ValueError(f"Unsupported scene.actuator_mode {actuator_mode!r}. Use 'position' or 'torque'.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(patched, encoding="utf-8")
    return output_path


def render(config: dict[str, object]) -> str:
    scene = config["scene"]
    robot = scene.get("robot", "panda")
    if robot != "panda":
        raise ValueError(f"Unsupported scene.robot {robot!r}. Current scene generator supports 'panda'.")
    actuator_mode = str(scene.get("actuator_mode", "position"))
    visual = config["visual"]
    table = config["table"]
    peg = config["peg"]
    hole = config["hole"]
    hole_site_z = float(hole["wall_half_height"])
    hole_target_z = float(hole["target_half_height"]) / 2.0
    peg_attachment = str(peg.get("attachment", "free"))
    robot_include = "panda.xml"
    if peg_attachment == "hand":
        robot_path = render_panda_with_attached_peg(peg, actuator_mode=actuator_mode)
        robot_include = f"../generated/{robot_path.name}"

    return f"""<mujoco model="{scene["name"]}">
  <include file="{robot_include}"/>

  <statistic center="{fmt(visual["statistic_center"])}" extent="{visual["statistic_extent"]:g}"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.15 0.18 0.22 1"/>
    <global azimuth="135" elevation="-25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.30 0.42 0.55" rgb2="0.03 0.04 0.05" width="512" height="3072"/>
    <texture type="2d" name="table_grid" builtin="checker" mark="edge" rgb1="0.28 0.30 0.31" rgb2="0.20 0.22 0.23"
      markrgb="0.72 0.72 0.72" width="300" height="300"/>
    <material name="table_mat" texture="table_grid" texuniform="true" texrepeat="4 4" reflectance="0.12"/>
    <material name="peg_mat" rgba="0.92 0.42 0.24 1"/>
    <material name="hole_mat" rgba="0.24 0.28 0.32 1"/>
    <material name="target_mat" rgba="0.18 0.62 0.72 0.35"/>
  </asset>

  <default>
    <default class="task_collision">
      <geom condim="4" friction="0.9 0.02 0.002" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </default>
  </default>

  <worldbody>
    <light name="task_key" pos="0.2 -0.7 1.8" dir="0.2 0.4 -1" directional="true"/>
    <geom name="floor" type="plane" size="1.5 1.5 0.05" material="table_mat"/>

    <body name="table" pos="{fmt(table["pos"])}">
      <geom name="table_top" type="box" size="{fmt(table["size"])}" material="table_mat" class="task_collision"/>
    </body>

    <body name="hole_fixture" pos="{fmt(hole["pos"])}">
      <site name="hole_center" pos="0 0 {hole_site_z:g}" size="0.008" rgba="0.18 0.62 0.72 1"/>
{wall_geoms(hole)}
      <geom name="hole_target_volume" type="cylinder" pos="0 0 {hole_target_z:g}" size="{hole["target_radius"]:g} {hole["target_half_height"]:g}" material="target_mat" contype="0" conaffinity="0"/>
    </body>

{peg_body_xml(peg) if peg_attachment == "free" else ""}
  </worldbody>
{peg_equality_xml(peg)}
</mujoco>
"""


def render_config_file(config_path: Path, *, output_path: Path | None = None) -> Path:
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    target_path = output_path or Path(config["scene"]["output"])
    if not target_path.is_absolute():
        target_path = ROOT / target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"{target_path.suffix}.tmp",
        dir=target_path.parent,
        encoding="utf-8",
        delete=False,
    ) as handle:
        handle.write(render(config))
        tmp_path = Path(handle.name)
    tmp_path.replace(target_path)
    return target_path


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    config_path = Path(args[0]) if args else DEFAULT_CONFIG
    output_path = render_config_file(config_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
