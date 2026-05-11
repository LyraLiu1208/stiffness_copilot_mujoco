from __future__ import annotations

from stiffness_copilot_mujoco.paths import SCENES_ROOT
from stiffness_copilot_mujoco.paths import PANDA_SCENE
from stiffness_copilot_mujoco.joint_control_smoke import run_joint_control_smoke
from stiffness_copilot_mujoco.smoke import run_smoke


def test_minimal_scene_steps() -> None:
    result = run_smoke(SCENES_ROOT / "minimal.xml", steps=10)
    assert result["nq"] > 0
    assert result["steps"] == 10


def test_panda_joint_control_moves() -> None:
    if not PANDA_SCENE.exists():
        return
    result = run_joint_control_smoke(PANDA_SCENE, steps=50)
    assert result["arm_motion_norm"] > 1e-4
