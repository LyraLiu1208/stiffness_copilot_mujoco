from __future__ import annotations

from stiffness_copilot_mujoco.paths import SCENES_ROOT
from stiffness_copilot_mujoco.smoke import run_smoke


def test_minimal_scene_steps() -> None:
    result = run_smoke(SCENES_ROOT / "minimal.xml", steps=10)
    assert result["nq"] > 0
    assert result["steps"] == 10
