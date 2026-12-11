from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.robustness import (  # noqa: E402
    RobustnessPreset,
    get_robustness_preset,
    sample_robustness_perturbations,
)
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


EXPECTED_CIRCLE = {
    "setting_id": "circle_calibrated_v1",
    "hole_xy_radius": 0.0030,
    "hole_yaw_max_deg": 1.5,
    "teleop_noise_xy_amplitude": 0.0010,
    "clearance_delta_min": -0.0008,
    "clearance_delta_max": 0.0003,
    "friction_scale_min": 0.45,
    "friction_scale_max": 1.70,
    "peg_tilt_max_deg": 1.5,
}


def main() -> int:
    presets = {scene: get_robustness_preset(scene) for scene in scene_names()}
    circle = presets["circle"]
    for field, expected in EXPECTED_CIRCLE.items():
        observed = getattr(circle, field)
        if observed != expected:
            raise AssertionError(f"circle {field}: expected {expected!r}, got {observed!r}")

    for scene, preset in presets.items():
        restored = RobustnessPreset.from_metadata(preset.to_metadata())
        if restored != preset:
            raise AssertionError(f"{scene} preset metadata round-trip failed.")
        first = sample_robustness_perturbations(scene=scene, episodes=4, seed=0, preset=preset)
        second = sample_robustness_perturbations(scene=scene, episodes=4, seed=0, preset=preset)
        if first != second:
            raise AssertionError(f"{scene} perturbation sampling is not deterministic.")

    print(
        json.dumps(
            {
                "status": "passed",
                "settings": {scene: preset.to_metadata() for scene, preset in presets.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
