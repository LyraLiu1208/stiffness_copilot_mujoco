from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.sim.scene import *  # noqa: F401,F403,E402
from stiffness_copilot_mujoco.sim.scene import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

