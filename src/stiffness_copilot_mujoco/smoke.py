from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from stiffness_copilot_mujoco.paths import SCENES_ROOT


def run_smoke(scene_path: Path, *, steps: int = 200) -> dict[str, float | int | str]:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    for _ in range(steps):
        mujoco.mj_step(model, data)

    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("MuJoCo state became non-finite during smoke test.")

    return {
        "scene": str(scene_path),
        "mujoco_version": mujoco.__version__,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "steps": int(steps),
        "time": float(data.time),
        "qpos_norm": float(np.linalg.norm(data.qpos)),
        "qvel_norm": float(np.linalg.norm(data.qvel)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a minimal MuJoCo Phase 0 smoke test.")
    parser.add_argument(
        "--scene",
        type=Path,
        default=SCENES_ROOT / "minimal.xml",
        help="Path to an MJCF scene.",
    )
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args(argv)

    result = run_smoke(args.scene, steps=args.steps)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

