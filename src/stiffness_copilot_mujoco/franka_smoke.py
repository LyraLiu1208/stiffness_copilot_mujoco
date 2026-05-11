from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from stiffness_copilot_mujoco.paths import FR3_SCENE, PANDA_SCENE


def run_franka_smoke(scene_path: Path, *, steps: int = 200) -> dict[str, float | int | str]:
    if not scene_path.exists():
        raise FileNotFoundError(
            f"Franka scene not found: {scene_path}. Run scripts/fetch_menagerie.sh first."
        )

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    if model.nu > 0:
        data.ctrl[:] = 0.0

    for _ in range(steps):
        mujoco.mj_step(model, data)

    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise RuntimeError("Franka MuJoCo state became non-finite during smoke test.")

    return {
        "scene": str(scene_path),
        "mujoco_version": mujoco.__version__,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "steps": int(steps),
        "time": float(data.time),
        "qpos_norm": float(np.linalg.norm(data.qpos)),
        "qvel_norm": float(np.linalg.norm(data.qvel)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load and step a Menagerie Franka scene.")
    parser.add_argument("--robot", choices=("panda", "fr3"), default="panda")
    parser.add_argument("--scene", type=Path, help="Optional explicit MJCF scene path.")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args(argv)

    scene = args.scene or (PANDA_SCENE if args.robot == "panda" else FR3_SCENE)
    result = run_franka_smoke(scene, steps=args.steps)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

