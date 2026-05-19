from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains  # noqa: E402
from stiffness_copilot_mujoco.evaluation.fixed_stiffness_baselines import sample_rollout_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig, run_fixed_stiffness_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402
import numpy as np  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate residual-BC base controller on one scene.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--base-profile", type=str, default=None)
    parser.add_argument("--hole-xy-radius", type=float, default=0.001)
    parser.add_argument("--hole-yaw-max-deg", type=float, default=1.0)
    parser.add_argument("--teleop-noise-xy-amplitude", type=float, default=0.0002)
    args = parser.parse_args(argv)

    spec = get_scene_spec(args.scene)
    profile = args.base_profile or spec.base_profile
    loaded_profile, gains = load_task_space_impedance_gains(args.gain_config, profile)
    config = RolloutConfig(config_path=spec.config_path, gain_config_path=args.gain_config)
    perturbations = sample_rollout_perturbations(
        episodes=args.episodes,
        seed=args.seed,
        hole_xy_radius=args.hole_xy_radius,
        hole_yaw_max_deg=args.hole_yaw_max_deg,
        teleop_noise_xy_amplitude=args.teleop_noise_xy_amplitude,
    )
    summaries = []
    for episode_id, perturbation in enumerate(perturbations):
        summary = run_fixed_stiffness_episode(
            baseline="base",  # type: ignore[arg-type]
            seed=args.seed,
            xy_offset=np.zeros(2, dtype=float),
            config=config,
            episode_id=episode_id,
            gains=gains,
            profile=loaded_profile,
            perturbation=perturbation,
        )
        summaries.append(summary)
        print(
            f"episode={episode_id} success={summary.completion_like} depth={summary.final_depth:.6f} "
            f"lat={summary.final_lateral_error:.6f} max_normal={summary.max_normal_force:.3f} "
            f"saturation={summary.torque_saturation_count}"
        )
    success = np.array([row.completion_like for row in summaries], dtype=float)
    max_normal = np.array([row.max_normal_force for row in summaries], dtype=float)
    mean_force = np.array([row.mean_normal_force_contact for row in summaries], dtype=float)
    print(
        f"scene={args.scene} profile={loaded_profile} episodes={len(summaries)} "
        f"success_rate={float(np.mean(success)):.3f} "
        f"mean_depth={float(np.mean([row.final_depth for row in summaries])):.6f} "
        f"mean_lat={float(np.mean([row.final_lateral_error for row in summaries])):.6f} "
        f"mean_max_normal={float(np.mean(max_normal)):.3f} "
        f"mean_contact_force={float(np.mean(mean_force)):.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
