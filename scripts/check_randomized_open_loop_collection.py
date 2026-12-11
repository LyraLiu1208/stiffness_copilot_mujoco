from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    TRAJECTORY_FAMILIES,
    classify_episode_admission,
    generate_open_loop_trajectory,
)
from stiffness_copilot_mujoco.robustness import sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402


def main() -> int:
    perturbations = sample_robustness_perturbations(scene="circle", episodes=5, seed=123)
    config = RolloutConfig()
    for idx, family in enumerate(TRAJECTORY_FAMILIES):
        left = generate_open_loop_trajectory(
            family=family,
            rng=np.random.default_rng(1000 + idx),
            perturbation=perturbations[idx],
            base_config=config,
        )
        right = generate_open_loop_trajectory(
            family=family,
            rng=np.random.default_rng(1000 + idx),
            perturbation=perturbations[idx],
            base_config=config,
        )
        assert np.array_equal(left.parameters, right.parameters)
        assert np.array_equal(left.target_offsets, right.target_offsets)
        assert np.array_equal(left.phase_ids, right.phase_ids)
        assert left.target_offsets.shape == (left.total_steps + 1, 3)
        assert np.all(np.isfinite(left.target_offsets))
        assert 0.8 <= left.parameters[-1] <= 1.2

    assert classify_episode_admission(
        episode_complete=True,
        arrays_finite=True,
        full_step_max_force=2000.0,
        sampled_max_force=20.0,
    ) == (False, True, "solver_spike_suspicious")
    assert classify_episode_admission(
        episode_complete=True,
        arrays_finite=True,
        full_step_max_force=1200.0,
        sampled_max_force=700.0,
    ) == (True, False, "")
    assert classify_episode_admission(
        episode_complete=False,
        arrays_finite=True,
        full_step_max_force=10.0,
        sampled_max_force=10.0,
    ) == (False, False, "incomplete_rollout")
    print("randomized open-loop collection checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
