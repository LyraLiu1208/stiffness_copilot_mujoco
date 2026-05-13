from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from stiffness_copilot_mujoco.rollouts.fixed_impedance import (
    DEFAULT_GAIN_CONFIG,
    DEFAULT_TORQUE_CONFIG,
    BaselineName,
    EpisodeSummary,
    RolloutConfig,
    run_fixed_stiffness_episode,
)
from stiffness_copilot_mujoco.sim.scene import ROOT


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "fixed_stiffness_baselines"


@dataclass(frozen=True)
class BaselineEvaluationResult:
    output_dir: Path
    summaries: tuple[EpisodeSummary, ...]
    aggregate: dict[str, dict[str, float | int]]


def sample_paired_offsets(*, episodes: int, seed: int, max_radius: float = 0.018) -> np.ndarray:
    rng = np.random.default_rng(seed)
    radius = rng.uniform(0.0, max_radius, size=episodes)
    angle = rng.uniform(-np.pi, np.pi, size=episodes)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def aggregate_summaries(summaries: list[EpisodeSummary]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    numeric_fields = (
        "final_depth",
        "final_lateral_error",
        "max_normal_force",
        "mean_normal_force_contact",
        "max_tangential_force",
        "max_penetration_depth",
        "max_abs_commanded_torque",
        "torque_saturation_count",
        "depth_progress_after_contact",
    )
    for baseline in ("low", "high"):
        rows = [summary for summary in summaries if summary.baseline == baseline]
        if not rows:
            continue
        baseline_result: dict[str, float | int] = {
            "episodes": len(rows),
            "contact_count": sum(int(row.contact_detected) for row in rows),
            "hole_contact_count": sum(int(row.hole_contact_detected) for row in rows),
            "completion_like_count": sum(int(row.completion_like) for row in rows),
        }
        for field in numeric_fields:
            values = np.array([float(getattr(row, field)) for row in rows], dtype=float)
            baseline_result[f"mean_{field}"] = float(np.mean(values))
            baseline_result[f"max_{field}"] = float(np.max(values))
        result[baseline] = baseline_result
    return result


def evaluate_fixed_stiffness_baselines(
    *,
    episodes: int = 50,
    seed: int = 0,
    config: RolloutConfig | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    run_id: str | None = None,
    print_every: int = 0,
) -> BaselineEvaluationResult:
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    rollout_config = config or RolloutConfig(config_path=DEFAULT_TORQUE_CONFIG, gain_config_path=DEFAULT_GAIN_CONFIG)
    if print_every != rollout_config.print_every:
        rollout_config = RolloutConfig(
            config_path=rollout_config.config_path,
            gain_config_path=rollout_config.gain_config_path,
            approach_hold_steps=rollout_config.approach_hold_steps,
            descend_steps=rollout_config.descend_steps,
            insert_steps=rollout_config.insert_steps,
            final_hold_steps=rollout_config.final_hold_steps,
            approach_height=rollout_config.approach_height,
            descend_height=rollout_config.descend_height,
            insert_depth=rollout_config.insert_depth,
            site_name=rollout_config.site_name,
            print_every=print_every,
            max_steps=rollout_config.max_steps,
        )

    run_name = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    offsets = sample_paired_offsets(episodes=episodes, seed=seed)
    summaries: list[EpisodeSummary] = []
    for episode_id, xy_offset in enumerate(offsets):
        for baseline in ("low", "high"):
            summary = run_fixed_stiffness_episode(
                baseline=baseline,  # type: ignore[arg-type]
                seed=seed,
                xy_offset=xy_offset,
                config=rollout_config,
                episode_id=episode_id,
            )
            summaries.append(summary)
            print(
                f"baseline={summary.baseline} episode={episode_id} "
                f"depth={summary.final_depth:.6f} lat={summary.final_lateral_error:.6f} "
                f"contact={summary.contact_detected} max_normal={summary.max_normal_force:.3f} "
                f"saturation={summary.torque_saturation_count}"
            )

    aggregate = aggregate_summaries(summaries)
    with (output_dir / "summary.jsonl").open("w", encoding="utf-8") as handle:
        for summary in summaries:
            handle.write(json.dumps(summary.to_dict(), sort_keys=True) + "\n")
    (output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run_config = {
        "episodes": episodes,
        "seed": seed,
        "offset_sampling": "radius ~ Uniform(0.0, 0.018), angle ~ Uniform(-pi, pi)",
        "baselines": {"low": "soft", "high": "stiff"},
        "config_path": str(rollout_config.config_path),
        "gain_config_path": str(rollout_config.gain_config_path),
        "approach_hold_steps": rollout_config.approach_hold_steps,
        "descend_steps": rollout_config.descend_steps,
        "insert_steps": rollout_config.insert_steps,
        "final_hold_steps": rollout_config.final_hold_steps,
        "approach_height": rollout_config.approach_height,
        "descend_height": rollout_config.descend_height,
        "insert_depth": rollout_config.insert_depth,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return BaselineEvaluationResult(output_dir=output_dir, summaries=tuple(summaries), aggregate=aggregate)


__all__ = [
    "BaselineEvaluationResult",
    "aggregate_summaries",
    "evaluate_fixed_stiffness_baselines",
    "sample_paired_offsets",
]

