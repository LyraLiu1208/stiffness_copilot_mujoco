from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.impedance import load_task_space_impedance_gains  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_stiffness import ResidualSPDStiffnessPolicy  # noqa: E402
from stiffness_copilot_mujoco.robustness import RobustnessPreset, get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig, run_fixed_stiffness_episode  # noqa: E402
from stiffness_copilot_mujoco.rollouts.residual_bc import run_residual_bc_episode  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "residual_bc_pareto"


def aggregate(
    rows: list,
    *,
    catastrophic_force_threshold: float,
    low_force_success_threshold: float,
) -> dict[str, dict[str, float | int | list[int]]]:
    result: dict[str, dict[str, float | int | list[int]]] = {}
    for name in ("low", "high", "mid_high_base", "residual_bc"):
        selected = [row for row in rows if row.baseline == name]
        if not selected:
            continue
        max_forces = np.array([row.max_normal_force for row in selected], dtype=float)
        success = np.array([row.completion_like for row in selected], dtype=bool)
        result[name] = {
            "episodes": len(selected),
            "success_rate": float(np.mean(success)),
            "failure_count": int(np.sum(~success)),
            "contact_count": int(sum(int(row.contact_detected) for row in selected)),
            "mean_final_depth": float(np.mean([row.final_depth for row in selected])),
            "mean_final_lateral_error": float(np.mean([row.final_lateral_error for row in selected])),
            "mean_max_normal_force": float(np.mean(max_forces)),
            "p95_max_normal_force": float(np.percentile(max_forces, 95.0)),
            "p99_max_normal_force": float(np.percentile(max_forces, 99.0)),
            "max_max_normal_force": float(np.max(max_forces)),
            "catastrophic_force_count": int(np.sum(max_forces >= catastrophic_force_threshold)),
            "success_with_low_force_rate": float(np.mean(success & (max_forces <= low_force_success_threshold))),
            "mean_contact_force_contact_only": float(np.mean([row.mean_normal_force_contact for row in selected])),
            "mean_torque_saturation_count": float(np.mean([row.torque_saturation_count for row in selected])),
            "worst_episode_ids": [
                int(row.episode_id)
                for row in sorted(selected, key=lambda item: float(item.max_normal_force), reverse=True)[:5]
            ],
        }
        if name == "residual_bc":
            result[name]["mean_delta_norm"] = float(np.mean([row.mean_delta_norm for row in selected]))
            result[name]["max_delta_norm"] = float(np.max([row.max_delta_norm for row in selected]))
    return result


def worst_episode_rows(rows: list, *, top_k: int = 5) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for name in ("low", "high", "mid_high_base", "residual_bc"):
        selected = [row for row in rows if row.baseline == name]
        selected = sorted(selected, key=lambda item: float(item.max_normal_force), reverse=True)[:top_k]
        result[name] = [
            {
                "episode_id": int(row.episode_id),
                "success": bool(row.completion_like),
                "max_normal_force": float(row.max_normal_force),
                "mean_normal_force_contact": float(row.mean_normal_force_contact),
                "final_depth": float(row.final_depth),
                "final_lateral_error": float(row.final_lateral_error),
                "torque_saturation_count": int(row.torque_saturation_count),
                "perturbation": row.perturbation,
            }
            for row in selected
        ]
    return result


def write_pareto_csv(path: Path, agg: dict[str, dict[str, float | int | list[int]]]) -> None:
    fields = [
        "baseline",
        "success_rate",
        "failure_count",
        "mean_max_normal_force",
        "p95_max_normal_force",
        "p99_max_normal_force",
        "max_max_normal_force",
        "catastrophic_force_count",
        "success_with_low_force_rate",
        "mean_contact_force_contact_only",
        "mean_torque_saturation_count",
        "mean_delta_norm",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for baseline, values in agg.items():
            if baseline == "comparison":
                continue
            row = {"baseline": baseline}
            row.update({field: values.get(field, "") for field in fields if field != "baseline"})
            writer.writerow(row)


def write_pareto_plot(path: Path, agg: dict[str, dict[str, float | int | list[int]]]) -> None:
    labels = [name for name in ("low", "high", "mid_high_base", "residual_bc") if name in agg]
    xs = [float(agg[name]["success_rate"]) for name in labels]
    ys = [float(agg[name]["mean_max_normal_force"]) for name in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(xs, ys, s=70)
    for label, x, y in zip(labels, xs, ys, strict=True):
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Success rate")
    ax.set_ylabel("Mean max normal force (N)")
    ax.set_title("Force-success Pareto")
    ax.set_xlim(-0.03, 1.03)
    ymax = max(1.0, max(ys) * 1.15 if ys else 1.0)
    ax.set_ylim(0.0, ymax)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate low/high/base/residual BC force-success Pareto.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--catastrophic-force-threshold", type=float, default=1000.0)
    parser.add_argument("--low-force-success-threshold", type=float, default=200.0)
    parser.add_argument(
        "--robustness-preset-json",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    spec = get_scene_spec(args.scene)
    profile = spec.base_profile
    _, mid_high_gains = load_task_space_impedance_gains(args.gain_config, profile)
    policy = ResidualSPDStiffnessPolicy.load(args.policy)
    config = RolloutConfig(config_path=spec.config_path, gain_config_path=args.gain_config)
    preset = (
        RobustnessPreset.from_metadata(json.loads(args.robustness_preset_json))
        if args.robustness_preset_json
        else get_robustness_preset(args.scene)
    )
    perturbations = sample_robustness_perturbations(
        scene=args.scene,
        episodes=args.episodes,
        seed=args.seed,
        preset=preset,
    )
    output_dir = args.output_root / (
        args.run_id or f"{preset.setting_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    xy = np.zeros(2, dtype=float)
    rows = []
    for episode_id, perturbation in enumerate(perturbations):
        for baseline in ("low", "high"):
            summary = run_fixed_stiffness_episode(
                baseline=baseline,
                seed=args.seed,
                xy_offset=xy,
                config=config,
                episode_id=episode_id,
                perturbation=perturbation,
            )
            rows.append(summary)
        base = run_fixed_stiffness_episode(
            baseline="mid_high_base",
            seed=args.seed,
            xy_offset=xy,
            config=config,
            episode_id=episode_id,
            gains=mid_high_gains,
            profile=profile,
            perturbation=perturbation,
        )
        rows.append(base)
        residual = run_residual_bc_episode(
            policy=policy,
            policy_path=args.policy,
            seed=args.seed,
            xy_offset=xy,
            config=config,
            episode_id=episode_id,
            base_profile=profile,
            perturbation=perturbation,
        )
        rows.append(residual)
        print(
            f"episode={episode_id} low={rows[-4].completion_like} high={rows[-3].completion_like} "
            f"base={base.completion_like} residual={residual.completion_like} "
            f"base_force={base.max_normal_force:.3f} residual_force={residual.max_normal_force:.3f}"
        )

    agg = aggregate(
        rows,
        catastrophic_force_threshold=args.catastrophic_force_threshold,
        low_force_success_threshold=args.low_force_success_threshold,
    )
    with (output_dir / "summary.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
    (output_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "worst_episodes.json").write_text(
        json.dumps(worst_episode_rows(rows), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_pareto_csv(output_dir / "pareto.csv", agg)
    write_pareto_plot(output_dir / "pareto_success_vs_force.png", agg)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "scene": args.scene,
                "setting_id": preset.setting_id,
                "robustness_preset": preset.to_metadata(),
                "episodes": args.episodes,
                "seed": args.seed,
                "policy": str(args.policy),
                "gain_config": str(args.gain_config),
                "catastrophic_force_threshold": args.catastrophic_force_threshold,
                "low_force_success_threshold": args.low_force_success_threshold,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
