from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_training import DEFAULT_OUTPUT_ROOT, train_residual_bc  # noqa: E402
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


EVAL_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "residual_bc_objective_sweep"


@dataclass(frozen=True)
class Candidate:
    name: str
    loss: str
    contact_weight: float
    force_weight: float
    insert_weight: float
    free_delta_penalty: float
    huber_delta: float = 1.0

    def to_metadata(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "loss": self.loss,
            "contact_weight": self.contact_weight,
            "force_weight": self.force_weight,
            "insert_weight": self.insert_weight,
            "free_delta_penalty": self.free_delta_penalty,
            "huber_delta": self.huber_delta,
        }


CANDIDATES = (
    Candidate("baseline_mse", "mse", 0.0, 0.0, 0.0, 0.0),
    Candidate("weighted_huber", "huber", 2.0, 1.0, 0.5, 0.0),
    Candidate("conservative_huber", "huber", 2.0, 1.0, 0.5, 0.05),
    Candidate("strong_conservative", "huber", 3.0, 2.0, 1.0, 0.10),
)


def metadata_for_dataset(dataset: Path) -> dict:
    with np.load(dataset, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def default_dataset_for_scene(scene: str) -> Path:
    return ROOT / "artifacts" / "datasets" / "residual_bc" / f"{scene}_medium_200ep_seed0_residual_bc.npz"


def candidate_output(scene: str, source_setting_id: str, episodes: int, candidate: Candidate, output_root: Path) -> Path:
    return output_root / f"{scene}_{source_setting_id}_{episodes}ep_{candidate.name}_policy.npz"


def pareto_score(values: dict[str, float | int | list[int]]) -> float:
    return (
        float(values["success_rate"])
        + float(values["success_with_low_force_rate"])
        - 0.001 * float(values["mean_max_normal_force"])
        - 0.002 * float(values["p95_max_normal_force"])
        - 0.10 * float(values["catastrophic_force_count"])
    )


def run_evaluation(
    *,
    scene: str,
    robustness_preset: dict,
    policy: Path,
    episodes: int,
    seed: int,
    run_id: str,
    output_root: Path,
) -> Path:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_residual_bc_pareto.py"),
        "--scene",
        scene,
        "--robustness-preset-json",
        json.dumps(robustness_preset, sort_keys=True),
        "--policy",
        str(policy),
        "--episodes",
        str(episodes),
        "--seed",
        str(seed),
        "--run-id",
        run_id,
        "--output-root",
        str(output_root),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    return output_root / run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate a small residual BC objective sweep.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--eval-output-root", type=Path, default=EVAL_OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=50)
    args = parser.parse_args(argv)

    dataset = args.dataset or default_dataset_for_scene(args.scene)
    metadata = metadata_for_dataset(dataset)
    scene = str(metadata["scene"])
    source_setting_id = str(metadata.get("setting_id") or metadata.get("difficulty", "unknown"))
    robustness_preset = metadata.get("robustness_preset") or metadata.get("difficulty_preset")
    if not isinstance(robustness_preset, dict):
        raise ValueError("Dataset metadata must contain robustness_preset or legacy difficulty_preset.")
    episodes = int(metadata["num_episodes"])
    sweep_dir = args.eval_output_root / f"{scene}_{source_setting_id}_{episodes}ep_objective_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for candidate in CANDIDATES:
        output = candidate_output(scene, source_setting_id, episodes, candidate, args.output_root)
        print(f"training candidate={candidate.name} output={output}")
        train_result = train_residual_bc(
            dataset,
            output,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            seed=args.seed,
            loss=candidate.loss,
            huber_delta=candidate.huber_delta,
            contact_weight=candidate.contact_weight,
            force_weight=candidate.force_weight,
            insert_weight=candidate.insert_weight,
            free_delta_penalty=candidate.free_delta_penalty,
        )
        row = {
            "candidate": candidate.name,
            "policy": str(output),
            "objective": candidate.to_metadata(),
            "training": train_result,
        }
        if args.evaluate:
            run_id = f"{scene}_{source_setting_id}_{episodes}ep_{candidate.name}_pareto"
            eval_dir = run_evaluation(
                scene=scene,
                robustness_preset=robustness_preset,
                policy=output,
                episodes=args.eval_episodes,
                seed=args.seed,
                run_id=run_id,
                output_root=args.eval_output_root,
            )
            with (eval_dir / "aggregate.json").open("r", encoding="utf-8") as handle:
                aggregate = json.load(handle)
            residual = aggregate["residual_bc"]
            row["evaluation_dir"] = str(eval_dir)
            row["residual_metrics"] = residual
            row["selection_score"] = pareto_score(residual)
        rows.append(row)

    if args.evaluate:
        ranked = sorted(rows, key=lambda item: float(item["selection_score"]), reverse=True)
    else:
        ranked = rows
    summary = {
        "scene": scene,
        "source_setting_id": source_setting_id,
        "robustness_preset": robustness_preset,
        "dataset": str(dataset),
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "lr": args.lr,
        "seed": args.seed,
        "evaluated": args.evaluate,
        "selection_score": "success + low_force_success - 0.001*mean_force - 0.002*p95_force - 0.10*catastrophic_count",
        "ranking": ranked,
    }
    output_summary = sweep_dir / "selection_summary.json"
    output_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote: {output_summary}")
    if args.evaluate and ranked:
        print(f"best_candidate={ranked[0]['candidate']} score={ranked[0]['selection_score']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
