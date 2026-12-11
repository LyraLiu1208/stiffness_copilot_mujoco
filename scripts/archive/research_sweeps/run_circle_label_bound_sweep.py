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

from stiffness_copilot_mujoco.learning.residual_dataset import DEFAULT_OUTPUT_ROOT as DATASET_OUTPUT_ROOT  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_dataset import relabel_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_training import DEFAULT_OUTPUT_ROOT as MODEL_OUTPUT_ROOT  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_training import train_residual_bc  # noqa: E402


EVAL_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "residual_bc_label_bound_sweep"


@dataclass(frozen=True)
class LabelBoundCandidate:
    name: str
    label_k_min: float
    label_k_max: float
    residual_bound: float

    def to_metadata(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "label_k_min": self.label_k_min,
            "label_k_max": self.label_k_max,
            "residual_bound": self.residual_bound,
        }


NARROW_CANDIDATES = (
    LabelBoundCandidate("current_k180_360_b035", 180.0, 360.0, 0.35),
    LabelBoundCandidate("narrow_k200_340_b025", 200.0, 340.0, 0.25),
    LabelBoundCandidate("soft_k180_320_b025", 180.0, 320.0, 0.25),
    LabelBoundCandidate("conservative_k220_340_b020", 220.0, 340.0, 0.20),
    LabelBoundCandidate("very_conservative_k220_330_b015", 220.0, 330.0, 0.15),
)

WIDEN_CANDIDATES = (
    LabelBoundCandidate("current_k180_360_b035", 180.0, 360.0, 0.35),
    LabelBoundCandidate("soft_widen_k160_360_b035", 160.0, 360.0, 0.35),
    LabelBoundCandidate("softer_k140_360_b035", 140.0, 360.0, 0.35),
    LabelBoundCandidate("widen_k160_380_b035", 160.0, 380.0, 0.35),
    LabelBoundCandidate("wide_authority_k140_380_b045", 140.0, 380.0, 0.45),
    LabelBoundCandidate("soft_authority_k120_360_b045", 120.0, 360.0, 0.45),
)

CANDIDATE_PRESETS = {
    "narrow": NARROW_CANDIDATES,
    "widen": WIDEN_CANDIDATES,
    "all": NARROW_CANDIDATES + WIDEN_CANDIDATES[1:],
}


def metadata_for_dataset(dataset: Path) -> dict:
    with np.load(dataset, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def default_circle_dataset() -> Path:
    return ROOT / "artifacts" / "datasets" / "residual_bc" / "circle_medium_200ep_seed0_residual_bc.npz"


def relabeled_dataset_path(scene: str, source_setting_id: str, episodes: int, seed: int, candidate: LabelBoundCandidate) -> Path:
    return DATASET_OUTPUT_ROOT / "label_bound_sweep" / f"{scene}_{source_setting_id}_{episodes}ep_{candidate.name}_seed{seed}_residual_bc.npz"


def policy_path(scene: str, source_setting_id: str, episodes: int, candidate: LabelBoundCandidate, model_output_root: Path) -> Path:
    return model_output_root / f"{scene}_{source_setting_id}_{episodes}ep_{candidate.name}_policy.npz"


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
    policy: Path,
    episodes: int,
    seed: int,
    run_id: str,
    output_root: Path,
    robustness_preset: dict,
) -> Path:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_residual_bc_pareto.py"),
        "--scene",
        "circle",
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


def annotate_against_reference(row: dict, reference: dict | None, *, is_reference: bool = False) -> None:
    metrics = row.get("residual_metrics")
    if metrics is None:
        return
    row["selection_score"] = pareto_score(metrics)
    if reference is None:
        row["meets_success_baseline"] = bool(is_reference)
        row["meets_catastrophic_baseline"] = bool(is_reference)
        row["improves_p95"] = bool(is_reference)
        row["improves_p99"] = bool(is_reference)
        row["selection_pass"] = bool(is_reference)
        if not is_reference:
            row["selection_note"] = "reference metrics unavailable; selection fields are not comparable"
        return
    row["meets_success_baseline"] = float(metrics["success_rate"]) >= float(reference["success_rate"])
    row["meets_catastrophic_baseline"] = int(metrics["catastrophic_force_count"]) <= int(reference["catastrophic_force_count"])
    row["improves_p95"] = float(metrics["p95_max_normal_force"]) < float(reference["p95_max_normal_force"])
    row["improves_p99"] = float(metrics["p99_max_normal_force"]) < float(reference["p99_max_normal_force"])
    row["selection_pass"] = bool(
        row["meets_success_baseline"]
        and row["meets_catastrophic_baseline"]
        and row["improves_p95"]
        and row["improves_p99"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relabel/train/evaluate a circle label-scale and residual-bound sweep.")
    parser.add_argument("--dataset", type=Path, default=default_circle_dataset())
    parser.add_argument("--dataset-output-root", type=Path, default=DATASET_OUTPUT_ROOT / "label_bound_sweep")
    parser.add_argument("--model-output-root", type=Path, default=MODEL_OUTPUT_ROOT)
    parser.add_argument("--eval-output-root", type=Path, default=EVAL_OUTPUT_ROOT)
    parser.add_argument("--preset", choices=tuple(CANDIDATE_PRESETS), default="narrow")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=50)
    args = parser.parse_args(argv)

    source_metadata = metadata_for_dataset(args.dataset)
    scene = str(source_metadata["scene"])
    if scene != "circle":
        raise ValueError(f"This sweep is circle-only; got dataset scene={scene!r}.")
    source_setting_id = str(source_metadata.get("setting_id") or source_metadata.get("difficulty", "unknown"))
    robustness_preset = source_metadata.get("robustness_preset") or source_metadata.get("difficulty_preset")
    if not isinstance(robustness_preset, dict):
        raise ValueError("Dataset metadata must contain robustness_preset or legacy difficulty_preset.")
    episodes = int(source_metadata["num_episodes"])
    dataset_seed = int(source_metadata.get("seed", 0))
    candidates = CANDIDATE_PRESETS[args.preset]
    reference_candidate = candidates[0].name
    sweep_dir = args.eval_output_root / f"{scene}_{source_setting_id}_{episodes}ep_label_bound_{args.preset}_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    reference_metrics: dict | None = None
    for candidate in candidates:
        relabeled = args.dataset_output_root / f"{scene}_{source_setting_id}_{episodes}ep_{candidate.name}_seed{dataset_seed}_residual_bc.npz"
        print(f"relabeling candidate={candidate.name} output={relabeled}", flush=True)
        relabel_residual_dataset(
            args.dataset,
            relabeled,
            label_k_min=candidate.label_k_min,
            label_k_max=candidate.label_k_max,
            residual_bound=candidate.residual_bound,
        )

        output = policy_path(scene, source_setting_id, episodes, candidate, args.model_output_root)
        print(f"training candidate={candidate.name} output={output}", flush=True)
        train_result = train_residual_bc(
            relabeled,
            output,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            lr=args.lr,
            seed=args.seed,
            loss="mse",
            huber_delta=1.0,
            contact_weight=0.0,
            force_weight=0.0,
            insert_weight=0.0,
            free_delta_penalty=0.0,
        )
        row: dict = {
            "candidate": candidate.name,
            "candidate_config": candidate.to_metadata(),
            "dataset": str(relabeled),
            "policy": str(output),
            "training": train_result,
        }
        if args.evaluate:
            run_id = f"{scene}_{source_setting_id}_{episodes}ep_{args.preset}_{candidate.name}_pareto"
            try:
                eval_dir = run_evaluation(
                    policy=output,
                    episodes=args.eval_episodes,
                    seed=args.seed,
                    run_id=run_id,
                    output_root=args.eval_output_root,
                    robustness_preset=robustness_preset,
                )
                with (eval_dir / "aggregate.json").open("r", encoding="utf-8") as handle:
                    aggregate = json.load(handle)
                row["evaluation_dir"] = str(eval_dir)
                row["residual_metrics"] = aggregate["residual_bc"]
                if candidate.name == reference_candidate:
                    reference_metrics = aggregate["residual_bc"]
                    annotate_against_reference(row, None, is_reference=True)
                else:
                    annotate_against_reference(row, reference_metrics)
            except subprocess.CalledProcessError as exc:
                row["evaluation_error"] = f"evaluation failed with returncode={exc.returncode}"
            except FileNotFoundError as exc:
                row["evaluation_error"] = str(exc)
        rows.append(row)

    if args.evaluate:
        for row in rows:
            if "selection_score" not in row:
                annotate_against_reference(row, reference_metrics)
        feasible = [row for row in rows if row.get("selection_pass")]
        ranking_source = feasible if feasible else [row for row in rows if "selection_score" in row]
        ranked = sorted(
            ranking_source,
            key=lambda row: (
                float(row.get("residual_metrics", {}).get("success_rate", 0.0)),
                -float(row.get("residual_metrics", {}).get("p95_max_normal_force", float("inf"))),
                -float(row.get("residual_metrics", {}).get("p99_max_normal_force", float("inf"))),
                float(row.get("selection_score", -float("inf"))),
            ),
            reverse=True,
        )
    else:
        ranked = rows

    summary = {
        "scene": scene,
        "source_setting_id": source_setting_id,
        "robustness_preset": robustness_preset,
        "source_dataset": str(args.dataset),
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "lr": args.lr,
        "seed": args.seed,
        "evaluated": args.evaluate,
        "preset": args.preset,
        "reference_candidate": reference_candidate,
        "candidate_configs": [candidate.to_metadata() for candidate in candidates],
        "selection_rule": "Prefer candidates with success >= current, catastrophic <= current, p95 < current, p99 < current; otherwise inspect Pareto rows.",
        "rows": rows,
        "ranking": ranked,
    }
    output_summary = sweep_dir / "selection_summary.json"
    output_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote: {output_summary}", flush=True)
    if args.evaluate and ranked:
        print(f"best_candidate={ranked[0]['candidate']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
