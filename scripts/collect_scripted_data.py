from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stiffness_copilot_mujoco.episode import DEFAULT_SCENARIO_CONFIG, load_scenario_config, run_episode


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def run_collection(
    *,
    scenario_config: Path,
    episodes_per_scenario: int,
    seed: int,
    output_root: Path,
    run_id: str | None,
) -> Path:
    config = load_scenario_config(scenario_config)
    scenario_names = list(config["scenarios"].keys())
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run_config.yaml").write_text(
        yaml.safe_dump(
            {
                "scenario_config": str(scenario_config),
                "episodes_per_scenario": episodes_per_scenario,
                "seed": seed,
                "scenarios": scenario_names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    summary_path = run_dir / "summary.jsonl"
    episode_id = 0
    with summary_path.open("w", encoding="utf-8") as summary_file:
        for scenario_index, scenario_name in enumerate(scenario_names):
            for local_episode in range(episodes_per_scenario):
                episode_seed = seed + scenario_index * 100000 + local_episode
                result = run_episode(
                    scenario_name,
                    episode_seed,
                    scenario_config_path=scenario_config,
                )
                episode_name = f"episode_{episode_id:04d}.npz"
                np.savez_compressed(
                    run_dir / episode_name,
                    obs=result.arrays["obs"],
                    u_ref=result.arrays["u_ref"],
                    info=result.arrays["info"],
                    phase=result.arrays["phase"],
                    time=result.arrays["time"],
                    scenario=np.array(result.scenario),
                    seed=np.array(result.seed),
                    success=np.array(result.success),
                    failure_mode=np.array(result.failure_mode),
                )
                summary = dict(result.summary)
                summary["episode_id"] = episode_id
                summary["episode_file"] = episode_name
                summary_file.write(json.dumps(summary, default=json_default, sort_keys=True) + "\n")
                summary_file.flush()
                print(
                    " ".join(
                        [
                            f"episode={episode_id}",
                            f"scenario={scenario_name}",
                            f"seed={episode_seed}",
                            f"success={result.success}",
                            f"failure_mode={result.failure_mode}",
                            f"steps={result.summary['steps']}",
                            f"final_depth={result.summary['final_depth']:.6g}",
                            f"final_lat={result.summary['final_lateral_error']:.6g}",
                            f"contact={result.summary['contact_detected']}",
                        ]
                    ),
                    flush=True,
                )
                episode_id += 1
    print(f"wrote: {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect scripted peg-in-hole MDP trajectories.")
    parser.add_argument("--scenario-config", type=Path, default=DEFAULT_SCENARIO_CONFIG)
    parser.add_argument("--episodes-per-scenario", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / "scripted_runs")
    parser.add_argument("--run-id", type=str)
    args = parser.parse_args(argv)

    scenario_config = args.scenario_config if args.scenario_config.is_absolute() else ROOT / args.scenario_config
    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    run_collection(
        scenario_config=scenario_config,
        episodes_per_scenario=args.episodes_per_scenario,
        seed=args.seed,
        output_root=output_root,
        run_id=args.run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
