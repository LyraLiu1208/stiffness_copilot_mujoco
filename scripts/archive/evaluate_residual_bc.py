from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.residual_bc import evaluate_residual_bc  # noqa: E402
from stiffness_copilot_mujoco.evaluation.shared_protocol_adapter import (  # noqa: E402
    SharedEpisodeMetadata,
    write_shared_protocol_outputs,
)
from stiffness_copilot_mujoco.robustness import get_robustness_preset  # noqa: E402
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate residual BC policy against base controller.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--base-profile", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--learned-only", action="store_true")
    parser.add_argument("--write-shared-protocol", action="store_true")
    parser.add_argument("--shared-output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    kwargs = {"output_root": args.output_root} if args.output_root is not None else {}
    result = evaluate_residual_bc(
        scene=args.scene,
        policy_path=args.policy,
        episodes=args.episodes,
        seed=args.seed,
        gain_config=args.gain_config,
        base_profile=args.base_profile,
        run_id=args.run_id,
        include_base=not args.learned_only,
        **kwargs,
    )
    print(f"wrote: {result.output_dir}")
    for name, aggregate in result.aggregate.items():
        print(f"{name}: {aggregate}")
    if args.write_shared_protocol:
        run_id = args.run_id or result.output_dir.name
        shared_rows = []
        for summary in result.summaries:
            if not hasattr(summary, "full_trace"):
                continue
            shared_rows.append(
                (
                    summary,
                    SharedEpisodeMetadata(
                        run_id=run_id,
                        method=str(summary.baseline),
                        track="track_a",
                        policy_id=str(args.policy),
                        geometry=args.scene,
                        setting_id=get_robustness_preset(args.scene).setting_id,
                        seed=int(summary.seed),
                        episode_id=int(summary.episode_id),
                        initial_perturbation=summary.perturbation,
                        notes="Shared-protocol output for the scene's configured robustness setting.",
                    ),
                )
            )
        shared_output_dir = args.shared_output_dir or result.output_dir
        shared_result = write_shared_protocol_outputs(shared_rows, shared_output_dir, dt=0.002)
        print(f"wrote shared protocol: {shared_result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
