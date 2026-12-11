from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.controllers.track_a_scenarios import get_track_a_scenario  # noqa: E402


SCENE_DATA = {
    "circle": {
        "episode_specs": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "circle_calibrated_v1_open_loop_80ep_seed9903_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episode_specs.jsonl",
        "collection_episodes_csv": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "circle_calibrated_v1_open_loop_80ep_seed9903_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episodes.csv",
        "policy": ROOT
        / "artifacts"
        / "models"
        / "vision_residual_bc"
        / "head_mlp_v2"
        / "track_a_c600_circle_frozen_dinov3_residual_bc_policy_head_mlp_v2.npz",
    },
    "polygon_circle_logic_v1": {
        "episode_specs": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "polygon_circle_logic_v1_open_loop_80ep_seed9904_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episode_specs.jsonl",
        "collection_episodes_csv": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "polygon_circle_logic_v1_open_loop_80ep_seed9904_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episodes.csv",
        "policy": ROOT
        / "artifacts"
        / "models"
        / "vision_residual_bc"
        / "head_mlp_v2"
        / "track_a_c600_polygon_frozen_dinov3_residual_bc_policy_head_mlp_v2.npz",
    },
    "star_circle_logic_v1": {
        "episode_specs": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "star_circle_logic_v1_open_loop_80ep_seed9905_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episode_specs.jsonl",
        "collection_episodes_csv": ROOT
        / "artifacts"
        / "datasets"
        / "residual_bc"
        / "circle_calibrated_v1_open_loop"
        / "star_circle_logic_v1_open_loop_80ep_seed9905_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003"
        / "episodes.csv",
        "policy": ROOT
        / "artifacts"
        / "models"
        / "vision_residual_bc"
        / "head_mlp_v2"
        / "track_a_c600_star_frozen_dinov3_residual_bc_policy_head_mlp_v2.npz",
    },
}

PAIRED_SCRIPT = ROOT / "scripts" / "run_track_a_paired_screening_raw.py"


def _run_root(scene: str, *, output_root: Path, episodes: int, paired_seed: int, policy: Path, scenarios_yaml: Path) -> Path:
    scenario = get_track_a_scenario(scene, scenarios_yaml=scenarios_yaml)
    run_id = f"{scenario.setting}_paired_raw_{episodes}ep_seed{paired_seed}_{policy.stem}"
    return output_root / scenario.scenario_id / run_id


def _command_for(
    scene: str,
    *,
    controllers_yaml: Path,
    scenarios_yaml: Path,
    output_root: Path,
    episodes: int,
    paired_seed: int,
    renderer_mode: str,
) -> list[str]:
    scene_data = SCENE_DATA[scene]
    return [
        os.environ.get("MJ", "/opt/anaconda3/bin/mjpython"),
        str(PAIRED_SCRIPT),
        "--episode-specs",
        str(scene_data["episode_specs"]),
        "--collection-episodes-csv",
        str(scene_data["collection_episodes_csv"]),
        "--policy",
        str(scene_data["policy"]),
        "--controllers-yaml",
        str(controllers_yaml),
        "--scenarios-yaml",
        str(scenarios_yaml),
        "--scenario",
        scene,
        "--output-root",
        str(output_root),
        "--episodes",
        str(episodes),
        "--paired-seed",
        str(paired_seed),
        "--renderer-mode",
        renderer_mode,
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A sc-aligned deployment quick sweep.")
    parser.add_argument("--controllers-yaml", type=Path, required=True)
    parser.add_argument("--scenarios-yaml", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--paired-seed", type=int, default=9400)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")

    commands: list[list[str]] = []
    for scene in ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1"):
        scene_data = SCENE_DATA[scene]
        run_root = _run_root(
            scene,
            output_root=args.output_root,
            episodes=args.episodes,
            paired_seed=args.paired_seed,
            policy=Path(scene_data["policy"]),
            scenarios_yaml=args.scenarios_yaml,
        )
        run_manifest = run_root / "run_manifest.json"
        if run_manifest.exists() and not args.overwrite:
            print(f"skip existing {run_root}", flush=True)
            continue

        cmd = _command_for(
            scene,
            controllers_yaml=args.controllers_yaml,
            scenarios_yaml=args.scenarios_yaml,
            output_root=args.output_root,
            episodes=args.episodes,
            paired_seed=args.paired_seed,
            renderer_mode=args.renderer_mode,
        )
        commands.append(cmd)
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    if args.dry_run:
        print(f"dry-run planned {len(commands)} jobs", flush=True)
    else:
        print(f"completed {len(commands)} jobs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
