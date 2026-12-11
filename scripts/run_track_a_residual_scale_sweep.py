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


def _parse_scales(raw: str) -> list[float]:
    scales: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if value < 0.0 or not value == value:
            raise ValueError(f"Invalid residual scale {token!r}.")
        scales.append(value)
    if not scales:
        raise ValueError("--scales must contain at least one numeric value.")
    return scales


def _scale_dir_name(scale: float) -> str:
    return f"scale_{scale:.2f}".replace(".", "p")


def _run_root_for(
    scene: str,
    *,
    output_root: Path,
    episodes: int,
    paired_seed: int,
    policy: Path,
    scenarios_yaml: Path,
) -> Path:
    scenario = get_track_a_scenario(scene, scenarios_yaml=scenarios_yaml)
    run_id = f"{scenario.setting}_paired_raw_{episodes}ep_seed{paired_seed}_{policy.stem}"
    return output_root / scenario.scenario_id / run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track A residual scale sweep over paired screening outputs.")
    parser.add_argument("--controllers-yaml", type=Path, required=True)
    parser.add_argument("--scenarios-yaml", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--paired-seed", type=int, default=9400)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--scales", type=str, default="0.25,0.50,0.75,1.00")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    scales = _parse_scales(args.scales)
    raw_script = ROOT / "scripts" / "run_track_a_paired_screening_raw.py"
    runtime_executable = Path(os.environ.get("MJ", sys.executable))
    commands: list[list[str]] = []

    for scale in scales:
        scale_root = args.output_root / _scale_dir_name(scale)
        for scene, scene_data in SCENE_DATA.items():
            scenario = get_track_a_scenario(scene, scenarios_yaml=args.scenarios_yaml)
            if scenario.scene is None:
                raise ValueError(f"Track A scenario {scene!r} is missing required scene metadata.")
            run_root = _run_root_for(
                scene,
                output_root=scale_root,
                episodes=args.episodes,
                paired_seed=args.paired_seed,
                policy=Path(scene_data["policy"]),
                scenarios_yaml=args.scenarios_yaml,
            )
            run_manifest = run_root / "run_manifest.json"
            if run_manifest.exists() and not args.overwrite:
                print(f"skip existing {run_root}", flush=True)
                continue

            cmd = [
                str(runtime_executable),
                str(raw_script),
                "--episode-specs",
                str(scene_data["episode_specs"]),
                "--collection-episodes-csv",
                str(scene_data["collection_episodes_csv"]),
                "--policy",
                str(scene_data["policy"]),
                "--controllers-yaml",
                str(args.controllers_yaml),
                "--scenarios-yaml",
                str(args.scenarios_yaml),
                "--scenario",
                scene,
                "--output-root",
                str(scale_root),
                "--episodes",
                str(args.episodes),
                "--paired-seed",
                str(args.paired_seed),
                "--renderer-mode",
                args.renderer_mode,
                "--residual-scale",
                f"{scale:.2f}",
            ]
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
