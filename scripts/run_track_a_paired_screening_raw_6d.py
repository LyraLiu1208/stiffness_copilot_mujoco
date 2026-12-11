from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_track_a_paired_screening_raw import main as run_track_a_paired_screening_raw_main  # noqa: E402


SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
DEFAULT_6D_ROOT = ROOT / "artifacts" / "v2_complete_v6_6d_full_axis_v1"
DEFAULT_6D_SEEDS = {
    "circle": 9201,
    "polygon_circle_logic_v1": 9202,
    "star_circle_logic_v1": 9203,
}
EXPECTED_OUTPUT_DIM = 6
EXPECTED_RESIDUAL_PARAMETERIZATION = "full_spd_cholesky_delta_6d"


def _resolve_scenes(args: argparse.Namespace) -> list[str]:
    if args.all_scenes:
        return list(SCENE_ORDER)
    if not args.scene:
        raise ValueError("Specify at least one --scene, or pass --all-scenes.")
    ordered_unique: list[str] = []
    for scene in args.scene:
        if scene not in ordered_unique:
            ordered_unique.append(scene)
    return ordered_unique


def _resolve_scene_root(collection_root: Path, scene: str) -> Path:
    scene_root = collection_root / scene
    if not scene_root.exists():
        raise FileNotFoundError(f"6D scene root does not exist: {scene_root}")
    return scene_root


def _resolve_episode_specs(scene_root: Path, *, prefer_frozen_paired: bool) -> Path:
    if prefer_frozen_paired:
        candidate = scene_root / "frozen_paired_episode_specs.jsonl"
        if candidate.exists():
            return candidate
    candidate = scene_root / "episode_specs.jsonl"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find episode specs under {scene_root}")


def _resolve_collection_csv(scene_root: Path) -> Path:
    candidate = scene_root / "episodes.csv"
    if not candidate.exists():
        raise FileNotFoundError(f"Could not find collection episode CSV under {scene_root}")
    return candidate


def _resolve_policy(scene_root: Path) -> Path:
    candidates = sorted((scene_root / "model").glob("*policy_6d.npz"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"Could not find a 6D policy under {scene_root / 'model'}")
    raise ValueError(
        f"Expected exactly one 6D policy under {scene_root / 'model'}, found {len(candidates)}: "
        + ", ".join(str(path.name) for path in candidates)
    )


def _load_policy_metadata(policy_path: Path) -> dict[str, object]:
    with np.load(policy_path, allow_pickle=False) as data:
        if "metadata" not in data.files:
            raise ValueError(f"Policy {policy_path} is missing metadata.")
        return json.loads(str(data["metadata"]))


def _validate_6d_policy(policy_path: Path, *, scene_root: Path, scene: str) -> dict[str, object]:
    metadata = _load_policy_metadata(policy_path)
    output_dim = metadata.get("output_dim")
    residual_parameterization = metadata.get("residual_parameterization")
    if int(output_dim) != EXPECTED_OUTPUT_DIM:
        raise ValueError(
            f"Policy {policy_path} is not a 6D policy: expected output_dim={EXPECTED_OUTPUT_DIM}, observed {output_dim!r}."
        )
    if residual_parameterization != EXPECTED_RESIDUAL_PARAMETERIZATION:
        raise ValueError(
            f"Policy {policy_path} is not on the full-axis 6D contract: expected "
            f"{EXPECTED_RESIDUAL_PARAMETERIZATION!r}, observed {residual_parameterization!r}."
        )
    dataset_path = metadata.get("dataset_path")
    if isinstance(dataset_path, str) and dataset_path:
        normalized = dataset_path.replace("\\", "/").rstrip("/")
        expected_suffix = f"/{scene}"
        if normalized.endswith(expected_suffix) or normalized.endswith(f"{scene_root.name}"):
            return metadata
    return metadata


def _build_raw_runner_argv(
    *,
    scene: str,
    scene_root: Path,
    episode_specs: Path,
    collection_episodes_csv: Path,
    policy: Path,
    controllers_yaml: Path,
    scenarios_yaml: Path,
    output_root_name: str,
    episodes: int,
    start_index: int,
    paired_seed: int,
    renderer_mode: str,
    residual_scale: float,
    episode_spec_id: str | None,
    stiffness_update_period_steps: int | None,
    stiffness_update_hz: float | None,
    stiffness_smoothing_method: str | None,
    stiffness_smoothing_alpha: float | None,
) -> list[str]:
    argv = [
        "--episode-specs",
        str(episode_specs),
        "--collection-episodes-csv",
        str(collection_episodes_csv),
        "--policy",
        str(policy),
        "--controllers-yaml",
        str(controllers_yaml),
        "--scenarios-yaml",
        str(scenarios_yaml),
        "--scenario",
        scene,
        "--output-root",
        str(scene_root / output_root_name),
        "--episodes",
        str(episodes),
        "--start-index",
        str(start_index),
        "--paired-seed",
        str(paired_seed),
        "--renderer-mode",
        renderer_mode,
        "--residual-scale",
        str(residual_scale),
    ]
    if episode_spec_id is not None:
        argv.extend(["--episode-spec-id", episode_spec_id])
    if stiffness_update_period_steps is not None:
        argv.extend(["--stiffness-update-period-steps", str(stiffness_update_period_steps)])
    if stiffness_update_hz is not None:
        argv.extend(["--stiffness-update-hz", str(stiffness_update_hz)])
    if stiffness_smoothing_method is not None:
        argv.extend(["--stiffness-smoothing-method", stiffness_smoothing_method])
    if stiffness_smoothing_alpha is not None:
        argv.extend(["--stiffness-smoothing-alpha", str(stiffness_smoothing_alpha)])
    return argv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the current 6D full-axis paired screening mainline by forwarding to the raw Track A runner."
    )
    parser.add_argument("--scene", choices=SCENE_ORDER, action="append", default=None, help="Scene to screen. Repeatable.")
    parser.add_argument("--all-scenes", action="store_true", help="Run all 6D mainline scenes.")
    parser.add_argument("--collection-root", type=Path, default=DEFAULT_6D_ROOT)
    parser.add_argument("--controllers-yaml", type=Path, default=ROOT / "configs" / "track_a_controllers.yaml")
    parser.add_argument("--scenarios-yaml", type=Path, default=ROOT / "configs" / "track_a_scenarios.yaml")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--episode-spec-id", type=str, default=None)
    parser.add_argument(
        "--episode-specs-source",
        choices=("frozen_paired", "full"),
        default="frozen_paired",
        help="Use frozen paired episode specs when available, or fall back to the full episode spec file.",
    )
    parser.add_argument("--output-root-name", type=str, default="paired_screening_raw")
    parser.add_argument("--paired-seed", type=int, default=None, help="Override the per-scene default seed for every selected scene.")
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--stiffness-update-period-steps", type=int, default=None)
    parser.add_argument("--stiffness-update-hz", type=float, default=None)
    parser.add_argument("--stiffness-smoothing-method", choices=("diagonal_ema", "log_spd_ema"), default=None)
    parser.add_argument("--stiffness-smoothing-alpha", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved raw-runner commands without executing them.")
    args = parser.parse_args(argv)

    scenes = _resolve_scenes(args)
    collection_root = args.collection_root.expanduser().resolve()
    controllers_yaml = args.controllers_yaml.expanduser().resolve()
    scenarios_yaml = args.scenarios_yaml.expanduser().resolve()
    prefer_frozen_paired = args.episode_specs_source == "frozen_paired"

    for scene in scenes:
        scene_root = _resolve_scene_root(collection_root, scene)
        episode_specs = _resolve_episode_specs(scene_root, prefer_frozen_paired=prefer_frozen_paired)
        collection_episodes_csv = _resolve_collection_csv(scene_root)
        policy = _resolve_policy(scene_root)
        metadata = _validate_6d_policy(policy, scene_root=scene_root, scene=scene)
        paired_seed = int(args.paired_seed) if args.paired_seed is not None else int(DEFAULT_6D_SEEDS[scene])
        raw_runner_argv = _build_raw_runner_argv(
            scene=scene,
            scene_root=scene_root,
            episode_specs=episode_specs,
            collection_episodes_csv=collection_episodes_csv,
            policy=policy,
            controllers_yaml=controllers_yaml,
            scenarios_yaml=scenarios_yaml,
            output_root_name=args.output_root_name,
            episodes=int(args.episodes),
            start_index=int(args.start_index),
            paired_seed=paired_seed,
            renderer_mode=args.renderer_mode,
            residual_scale=float(args.residual_scale),
            episode_spec_id=args.episode_spec_id,
            stiffness_update_period_steps=args.stiffness_update_period_steps,
            stiffness_update_hz=args.stiffness_update_hz,
            stiffness_smoothing_method=args.stiffness_smoothing_method,
            stiffness_smoothing_alpha=args.stiffness_smoothing_alpha,
        )
        command_preview = "python scripts/run_track_a_paired_screening_raw.py " + " ".join(
            shlex.quote(part) for part in raw_runner_argv
        )
        print(
            f"[6d-paired] scene={scene} policy={policy.name} output_dim={metadata.get('output_dim')} "
            f"residual_parameterization={metadata.get('residual_parameterization')} seed={paired_seed}",
            flush=True,
        )
        print(f"[6d-paired] command: {command_preview}", flush=True)
        if args.dry_run:
            continue
        rc = int(run_track_a_paired_screening_raw_main(raw_runner_argv))
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
