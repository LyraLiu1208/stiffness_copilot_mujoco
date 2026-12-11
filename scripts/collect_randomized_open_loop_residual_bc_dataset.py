from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
    collect_randomized_open_loop_residual_dataset,
)
from stiffness_copilot_mujoco.analysis.track_a_labels import compute_scene_audit, load_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_label_projection import (  # noqa: E402
    LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2,
    LABEL_PROJECTION_RESIDUAL_FIRST,
)
from stiffness_copilot_mujoco.controllers.impedance import TRACK_A_DATA_COLLECTION_CONTROLLER_PROFILE  # noqa: E402
from stiffness_copilot_mujoco.robustness import make_controlled_contact_profile  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect Track A residual-BC data with randomized open-loop trajectories."
    )
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=None, help="Legacy alias for --collection-seed.")
    parser.add_argument("--collection-seed", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-stride", type=int, default=50)
    parser.add_argument("--save-rgb", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--image-stride", type=int, default=50)
    parser.add_argument("--max-rgb-episodes", type=int, default=None)
    parser.add_argument("--renderer-mode", choices=("native", "legacy_debug_only"), default="native")
    parser.add_argument(
        "--allow-debug-fallback-renderer",
        action="store_true",
        help="Allow the software RGB fallback when native MuJoCo rendering is unavailable.",
    )
    parser.add_argument(
        "--build-labels",
        action="store_true",
        help="Also build eligible_residual_bc.npz during collection. Disabled by default in strict raw-only mode.",
    )
    parser.add_argument(
        "--allow-failed-episodes",
        action="store_true",
        help="Keep failed episodes in the raw dataset instead of retrying until success.",
    )
    parser.add_argument("--label-neighbors", type=int, default=32)
    parser.add_argument("--knn-block-size", type=int, default=1024)
    parser.add_argument(
        "--label-projection",
        choices=(LABEL_PROJECTION_RESIDUAL_FIRST, LABEL_PROJECTION_CONTACT_GATED_CENTERED_V2),
        default=LABEL_PROJECTION_RESIDUAL_FIRST,
    )
    parser.add_argument("--label-k-min", type=float, default=300.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--label-k-max", type=float, default=600.0, help="Legacy diagnostic alias; residual labels are projected first.")
    parser.add_argument("--baseline-k", type=float, default=600.0)
    parser.add_argument("--diagnostic-k-min", type=float, default=300.0)
    parser.add_argument("--diagnostic-k-max", type=float, default=900.0)
    parser.add_argument("--residual-bound", type=float, default=None)
    parser.add_argument("--l21-coupling-percentile", type=float, default=95.0)
    parser.add_argument("--contact-gate-low", type=float, default=1.0)
    parser.add_argument("--contact-gate-high", type=float, default=10.0)
    parser.add_argument("--neutral-contact-threshold", type=float, default=10.0)
    parser.add_argument("--min-calibration-samples", type=int, default=8)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum rollout attempts before aborting success-only collection.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--raw-only", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--scenario", type=str, default="circle", help="Track A scenario identifier for metadata.")
    parser.add_argument("--controller-id", type=str, default=None, help="Select the fixed controller_id used during collection.")
    parser.add_argument(
        "--controllers-yaml",
        type=Path,
        default=ROOT / "configs" / "track_a_controllers.yaml",
        help="Track A controller registry used to validate controller_id.",
    )
    parser.add_argument(
        "--controller-profile",
        type=str,
        default=TRACK_A_DATA_COLLECTION_CONTROLLER_PROFILE,
        help="Legacy alias for the fixed controller used during collection.",
    )
    parser.add_argument(
        "--contact-profile",
        type=str,
        default="legacy_randomized",
        help="Select the legacy randomized profile or a scenario-specific controlled contact profile name.",
    )
    parser.add_argument(
        "--teleop-mode",
        type=str,
        default="position_only",
        choices=("position_only", "position_orientation"),
        help="Human teleop command mode used for trajectory generation.",
    )
    parser.add_argument("--hole-xy-radius", type=float, default=0.02)
    parser.add_argument("--fixed-teleop-noise-xy-amplitude", type=float, default=0.0010)
    parser.add_argument("--fixed-teleop-noise-cycles", type=float, default=1.0)
    parser.add_argument("--fixed-teleop-noise-phase-x", type=float, default=0.0)
    parser.add_argument("--fixed-teleop-noise-phase-y", type=float, default=1.5707963267948966)
    parser.add_argument("--fixed-clearance-delta", type=float, default=-0.0003)
    parser.add_argument("--fixed-friction-scale", type=float, default=1.15)
    parser.add_argument("--fixed-peg-tilt-x", type=float, default=0.0087)
    parser.add_argument("--fixed-peg-tilt-y", type=float, default=-0.0087)
    parser.add_argument("--fixed-hole-yaw-offset", type=float, default=0.0)
    parser.add_argument("--contact-condition-name", type=str, default=None)
    args = parser.parse_args(argv)
    collection_seed = args.collection_seed if args.collection_seed is not None else (args.seed if args.seed is not None else 2000)

    controlled_contact_profile = None
    profile_name = None
    if args.contact_profile != "legacy_randomized":
        controlled_contact_profile = make_controlled_contact_profile(
            profile_name=args.contact_profile,
            contact_condition_name=args.contact_condition_name,
            hole_xy_radius=args.hole_xy_radius,
            teleop_noise_xy_amplitude=args.fixed_teleop_noise_xy_amplitude,
            teleop_noise_cycles=args.fixed_teleop_noise_cycles,
            teleop_noise_phase_x=args.fixed_teleop_noise_phase_x,
            teleop_noise_phase_y=args.fixed_teleop_noise_phase_y,
            clearance_delta=args.fixed_clearance_delta,
            friction_scale=args.fixed_friction_scale,
            peg_tilt_x=args.fixed_peg_tilt_x,
            peg_tilt_y=args.fixed_peg_tilt_y,
            hole_yaw_offset=args.fixed_hole_yaw_offset,
        )
        profile_name = args.contact_profile

    collection_root = args.output_root / "_runs"
    result = collect_randomized_open_loop_residual_dataset(
        episodes=args.episodes,
        seed=collection_seed,
        output_root=collection_root,
        sample_stride=args.sample_stride,
        save_rgb=args.save_rgb,
        camera_name=args.camera_name,
        image_width=args.image_width,
        image_height=args.image_height,
        image_stride=args.image_stride,
        max_rgb_episodes=args.max_rgb_episodes,
        renderer_mode=args.renderer_mode,
        allow_debug_fallback_renderer=args.allow_debug_fallback_renderer,
        controller_id=args.controller_id,
        controllers_yaml=args.controllers_yaml,
        controller_profile=args.controller_profile,
        scenario_id=args.scenario,
        profile_name=profile_name,
        teleop_mode=args.teleop_mode,
        controlled_contact_profile=controlled_contact_profile,
        label_neighbors=args.label_neighbors,
        knn_block_size=args.knn_block_size,
        label_projection=args.label_projection,
        label_k_min=args.label_k_min,
        label_k_max=args.label_k_max,
        baseline_k=args.baseline_k,
        diagnostic_k_min=args.diagnostic_k_min,
        diagnostic_k_max=args.diagnostic_k_max,
        residual_bound=args.residual_bound,
        l21_coupling_percentile=args.l21_coupling_percentile,
        contact_gate_low=args.contact_gate_low,
        contact_gate_high=args.contact_gate_high,
        neutral_contact_threshold=args.neutral_contact_threshold,
        min_calibration_samples=args.min_calibration_samples,
        build_labels=bool(args.build_labels),
        successful_episodes_only=not bool(args.allow_failed_episodes),
        max_attempts=args.max_attempts,
    )
    summary = json.loads(result.collection_summary.read_text(encoding="utf-8"))
    scene_root = args.output_root / args.scenario
    if scene_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Scene root already exists: {scene_root}. Use --overwrite to replace standardized outputs.")
        shutil.rmtree(scene_root)
    scene_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(result.raw_dataset, scene_root / "raw_collection.npz")
    shutil.copy2(result.episode_csv, scene_root / "episodes.csv")
    shutil.copy2(result.collection_summary, scene_root / "collection_summary.json")
    shutil.copy2(result.episode_specs, scene_root / "episode_specs.jsonl")
    if summary.get("frozen_paired_episode_specs_path"):
        shutil.copy2(Path(str(summary["frozen_paired_episode_specs_path"])), scene_root / "frozen_paired_episode_specs.jsonl")
    if summary.get("frozen_train_val_split_path"):
        shutil.copy2(Path(str(summary["frozen_train_val_split_path"])), scene_root / "frozen_train_val_split.json")
        split_path = scene_root / "frozen_train_val_split.json"
        split_payload = json.loads(split_path.read_text(encoding="utf-8"))
        split_payload["dataset_path"] = str(scene_root / "eligible_residual_bc.npz")
        if isinstance(split_payload.get("metadata"), dict):
            split_payload["metadata"]["scene_root"] = str(scene_root)
            split_payload["metadata"]["eligible_dataset"] = str(scene_root / "eligible_residual_bc.npz")
        split_path.write_text(json.dumps(split_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copy2(result.family_summary, scene_root / "trajectory_family_summary.json")
    with np.load(scene_root / "raw_collection.npz", allow_pickle=False) as data:
        raw_metadata = json.loads(str(data["metadata"]))
    raw_metadata["source_run_dir"] = str(result.output_dir)
    raw_metadata["source_collection_summary"] = str(result.collection_summary)
    raw_metadata["source_episodes_csv"] = str(result.episode_csv)
    raw_metadata["collection_mode"] = "raw_only" if result.eligible_dataset is None else "raw_plus_labels"
    (scene_root / "collection_metadata.json").write_text(
        json.dumps(raw_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    root_metadata_path = args.output_root / "metadata.json"
    root_metadata = {"collection_mode": raw_metadata.get("collection_mode"), "scenes": {}}
    if root_metadata_path.exists():
        root_metadata = json.loads(root_metadata_path.read_text(encoding="utf-8"))
    root_metadata.setdefault("scenes", {})
    root_metadata["collection_mode"] = raw_metadata.get("collection_mode")
    root_metadata["scenes"][args.scenario] = {
        "scene_root": str(scene_root),
        "raw_dataset": str(scene_root / "raw_collection.npz"),
        "episodes_csv": str(scene_root / "episodes.csv"),
        "collection_metadata": str(scene_root / "collection_metadata.json"),
        "collection_summary": str(scene_root / "collection_summary.json"),
        "episode_specs": str(scene_root / "episode_specs.jsonl"),
        "frozen_paired_episode_specs": str(scene_root / "frozen_paired_episode_specs.jsonl")
        if (scene_root / "frozen_paired_episode_specs.jsonl").exists()
        else None,
        "frozen_train_val_split": str(scene_root / "frozen_train_val_split.json")
        if (scene_root / "frozen_train_val_split.json").exists()
        else None,
        "run_dir": str(result.output_dir),
    }
    root_metadata_path.write_text(json.dumps(root_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("")
    print("collection complete")
    print(f"output_dir: {result.output_dir}")
    print(f"scene_root: {scene_root}")
    print(f"raw_dataset: {scene_root / 'raw_collection.npz'}")
    print(f"episode_csv: {scene_root / 'episodes.csv'}")
    print(f"collection_metadata: {scene_root / 'collection_metadata.json'}")
    print(f"collection_summary: {scene_root / 'collection_summary.json'}")
    print(f"episode_specs: {scene_root / 'episode_specs.jsonl'}")
    print(f"frozen_paired_episode_specs: {scene_root / 'frozen_paired_episode_specs.jsonl'}")
    print(f"frozen_train_val_split: {scene_root / 'frozen_train_val_split.json'}")
    print(f"trajectory_family_summary: {scene_root / 'trajectory_family_summary.json'}")
    print(f"trajectory_family_counts: {summary['trajectory_family_counts']}")
    print(f"success/failure: {summary['successes']}/{summary['failures']}")
    print(
        "eligible/quarantined: "
        f"{summary['eligible_episodes']}/{summary['quarantined_episodes']}"
    )
    print(f"eligible_contact_fraction: {summary['eligible_contact_fraction']:.6f}")
    print(f"catastrophic_episodes: {summary['catastrophic_episodes']}")
    print(
        "solver_spike_suspicious_episodes: "
        f"{summary['solver_spike_suspicious_episodes']}"
    )
    print(f"raw/eligible_samples: {summary['raw_samples']}/{summary['eligible_samples']}")
    print(f"runtime_seconds: {summary['runtime_seconds']:.3f}")
    print(f"collection_seed: {summary.get('collection_seed', collection_seed)}")
    print(f"split_seed: {summary.get('split_seed')}")
    print(f"episode_selection_mode: {summary.get('episode_selection_mode')}")
    print(f"attempts: {summary.get('attempts')}")
    print(f"validation: {summary['validation']}")
    print(f"training_data_valid: {raw_metadata.get('training_data_valid')}")
    print(f"training_data_valid_reason: {raw_metadata.get('training_data_valid_reason')}")
    if raw_metadata.get("training_data_valid") is False:
        print(
            "legacy_debug_only datasets are valid only for collection/label/audit smoke and are rejected for DINOv3 training."
        )
    if result.eligible_dataset is not None:
        shutil.copy2(result.eligible_dataset, scene_root / "eligible_residual_bc.npz")
        with np.load(scene_root / "eligible_residual_bc.npz", allow_pickle=False) as data:
            eligible_metadata = json.loads(str(data["metadata"]))
        eligible_metadata["source_run_dir"] = str(result.output_dir)
        eligible_metadata["source_collection_summary"] = str(result.collection_summary)
        eligible_metadata["source_episodes_csv"] = str(result.episode_csv)
        (scene_root / "label_metadata.json").write_text(
            json.dumps(eligible_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        scene_audit = compute_scene_audit(load_dataset(scene_root / "eligible_residual_bc.npz"))
        (scene_root / "inference_audit_summary.json").write_text(
            json.dumps(
                {
                    "scene": args.scenario,
                    "scene_root": str(scene_root),
                    "eligible_dataset": str(scene_root / "eligible_residual_bc.npz"),
                    "audit": scene_audit,
                    "collection_summary": summary,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"eligible_dataset: {scene_root / 'eligible_residual_bc.npz'}")
        print(f"inference_audit_summary: {scene_root / 'inference_audit_summary.json'}")
    else:
        print("eligible_dataset: <not built; run scripts/build_eligible_residual_bc_dataset.py on raw_collection.npz>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
