from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.open_loop_residual_dataset import collect_randomized_open_loop_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.robustness import CONTROLLED_CONTACT_PROFILE_CANDIDATES, ControlledContactProfile  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_global_hole_fixed_contact_calibration"
GENERIC_PROFILE_NAME = "circle_calibrated_v1_global_hole_fixed_contact"
ORDERED_CANDIDATES = [
    "circle_calibrated_v1_global_hole_fixed_contact_light",
    "circle_calibrated_v1_global_hole_fixed_contact_medium",
    "circle_calibrated_v1_global_hole_fixed_contact_strong",
]


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_episode_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_float(row: dict[str, str], key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        return float("nan")
    return float(value)


def _parse_int(row: dict[str, str], key: str) -> int:
    value = row.get(key)
    if value in (None, ""):
        return 0
    return int(float(value))


def _parse_bool(row: dict[str, str], key: str) -> bool:
    value = row.get(key)
    if value in (None, ""):
        return False
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return bool(int(float(normalized)))


def _candidate_payload(
    *,
    candidate_name: str,
    profile: ControlledContactProfile,
    output_dir: Path,
    episode_rows: list[dict[str, str]],
    summary: dict[str, object],
    seed: int,
    episodes: int,
) -> dict[str, object]:
    full_step_forces = np.array([_parse_float(row, "full_step_max_force") for row in episode_rows], dtype=float)
    final_depths = np.array([_parse_float(row, "final_depth") for row in episode_rows], dtype=float)
    final_lateral = np.array([_parse_float(row, "final_lateral_error") for row in episode_rows], dtype=float)
    contact_counts = np.array([_parse_int(row, "contact_count") for row in episode_rows], dtype=int)
    successes = np.array([_parse_bool(row, "success") for row in episode_rows], dtype=bool)
    xy_x = np.array([_parse_float(row, "perturbation_hole_x") for row in episode_rows], dtype=float)
    xy_y = np.array([_parse_float(row, "perturbation_hole_y") for row in episode_rows], dtype=float)
    radii = np.sqrt(np.square(xy_x) + np.square(xy_y))
    contact_fraction = float(summary.get("eligible_contact_fraction", 0.0))
    catastrophic = int(summary.get("catastrophic_episodes", 0))
    solver_spike_suspicious = int(summary.get("solver_spike_suspicious_episodes", 0))
    return {
        "candidate_name": candidate_name,
        "profile_name": profile.profile_name,
        "contact_condition_name": profile.contact_condition_name,
        "seed": int(seed),
        "episodes": int(episodes),
        "output_dir": str(output_dir),
        "raw_dataset": str(summary.get("raw_dataset")),
        "eligible_dataset": str(summary.get("eligible_dataset")),
        "success_count": int(np.sum(successes)),
        "failure_count": int(np.sum(~successes)),
        "contact_fraction": contact_fraction,
        "hole_contact_detected_count": int(np.sum(contact_counts > 0)),
        "max_normal_force": float(np.max(full_step_forces)),
        "p95_normal_force": float(np.quantile(full_step_forces, 0.95)),
        "p99_normal_force": float(np.quantile(full_step_forces, 0.99)),
        "catastrophic_episodes": catastrophic,
        "solver_spike_suspicious_episodes": solver_spike_suspicious,
        "mean_final_depth": float(np.mean(final_depths)),
        "mean_lateral_error": float(np.mean(final_lateral)),
        "trajectory_family_counts": summary.get("trajectory_family_counts"),
        "hole_xy_offset_range": {
            "x_min": float(np.min(xy_x)),
            "x_max": float(np.max(xy_x)),
            "y_min": float(np.min(xy_y)),
            "y_max": float(np.max(xy_y)),
            "radius_max": float(np.max(radii)),
        },
        "pass_core": bool(
            contact_fraction >= 0.10
            and catastrophic == 0
            and solver_spike_suspicious == 0
            and float(np.max(full_step_forces)) > 0.0
            and int(np.sum(contact_counts > 0)) > 0
        ),
        "pass_preferred": bool(0 < int(np.sum(successes)) < episodes),
        "summary_path": str(output_dir / "collection_summary.json"),
        "episode_csv": str(output_dir / "episodes.csv"),
    }


def _widen_profile(profile: ControlledContactProfile, factor: float) -> ControlledContactProfile:
    return replace(
        profile,
        hole_xy_radius=float(profile.hole_xy_radius * factor),
        teleop_noise_xy_amplitude=float(profile.teleop_noise_xy_amplitude * factor),
        clearance_delta=float(profile.clearance_delta * factor),
        friction_scale=float(min(profile.friction_scale * factor, 1.5)),
        peg_tilt_x=float(profile.peg_tilt_x * factor),
        peg_tilt_y=float(profile.peg_tilt_y * factor),
    )


def _run_sweep(
    *,
    output_root: Path,
    seed: int,
    episodes: int,
    hole_xy_radius: float | None,
    image_width: int,
    image_height: int,
    camera_name: str,
    sample_stride: int,
    image_stride: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, candidate_name in enumerate(ORDERED_CANDIDATES):
        candidate = CONTROLLED_CONTACT_PROFILE_CANDIDATES[candidate_name]
        if hole_xy_radius is not None:
            candidate = replace(candidate, hole_xy_radius=float(hole_xy_radius))
        result = collect_randomized_open_loop_residual_dataset(
            episodes=episodes,
            seed=seed + index * 1000,
            output_root=output_root / candidate_name,
            sample_stride=sample_stride,
            save_rgb=True,
            camera_name=camera_name,
            image_width=image_width,
            image_height=image_height,
            image_stride=image_stride,
            renderer_mode="native",
            profile_name=GENERIC_PROFILE_NAME,
            controlled_contact_profile=candidate,
        )
        summary = json.loads(result.collection_summary.read_text(encoding="utf-8"))
        episode_rows = _read_episode_rows(result.episode_csv)
        rows.append(
            _candidate_payload(
                candidate_name=candidate_name,
                profile=candidate,
                output_dir=result.output_dir,
                episode_rows=episode_rows,
                summary=summary,
                seed=seed + index * 1000,
                episodes=episodes,
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate the fixed contact-generation condition for the native image-only Track A pipeline.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=3200)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--sample-stride", type=int, default=50)
    parser.add_argument("--image-stride", type=int, default=50)
    parser.add_argument("--hole-xy-radius", type=float, default=0.02)
    args = parser.parse_args(argv)

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive.")
    if args.sample_stride <= 0 or args.image_stride <= 0:
        raise ValueError("--sample-stride and --image-stride must be positive.")
    if args.sample_stride % args.image_stride != 0:
        raise ValueError("--image-stride must evenly divide --sample-stride.")

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    sweep_rows = _run_sweep(
        output_root=output_root,
        seed=args.seed,
        episodes=args.episodes,
        hole_xy_radius=args.hole_xy_radius,
        image_width=args.image_width,
        image_height=args.image_height,
        camera_name=args.camera_name,
        sample_stride=args.sample_stride,
        image_stride=args.image_stride,
    )
    selected = next((row for row in sweep_rows if row["pass_core"]), None)
    widened = False
    if selected is None:
        widened = True
        widened_rows: list[dict[str, object]] = []
        for row in sweep_rows:
            candidate = CONTROLLED_CONTACT_PROFILE_CANDIDATES[row["candidate_name"]]
            widened_candidate = _widen_profile(candidate, factor=1.25)
            result = collect_randomized_open_loop_residual_dataset(
                episodes=args.episodes,
                seed=args.seed + 5000 + len(widened_rows) * 1000,
                output_root=output_root / f"{row['candidate_name']}_widened",
                sample_stride=args.sample_stride,
                save_rgb=True,
                camera_name=args.camera_name,
                image_width=args.image_width,
                image_height=args.image_height,
                image_stride=args.image_stride,
                renderer_mode="native",
                profile_name=GENERIC_PROFILE_NAME,
                controlled_contact_profile=widened_candidate,
            )
            summary = json.loads(result.collection_summary.read_text(encoding="utf-8"))
            episode_rows = _read_episode_rows(result.episode_csv)
            widened_rows.append(
                _candidate_payload(
                    candidate_name=f"{row['candidate_name']}_widened",
                    profile=widened_candidate,
                    output_dir=result.output_dir,
                    episode_rows=episode_rows,
                    summary=summary,
                    seed=args.seed + 5000 + len(widened_rows) * 1000,
                    episodes=args.episodes,
                )
            )
        sweep_rows.extend(widened_rows)
        selected = next((row for row in widened_rows if row["pass_core"]), None)

    summary_payload = {
        "status": "passed" if selected is not None else "failed",
        "seed": int(args.seed),
        "episodes": int(args.episodes),
        "camera_name": args.camera_name,
        "image_width": int(args.image_width),
        "image_height": int(args.image_height),
        "sample_stride": int(args.sample_stride),
        "image_stride": int(args.image_stride),
        "native_launcher_required": "/opt/anaconda3/bin/mjpython",
        "profile_name": GENERIC_PROFILE_NAME,
        "hole_xy_radius_requested": float(args.hole_xy_radius),
        "widened_once": widened,
        "selected_candidate_name": None if selected is None else selected["candidate_name"],
        "selected_candidate": selected,
        "candidates": sweep_rows,
    }

    csv_rows = [
        {
            "candidate_name": row["candidate_name"],
            "contact_condition_name": row.get("contact_condition_name"),
            "profile_name": row.get("profile_name"),
            "seed": row.get("seed"),
            "episodes": row.get("episodes"),
            "contact_fraction": row.get("contact_fraction"),
            "hole_contact_detected_count": row.get("hole_contact_detected_count"),
            "max_normal_force": row.get("max_normal_force"),
            "p95_normal_force": row.get("p95_normal_force"),
            "p99_normal_force": row.get("p99_normal_force"),
            "catastrophic_episodes": row.get("catastrophic_episodes"),
            "solver_spike_suspicious_episodes": row.get("solver_spike_suspicious_episodes"),
            "mean_final_depth": row.get("mean_final_depth"),
            "mean_lateral_error": row.get("mean_lateral_error"),
            "pass_core": row.get("pass_core"),
            "pass_preferred": row.get("pass_preferred"),
            "output_dir": row.get("output_dir"),
        }
        for row in sweep_rows
    ]
    with (output_root / "global_hole_fixed_contact_calibration.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
        writer.writeheader()
        writer.writerows(csv_rows)

    _write_json(output_root / "global_hole_fixed_contact_calibration_summary.json", summary_payload)
    report_lines = [
        "# Track A Global-Hole Fixed-Contact Calibration",
        "",
        "- purpose: native-only calibration of fixed contact-generation parameters",
        "- not a performance evaluation",
        f"- native launcher required: /opt/anaconda3/bin/mjpython",
        f"- profile_name: {GENERIC_PROFILE_NAME}",
        f"- selected_candidate: {None if selected is None else selected['candidate_name']}",
        f"- widened_once: {widened}",
        "",
        "The diagnostic swept the requested fixed-contact candidates under native MuJoCo rendering,",
        "with hole placement interpreted as global object placement on the table.",
        "A pass requires nontrivial contact coverage without catastrophic solver spikes.",
    ]
    if selected is None:
        report_lines.append("")
        report_lines.append("No candidate passed after the widened rerun; stop and inspect the setup.")
    else:
        report_lines.append("")
        report_lines.append(f"Selected candidate: {selected['candidate_name']}")
        report_lines.append(f"contact_fraction: {selected['contact_fraction']:.6f}")
        report_lines.append(f"max_normal_force: {selected['max_normal_force']:.6f}")
        report_lines.append(f"p95_normal_force: {selected['p95_normal_force']:.6f}")
        report_lines.append(f"p99_normal_force: {selected['p99_normal_force']:.6f}")
    (output_root / "global_hole_fixed_contact_calibration_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary_payload, indent=2, sort_keys=True))
    return 0 if selected is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
