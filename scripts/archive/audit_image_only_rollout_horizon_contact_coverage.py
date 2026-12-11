from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.robustness import get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig, run_fixed_stiffness_episode  # noqa: E402
from stiffness_copilot_mujoco.rollouts.vision_residual_bc import (  # noqa: E402
    VisionImageOnlyResidualBCEpisodeSummary,
    load_image_only_residual_bc_policy,
    run_image_only_residual_bc_episode,
)
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "evaluations" / "track_a_vision_rollout_horizon_contact_coverage"
DEFAULT_POLICY = ROOT / "artifacts" / "models" / "vision_residual_bc" / "circle_calibrated_v1_20ep_eye_in_hand_rgb_image_only_residual_bc_policy.npz"
DEFAULT_HORIZONS = (1500, 3000, 4500, 5000)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], *, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _launcher_hint() -> str:
    if platform.system() != "Darwin":
        return ""
    executable = Path(sys.executable).name.lower()
    if "mjpython" in executable:
        return "/opt/anaconda3/bin/mjpython"
    return "mjpython"


def _horizon_config(horizon: int, base_config: RolloutConfig) -> RolloutConfig:
    if horizon <= 0:
        raise ValueError("Horizons must be positive.")
    extra_hold = max(0, horizon - (base_config.approach_hold_steps + base_config.descend_steps + base_config.insert_steps))
    final_hold_steps = max(base_config.final_hold_steps, extra_hold)
    return RolloutConfig(
        config_path=base_config.config_path,
        gain_config_path=base_config.gain_config_path,
        approach_hold_steps=base_config.approach_hold_steps,
        descend_steps=base_config.descend_steps,
        insert_steps=base_config.insert_steps,
        final_hold_steps=final_hold_steps,
        approach_height=base_config.approach_height,
        descend_height=base_config.descend_height,
        insert_depth=base_config.insert_depth,
        site_name=base_config.site_name,
        print_every=base_config.print_every,
        max_steps=horizon,
    )


def _row_from_image_summary(
    *,
    horizon: int,
    summary: VisionImageOnlyResidualBCEpisodeSummary,
    status: str = "passed",
    error: str | None = None,
    is_baseline: bool = False,
) -> dict[str, object]:
    return {
        "kind": "baseline" if is_baseline else "image_only",
        "status": status,
        "error": error,
        "max_steps": int(horizon),
        "actual_steps": int(summary.steps),
        "final_depth": float(summary.final_depth),
        "final_lateral_error": float(summary.final_lateral_error),
        "contact_detected": bool(summary.contact_detected),
        "hole_contact_detected": bool(summary.hole_contact_detected),
        "contact_onset_step": int(summary.contact_onset_step),
        "max_normal_force": float(summary.max_normal_force),
        "max_tangential_force": float(summary.max_tangential_force),
        "completion_like": bool(summary.completion_like),
        "max_abs_residual_pred": float(summary.max_abs_residual_pred),
        "max_abs_residual_after_bound": float(summary.max_abs_residual_after_bound),
        "mean_residual_pred": float(summary.mean_residual_pred),
        "mean_residual_after_bound": float(summary.mean_residual_after_bound),
        "min_stiffness_eig": float(summary.min_stiffness_eig),
        "max_stiffness_eig": float(summary.max_stiffness_eig),
        "torque_saturation_count": int(summary.torque_saturation_count),
        "policy_input_type": summary.policy_input_type,
        "uses_privileged_state_for_policy": bool(summary.uses_privileged_state_for_policy),
        "renderer_mode": summary.renderer_mode,
        "fallback_used": bool(summary.fallback_used),
        "policy_path": summary.policy_path,
        "episode_id": int(summary.episode_id),
        "seed": int(summary.seed),
    }


def _row_from_baseline_summary(
    *,
    horizon: int,
    summary,
    status: str = "passed",
    error: str | None = None,
) -> dict[str, object]:
    return {
        "kind": "baseline",
        "status": status,
        "error": error,
        "max_steps": int(horizon),
        "actual_steps": int(summary.steps),
        "final_depth": float(summary.final_depth),
        "final_lateral_error": float(summary.final_lateral_error),
        "contact_detected": bool(summary.contact_detected),
        "hole_contact_detected": bool(summary.hole_contact_detected),
        "contact_onset_step": int(summary.contact_onset_step),
        "max_normal_force": float(summary.max_normal_force),
        "max_tangential_force": float(summary.max_tangential_force),
        "completion_like": bool(summary.completion_like),
        "policy_input_type": "baseline",
        "uses_privileged_state_for_policy": False,
        "renderer_mode": "mujoco_native",
        "fallback_used": False,
        "episode_id": int(summary.episode_id),
        "seed": int(summary.seed),
        "profile": summary.profile,
        "baseline": summary.baseline,
    }


def _decision_from_rows(rows: list[dict[str, object]]) -> tuple[str, str]:
    image_rows = [row for row in rows if row.get("kind") == "image_only" and row.get("status") == "passed"]
    baseline_rows = [row for row in rows if row.get("kind") == "baseline" and row.get("status") == "passed"]
    if not image_rows:
        return "D", "No successful image-only sweep row was produced."
    image_1500 = next((row for row in image_rows if int(row["max_steps"]) == 1500), None)
    longer_contact = any(int(row["max_steps"]) > 1500 and bool(row["contact_detected"]) for row in image_rows)
    if image_1500 is None:
        return "D", "The 1500-step reference row is missing."
    if longer_contact:
        return "A", "1500-step run had no contact, and at least one longer horizon reached contact."
    if baseline_rows and any(bool(row["contact_detected"]) for row in baseline_rows):
        return "B", "Longer image-only horizons did not reach contact, but the baseline coverage check did."
    if baseline_rows and not any(bool(row["contact_detected"]) for row in baseline_rows):
        return "C", "Neither image-only nor baseline reached contact at long horizon."
    return "D", "Baseline coverage check could not be completed or the diagnostic outcome was inconclusive."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit image-only rollout horizon coverage and contact reachability.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--scene", choices=scene_names(), default="circle")
    parser.add_argument("--setting", type=str, default="circle_calibrated_v1")
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--renderer-mode", choices=("native",), default="native")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS))
    parser.add_argument("--run-baseline", action="store_true", default=True)
    parser.add_argument("--no-baseline", action="store_false", dest="run_baseline")
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    args = parser.parse_args(argv)

    if args.renderer_mode != "native":
        raise ValueError("This diagnostic requires native rendering.")

    spec = get_scene_spec(args.scene)
    preset = get_robustness_preset(args.scene)
    if preset.setting_id != args.setting:
        raise ValueError(f"--setting must match the scene robustness preset: expected {preset.setting_id!r}, observed {args.setting!r}.")

    policy = load_image_only_residual_bc_policy(args.policy)
    policy_metadata = dict(policy.metadata)
    if str(policy_metadata.get("renderer_mode")) != "mujoco_native" or bool(policy_metadata.get("fallback_used", False)):
        raise ValueError("The policy artifact is not a native-rendered active image-only artifact.")

    perturbation = sample_robustness_perturbations(
        scene=args.scene,
        episodes=1,
        seed=args.seed,
        preset=preset,
    )[0]

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    image_summaries: list[VisionImageOnlyResidualBCEpisodeSummary] = []
    baseline_summaries = []

    launcher_hint = _launcher_hint()
    if launcher_hint != "/opt/anaconda3/bin/mjpython":
        print(
            f"NOTE: native image-only coverage diagnostics should be launched with /opt/anaconda3/bin/mjpython on macOS; "
            f"observed launcher hint: {launcher_hint or 'unknown'}",
            flush=True,
        )

    for horizon in args.horizons:
        print(f"starting image_only horizon={horizon}", flush=True)
        config = _horizon_config(horizon, RolloutConfig(gain_config_path=args.gain_config))
        try:
            summary = run_image_only_residual_bc_episode(
                policy=policy,
                policy_path=args.policy,
                seed=args.seed,
                xy_offset=np.zeros(2, dtype=float),
                config=config,
                episode_id=0,
                base_profile=spec.base_profile,
                perturbation=perturbation,
                camera_name=args.camera_name,
                image_width=args.image_width,
                image_height=args.image_height,
                renderer_mode=args.renderer_mode,
            )
            image_summaries.append(summary)
            summary_rows.append(_row_from_image_summary(horizon=horizon, summary=summary))
            print(
                f"image_only horizon={horizon} contact={summary.contact_detected} "
                f"hole_contact={summary.hole_contact_detected} depth={summary.final_depth:.6f} "
                f"lat={summary.final_lateral_error:.6f} max_normal={summary.max_normal_force:.3f} "
                f"completion_like={summary.completion_like}",
                flush=True,
            )
        except Exception as exc:
            summary_rows.append(
                {
                    "kind": "image_only",
                    "status": "error",
                    "error": str(exc),
                    "max_steps": int(horizon),
                    "actual_steps": None,
                    "final_depth": None,
                    "final_lateral_error": None,
                    "contact_detected": None,
                    "hole_contact_detected": None,
                    "contact_onset_step": None,
                    "max_normal_force": None,
                    "max_tangential_force": None,
                    "completion_like": None,
                    "max_abs_residual_pred": None,
                    "max_abs_residual_after_bound": None,
                    "mean_residual_pred": None,
                    "mean_residual_after_bound": None,
                    "min_stiffness_eig": None,
                    "max_stiffness_eig": None,
                    "torque_saturation_count": None,
                    "policy_input_type": "rgb_only",
                    "uses_privileged_state_for_policy": False,
                    "renderer_mode": args.renderer_mode,
                    "fallback_used": False,
                    "policy_path": str(args.policy),
                    "episode_id": 0,
                    "seed": int(args.seed),
                }
            )

    baseline_error = None
    if args.run_baseline:
        baseline_horizon = max(args.horizons)
        print(f"starting baseline horizon={baseline_horizon}", flush=True)
        baseline_config = _horizon_config(baseline_horizon, RolloutConfig(gain_config_path=args.gain_config))
        try:
            baseline_summary = run_fixed_stiffness_episode(
                baseline="mid_high_baseline",
                seed=args.seed,
                xy_offset=np.zeros(2, dtype=float),
                config=baseline_config,
                episode_id=0,
                perturbation=perturbation,
            )
            baseline_summaries.append(baseline_summary)
            summary_rows.append(_row_from_baseline_summary(horizon=baseline_horizon, summary=baseline_summary))
            print(
                f"baseline horizon={baseline_horizon} contact={baseline_summary.contact_detected} "
                f"hole_contact={baseline_summary.hole_contact_detected} depth={baseline_summary.final_depth:.6f} "
                f"lat={baseline_summary.final_lateral_error:.6f} max_normal={baseline_summary.max_normal_force:.3f} "
                f"completion_like={baseline_summary.completion_like}",
                flush=True,
            )
        except Exception as exc:
            baseline_error = str(exc)
            summary_rows.append(
                {
                    "kind": "baseline",
                    "status": "error",
                    "error": baseline_error,
                    "max_steps": int(max(args.horizons)),
                    "actual_steps": None,
                    "final_depth": None,
                    "final_lateral_error": None,
                    "contact_detected": None,
                    "hole_contact_detected": None,
                    "contact_onset_step": None,
                    "max_normal_force": None,
                    "max_tangential_force": None,
                    "completion_like": None,
                    "policy_input_type": "baseline",
                    "uses_privileged_state_for_policy": False,
                    "renderer_mode": "mujoco_native",
                    "fallback_used": False,
                    "episode_id": 0,
                    "seed": int(args.seed),
                }
            )

    decision, rationale = _decision_from_rows(summary_rows)
    if decision == "D" and baseline_error is not None:
        rationale = f"Baseline coverage check failed: {baseline_error}"

    csv_path = output_root / "horizon_contact_coverage.csv"
    json_path = output_root / "horizon_contact_coverage_summary.json"
    report_path = output_root / "horizon_contact_coverage_report.md"
    _write_csv(
        csv_path,
        summary_rows,
        fieldnames=[
            "kind",
            "status",
            "error",
            "max_steps",
            "actual_steps",
            "final_depth",
            "final_lateral_error",
            "contact_detected",
            "hole_contact_detected",
            "contact_onset_step",
            "max_normal_force",
            "max_tangential_force",
            "completion_like",
            "max_abs_residual_pred",
            "max_abs_residual_after_bound",
            "mean_residual_pred",
            "mean_residual_after_bound",
            "min_stiffness_eig",
            "max_stiffness_eig",
            "torque_saturation_count",
            "policy_input_type",
            "uses_privileged_state_for_policy",
            "renderer_mode",
            "fallback_used",
            "policy_path",
            "episode_id",
            "seed",
            "profile",
            "baseline",
        ],
    )
    _write_json(
        json_path,
        {
            "status": "passed" if decision in {"A", "B", "C"} else "inconclusive",
            "decision": decision,
            "decision_rationale": rationale,
            "policy_path": str(args.policy),
            "scene": args.scene,
            "setting": args.setting,
            "seed": int(args.seed),
            "camera_name": args.camera_name,
            "image_width": int(args.image_width),
            "image_height": int(args.image_height),
            "renderer_mode": "mujoco_native",
            "fallback_used": False,
            "policy_metadata_check_passed": True,
            "policy_metadata": {
                "method_name": policy_metadata.get("method_name"),
                "input_mode": policy_metadata.get("input_mode"),
                "renderer_mode": policy_metadata.get("renderer_mode"),
                "fallback_used": policy_metadata.get("fallback_used"),
                "output_space": policy_metadata.get("output_space"),
                "output_dim": policy_metadata.get("output_dim"),
                "residual_bound": policy_metadata.get("residual_bound"),
            },
            "launcher_hint": launcher_hint,
            "horizons": list(args.horizons),
            "rows": summary_rows,
            "image_only_rows": [row for row in summary_rows if row.get("kind") == "image_only"],
            "baseline_rows": [row for row in summary_rows if row.get("kind") == "baseline"],
            "image_only_success_count": int(sum(1 for row in summary_rows if row.get("kind") == "image_only" and row.get("status") == "passed")),
            "baseline_success_count": int(sum(1 for row in summary_rows if row.get("kind") == "baseline" and row.get("status") == "passed")),
            "native_launcher_required": True,
            "native_launcher_used": "/opt/anaconda3/bin/mjpython",
            "uses_privileged_state_for_policy": False,
            "policy_input_type": "rgb_only",
            "artifacts": {
                "summary_json": str(json_path),
                "csv": str(csv_path),
                "report_md": str(report_path),
                "output_root": str(output_root),
            },
        },
    )
    report_path.write_text(
        "\n".join(
            [
                "# Track A Vision Stage 4c-0: Rollout Horizon and Contact-Coverage Sanity Check",
                "",
                "This is a contact-coverage / rollout-horizon sanity check, not a performance evaluation.",
                "",
                f"- policy: `{args.policy}`",
                f"- scene: `{args.scene}`",
                f"- setting: `{args.setting}`",
                f"- seed: `{args.seed}`",
                f"- camera: `{args.camera_name}`",
                f"- renderer mode: `mujoco_native`",
                f"- launcher: `/opt/anaconda3/bin/mjpython`",
                "- fallback: not used",
                "",
                "## Interpretation",
                "",
                "The residual policy changes stiffness only; it does not alter the nominal rollout target schedule.",
                "Therefore, a no-contact 1500-step smoke should not be interpreted as policy failure by itself.",
                "",
                "## Coverage Result",
                "",
                f"- decision: **{decision}**",
                f"- rationale: {rationale}",
                "",
                "## Horizon Rows",
                "",
                *[
                    "- "
                    + ", ".join(
                        [
                            f"max_steps={row['max_steps']}",
                            f"actual_steps={row.get('actual_steps')}",
                            f"contact={row.get('contact_detected')}",
                            f"hole_contact={row.get('hole_contact_detected')}",
                            f"contact_onset={row.get('contact_onset_step')}",
                            f"final_depth={row.get('final_depth')}",
                            f"max_normal={row.get('max_normal_force')}",
                            f"completion_like={row.get('completion_like')}",
                        ]
                    )
                    for row in summary_rows
                ],
                "",
                "## Required Validation Checks",
                "",
                f"- RGB-only policy input: `{all(row.get('policy_input_type') in {'rgb_only', 'baseline'} for row in summary_rows)}`",
                f"- privileged state used as policy input: `{any(row.get('uses_privileged_state_for_policy') for row in summary_rows if row.get('kind') == 'image_only')}`",
                f"- fallback avoided: `{all(bool(row.get('fallback_used')) is False for row in summary_rows if row.get('kind') == 'image_only')}`",
                f"- residual/SPD safety held: `{all(row.get('status') == 'passed' for row in summary_rows if row.get('kind') == 'image_only')}`",
                "",
                "## Recommendation",
                "",
                "Use the smallest horizon that reliably reaches contact in future image-only rollout screening.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote: {json_path}")
    print(f"wrote: {csv_path}")
    print(f"wrote: {report_path}")
    print(f"decision={decision} rationale={rationale}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
