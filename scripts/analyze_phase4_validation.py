from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.phase4_schema import VALIDATION_PHASES, validate_phase4_trace_arrays


IMPEDANCE_MAX_TORQUE_COL = 56
IMPEDANCE_SATURATION_COL = 57


def _load_summaries(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "summary.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def _phase_name(phase_id: int) -> str:
    if 0 <= phase_id < len(VALIDATION_PHASES):
        return VALIDATION_PHASES[phase_id]
    return f"unknown_{phase_id}"


def analyze_case(run_dir: Path, summary: dict) -> dict:
    case_name = str(summary["case_name"])
    with np.load(run_dir / f"{case_name}.npz") as data:
        arrays = dict(data)
    validate_phase4_trace_arrays(arrays, summary)

    info = arrays["info"]
    impedance = arrays["impedance"]
    phase = arrays["phase"]
    time = arrays["time"]

    depth = info[:, 0]
    lateral = info[:, 1]
    normal = info[:, 6]
    hole_contact = info[:, 5] > 0
    contact = info[:, 4] > 0
    max_torque_trace = impedance[:, IMPEDANCE_MAX_TORQUE_COL]
    saturation = impedance[:, IMPEDANCE_SATURATION_COL] > 0.5

    onset_step = int(summary["contact_onset_step"])
    if onset_step >= 0:
        contact_onset_depth = float(depth[onset_step])
        contact_onset_lateral = float(lateral[onset_step])
        contact_onset_phase = _phase_name(int(phase[onset_step]))
        depth_progress_after_contact = float(np.max(depth[onset_step:]) - depth[onset_step])
        mean_normal_during_contact = float(np.mean(normal[contact])) if np.any(contact) else 0.0
        mean_normal_during_hole_contact = float(np.mean(normal[hole_contact])) if np.any(hole_contact) else 0.0
        contact_duration_steps = int(np.count_nonzero(contact))
        hole_contact_duration_steps = int(np.count_nonzero(hole_contact))
    else:
        contact_onset_depth = float("nan")
        contact_onset_lateral = float("nan")
        contact_onset_phase = "none"
        depth_progress_after_contact = 0.0
        mean_normal_during_contact = 0.0
        mean_normal_during_hole_contact = 0.0
        contact_duration_steps = 0
        hole_contact_duration_steps = 0

    return {
        "case_name": case_name,
        "gain_profile": str(summary.get("gain_profile", "unknown")),
        "xy_offset_norm": float(np.linalg.norm(np.asarray(summary["xy_offset"], dtype=float))),
        "steps": int(summary["steps"]),
        "termination_reason": summary["termination_reason"],
        "final_depth": float(summary["final_depth"]),
        "final_lateral_error": float(summary["final_lateral_error"]),
        "contact_detected": bool(summary["contact_detected"]),
        "hole_contact_detected": bool(summary["hole_contact_detected"]),
        "contact_onset_step": onset_step,
        "contact_onset_time": float(time[onset_step]) if onset_step >= 0 else -1.0,
        "contact_onset_phase": contact_onset_phase,
        "contact_onset_depth": contact_onset_depth,
        "contact_onset_lateral": contact_onset_lateral,
        "contact_duration_steps": contact_duration_steps,
        "hole_contact_duration_steps": hole_contact_duration_steps,
        "max_depth": float(np.max(depth)),
        "depth_progress_after_contact": depth_progress_after_contact,
        "max_normal_force": float(np.max(normal)),
        "mean_normal_during_contact": mean_normal_during_contact,
        "mean_normal_during_hole_contact": mean_normal_during_hole_contact,
        "max_abs_commanded_torque": float(np.max(max_torque_trace)),
        "torque_saturation_count": int(np.count_nonzero(saturation)),
        "jam_detected": bool(summary["jam_detected"]),
        "jam_onset_step": int(summary["jam_onset_step"]),
    }


def analyze_run(run_dir: Path) -> list[dict]:
    rows = _load_summaries(run_dir)
    analyses = [analyze_case(run_dir, row) for row in rows]
    output_path = run_dir / "analysis.json"
    output_path.write_text(json.dumps(analyses, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("Phase 4 validation analysis")
    print(f"  run_dir: {run_dir}")
    print(f"  cases: {len(analyses)}")
    print(f"  contact_cases: {sum(item['contact_detected'] for item in analyses)}")
    print(f"  hole_contact_cases: {sum(item['hole_contact_detected'] for item in analyses)}")
    print(f"  torque_saturation_cases: {sum(item['torque_saturation_count'] > 0 for item in analyses)}")
    print(f"  jam_cases: {sum(item['jam_detected'] for item in analyses)}")

    for item in analyses:
        print(f"\n{item['case_name']} ({item['gain_profile']})")
        print(f"  offset_norm: {item['xy_offset_norm']:.6f}")
        print(f"  contact: {item['contact_detected']} hole_contact: {item['hole_contact_detected']}")
        print(f"  contact_onset: step={item['contact_onset_step']} phase={item['contact_onset_phase']} depth={item['contact_onset_depth']:.6f}")
        print(f"  final_depth: {item['final_depth']:.6f}")
        print(f"  final_lateral: {item['final_lateral_error']:.6f}")
        print(f"  depth_progress_after_contact: {item['depth_progress_after_contact']:.6f}")
        print(f"  max_normal_force: {item['max_normal_force']:.6f}")
        print(f"  mean_normal_during_hole_contact: {item['mean_normal_during_hole_contact']:.6f}")
        print(f"  max_abs_commanded_torque: {item['max_abs_commanded_torque']:.6f}")
        print(f"  torque_saturation_count: {item['torque_saturation_count']}")
        print(f"  jam_detected: {item['jam_detected']}")

    print(f"\nwrote: {output_path}")
    return analyses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Phase 4 fixed-impedance validation traces.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    analyze_run(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
