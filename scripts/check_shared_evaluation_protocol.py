#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stiffness_copilot_mujoco.evaluation.bad_case_registry import (
    make_bad_case_record,
    write_bad_case_registry,
)
from stiffness_copilot_mujoco.evaluation.force_metrics import compute_force_metrics


def _case_solver_spike() -> tuple[str, list[float], list[bool], dict]:
    force = np.full(200, 10.0, dtype=float)
    force[90] = 5000.0
    contact = np.ones_like(force, dtype=bool)
    context = {
        "success": True,
        "low_force_success": False,
        "final_depth": 0.030,
        "depth_progress_around_peak": 0.004,
        "contact_duration_steps": 120,
        "contact_duration": 0.12,
        "action_jump_around_peak": 0.01,
        "residual_rate_around_peak": 0.02,
    }
    return "solver_spike_candidate", force.tolist(), contact.tolist(), context


def _case_physical_jamming() -> tuple[str, list[float], list[bool], dict]:
    force = np.full(200, 30.0, dtype=float)
    force[80:115] = 1300.0
    contact = np.zeros_like(force, dtype=bool)
    contact[50:170] = True
    context = {
        "success": False,
        "low_force_success": False,
        "final_depth": 0.011,
        "depth_progress_around_peak": 0.0001,
        "contact_duration_steps": 120,
        "contact_duration": 0.12,
        "action_jump_around_peak": 0.03,
        "residual_rate_around_peak": 0.04,
    }
    return "physical_jamming_candidate", force.tolist(), contact.tolist(), context


def _case_mixed_unclear() -> tuple[str, list[float], list[bool], dict]:
    force = np.full(200, 20.0, dtype=float)
    force[120] = 4500.0
    contact = np.ones_like(force, dtype=bool)
    context = {
        "success": False,
        "low_force_success": False,
        "final_depth": 0.006,
        "depth_progress_around_peak": -0.002,
        "contact_duration_steps": 90,
        "contact_duration": 0.09,
        "action_jump_around_peak": 0.25,
        "residual_rate_around_peak": 0.31,
        "rebound": True,
    }
    return "mixed_unclear", force.tolist(), contact.tolist(), context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/evaluations/shared_protocol_synthetic/bad_case_registry_examples.jsonl"),
        help="Path for synthetic bad-case registry records.",
    )
    args = parser.parse_args()

    cases = {
        "synthetic_solver_spike": _case_solver_spike(),
        "synthetic_physical_jamming": _case_physical_jamming(),
        "synthetic_mixed_unclear": _case_mixed_unclear(),
    }

    records = []
    checks = {}
    for episode_id, (name, (expected, force, contact, context)) in enumerate(cases.items()):
        metrics = compute_force_metrics(force, contact_mask=contact, dt=0.001)
        record = make_bad_case_record(
            run_id="shared_protocol_synthetic",
            method=name,
            track="diagnostic",
            policy_id=None,
            geometry="synthetic",
            setting_id="synthetic_v1",
            seed=0,
            episode_id=episode_id,
            metrics=metrics,
            trace_context=context,
            initial_perturbation={},
            notes="Synthetic validation case; no MuJoCo rollout was run.",
        )
        records.append(record)
        observed = str(record["automatic_classification"])
        checks[name] = {"expected": expected, "observed": observed, "passed": observed == expected}

    write_bad_case_registry(records, args.output)
    print(json.dumps({"output": str(args.output), "checks": checks}, indent=2, sort_keys=True))

    failed = [name for name, result in checks.items() if not result["passed"]]
    if failed:
        raise SystemExit(f"Unexpected classifications: {failed}")


if __name__ == "__main__":
    main()
