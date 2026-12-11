#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.evaluation.shared_protocol_adapter import (  # noqa: E402
    SharedEpisodeMetadata,
    write_shared_protocol_outputs,
)


def _trace(
    force: np.ndarray,
    contact: np.ndarray,
    depth: np.ndarray,
    *,
    rrl_like: bool = False,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    previous_action = np.zeros(3, dtype=float)
    for step, (normal_force, in_contact, insertion_depth) in enumerate(zip(force, contact, depth, strict=True)):
        action = np.array(
            [
                0.01 * np.sin(step / 17.0),
                0.01 * np.cos(step / 19.0),
                0.005 * np.sin(step / 23.0),
            ],
            dtype=float,
        )
        action_rate = float(np.linalg.norm(action - previous_action))
        previous_action = action
        row: dict[str, object] = {
            "step": step,
            "depth": float(insertion_depth),
            "lateral_error": 0.0005,
            "normal_force": float(normal_force),
            "contact": bool(in_contact),
        }
        if rrl_like:
            row.update(
                {
                    "action": [float(v) for v in action],
                    "action_rate": action_rate,
                    "residual_norm": float(np.linalg.norm(action)),
                    "bc_deviation": float(0.5 * np.linalg.norm(action)),
                }
            )
        else:
            row.update(
                {
                    "group_delta": [float(v) for v in action],
                    "theta_delta": [float(0.5 * v) for v in action],
                    "delta_norm": float(np.linalg.norm(action)),
                }
            )
        rows.append(row)
    return rows


def _episode(name: str, success: bool, force: np.ndarray, contact: np.ndarray, depth: np.ndarray, *, rrl_like: bool = False) -> dict[str, object]:
    return {
        "baseline": name,
        "depth_reached": success,
        "final_depth": float(depth[-1]),
        "final_lateral_error": 0.0005,
        "torque_saturation_count": 0,
        "perturbation": {"synthetic_case": name},
        "full_trace": _trace(force, contact, depth, rrl_like=rrl_like),
    }


def _cases() -> list[tuple[dict[str, object], SharedEpisodeMetadata, str | None]]:
    base_force = np.full(200, 10.0, dtype=float)
    base_contact = np.ones(200, dtype=bool)
    solver_force = base_force.copy()
    solver_force[90] = 5000.0
    solver_depth = np.linspace(0.0, 0.03, 200, dtype=float)

    jam_force = np.full(200, 30.0, dtype=float)
    jam_force[80:115] = 1300.0
    jam_contact = np.zeros(200, dtype=bool)
    jam_contact[50:170] = True
    jam_depth = np.concatenate([np.linspace(0.0, 0.011, 85), np.full(115, 0.011)])

    mixed_force = np.full(200, 20.0, dtype=float)
    mixed_force[120] = 4500.0
    mixed_contact = np.ones(200, dtype=bool)
    mixed_depth = np.concatenate([np.linspace(0.0, 0.018, 115), np.linspace(0.018, 0.006, 85)])

    rrl_force = np.full(200, 35.0, dtype=float)
    rrl_contact = np.ones(200, dtype=bool)
    rrl_depth = np.linspace(0.0, 0.03, 200, dtype=float)

    definitions = [
        (
            _episode("synthetic_solver_spike", True, solver_force, base_contact, solver_depth),
            SharedEpisodeMetadata(
                run_id="shared_protocol_integration_synthetic",
                method="synthetic_solver_spike",
                track="diagnostic",
                policy_id=None,
                geometry="synthetic",
                setting_id="synthetic_v1",
                seed=0,
                episode_id=0,
                initial_perturbation={"synthetic_case": "solver_spike"},
                notes="Synthetic integration validation; no MuJoCo rollout was run.",
            ),
            "solver_spike_candidate",
        ),
        (
            _episode("synthetic_physical_jamming", False, jam_force, jam_contact, jam_depth),
            SharedEpisodeMetadata(
                run_id="shared_protocol_integration_synthetic",
                method="synthetic_physical_jamming",
                track="diagnostic",
                policy_id=None,
                geometry="synthetic",
                setting_id="synthetic_v1",
                seed=0,
                episode_id=1,
                initial_perturbation={"synthetic_case": "physical_jamming"},
                notes="Synthetic integration validation; no MuJoCo rollout was run.",
            ),
            "physical_jamming_candidate",
        ),
        (
            _episode("synthetic_mixed_unclear", False, mixed_force, mixed_contact, mixed_depth),
            SharedEpisodeMetadata(
                run_id="shared_protocol_integration_synthetic",
                method="synthetic_mixed_unclear",
                track="diagnostic",
                policy_id=None,
                geometry="synthetic",
                setting_id="synthetic_v1",
                seed=0,
                episode_id=2,
                initial_perturbation={"synthetic_case": "mixed_unclear"},
                notes="Synthetic integration validation; no MuJoCo rollout was run.",
            ),
            "mixed_unclear",
        ),
        (
            _episode("synthetic_rrl_like_stable", True, rrl_force, rrl_contact, rrl_depth, rrl_like=True),
            SharedEpisodeMetadata(
                run_id="shared_protocol_integration_synthetic",
                method="synthetic_rrl_like_stable",
                track="track_b",
                policy_id="synthetic_rrl_like_policy",
                geometry="synthetic",
                setting_id="synthetic_v1",
                seed=0,
                episode_id=3,
                initial_perturbation={"synthetic_case": "rrl_like_stable"},
                notes="Synthetic RRL-like trace validation; no saved RRL policy was required.",
            ),
            None,
        ),
    ]
    return definitions


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate shared evaluation integration outputs with synthetic traces.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "evaluations" / "shared_protocol_integration" / "synthetic",
    )
    args = parser.parse_args(argv)

    cases = _cases()
    result = write_shared_protocol_outputs([(episode, metadata) for episode, metadata, _expected in cases], args.output_dir, dt=0.001)
    episode_metrics_path = Path(result["episode_metrics_path"])
    registry_path = Path(result["bad_case_registry_path"])
    summary_path = Path(result["shared_summary_path"])

    missing = [str(path) for path in (episode_metrics_path, registry_path, summary_path) if not path.exists()]
    if missing:
        raise SystemExit(f"Missing shared protocol outputs: {missing}")

    rows = _read_jsonl(episode_metrics_path)
    records = _read_jsonl(registry_path)
    if len(rows) != len(cases):
        raise SystemExit(f"Expected {len(cases)} episode metric rows, observed {len(rows)}")

    labels_by_method = {str(record.get("method")): str(record.get("automatic_classification")) for record in records}
    checks: dict[str, dict[str, object]] = {}
    for _episode_data, metadata, expected in cases:
        if expected is None:
            continue
        observed = labels_by_method.get(metadata.method)
        checks[metadata.method] = {"expected": expected, "observed": observed, "passed": observed == expected}

    rrl_rows = [row for row in rows if row.get("method") == "synthetic_rrl_like_stable"]
    rrl_ready = bool(rrl_rows and rrl_rows[0].get("track") == "track_b" and rrl_rows[0].get("residual_action_rate") is not None)
    checks["synthetic_rrl_like_schema"] = {"expected": "track_b row with residual action diagnostics", "observed": rrl_ready, "passed": rrl_ready}

    failed = [name for name, check in checks.items() if not bool(check["passed"])]
    print(json.dumps({"outputs": result, "checks": checks}, indent=2, sort_keys=True))
    if failed:
        raise SystemExit(f"Shared integration validation failed: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
