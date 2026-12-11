from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_ROOT = (
    ROOT
    / "artifacts"
    / "evaluations"
    / "track_a_circle_calibrated_v1_open_loop_pilot"
    / "development"
)
OUTPUT_ROOT = (
    ROOT
    / "artifacts"
    / "evaluations"
    / "track_a_circle_calibrated_v1_open_loop_pilot"
    / "screening"
)
RUNS = {
    "old_residual_bc": DEVELOPMENT_ROOT / "old_residual_bc_seed9000_20ep_dev",
    "uniform_1x64": DEVELOPMENT_ROOT / "uniform_1x64_seed9000_20ep_dev",
    "uniform_2x64": DEVELOPMENT_ROOT / "uniform_2x64_seed9000_20ep_dev",
}
METHOD = "residual_bc"

SUMMARY_METRICS = (
    "success_rate",
    "low_force_success_rate",
    "catastrophic_count",
    "bad_case_count",
    "contact_only_p95_force_mean",
    "contact_only_p99_force_mean",
    "all_step_p95_force_mean",
    "all_step_p99_force_mean",
    "filtered_max_force_short_window_mean",
    "filtered_max_force_long_window_mean",
    "high_force_duration_mean",
    "high_force_fraction_mean",
    "raw_max_force_mean",
    "raw_max_force_p95",
    "raw_max_force_p99",
    "final_depth_mean",
)

BASE_COMPARISON_FIELDS = (
    "episode_id",
    "success",
    "low_force_success",
    "raw_max_force",
    "contact_only_p95_force",
    "contact_only_p99_force",
    "filtered_max_force_short_window",
    "filtered_max_force_long_window",
    "final_depth",
    "final_lateral_error",
    "torque_saturation_count",
    "initial_perturbation",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _percent_change(value: float, reference: float) -> float | None:
    if abs(reference) < 1e-12:
        return None
    return float((value - reference) / reference)


def _selected(row: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {field: row.get(field) for field in fields}


def analyze() -> dict[str, Any]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}
    rows_by_run: dict[str, list[dict[str, Any]]] = {}
    for name, run_dir in RUNS.items():
        summaries[name] = json.loads((run_dir / "shared_summary.json").read_text())
        rows_by_run[name] = _read_jsonl(run_dir / "episode_metrics.jsonl")

    base_rows = {
        name: sorted(
            (row for row in rows if row["method"] == "base"),
            key=lambda row: int(row["episode_id"]),
        )
        for name, rows in rows_by_run.items()
    }
    residual_rows = {
        name: {
            int(row["episode_id"]): row
            for row in rows
            if row["method"] == METHOD
        }
        for name, rows in rows_by_run.items()
    }
    base_reference = base_rows["old_residual_bc"]
    base_match = {
        name: all(
            _selected(left, BASE_COMPARISON_FIELDS)
            == _selected(right, BASE_COMPARISON_FIELDS)
            for left, right in zip(base_reference, rows, strict=True)
        )
        for name, rows in base_rows.items()
    }

    old_summary = summaries["old_residual_bc"]["by_method"][METHOD]
    comparison: dict[str, Any] = {}
    episode_rows: list[dict[str, Any]] = []
    spike_rows: list[dict[str, Any]] = []
    for name in RUNS:
        method_summary = summaries[name]["by_method"][METHOD]
        metrics = {metric: method_summary.get(metric) for metric in SUMMARY_METRICS}
        deltas = {}
        for metric in SUMMARY_METRICS:
            value = method_summary.get(metric)
            reference = old_summary.get(metric)
            if isinstance(value, (int, float)) and isinstance(reference, (int, float)):
                deltas[metric] = {
                    "absolute": float(value - reference),
                    "relative": _percent_change(float(value), float(reference)),
                }

        residual_only_catastrophic = []
        catastrophic_episode_ids = []
        residual_only_failures = []
        for episode_id, residual in residual_rows[name].items():
            base = base_rows[name][episode_id]
            old = residual_rows["old_residual_bc"][episode_id]
            if float(residual["raw_max_force"]) >= 1000.0:
                catastrophic_episode_ids.append(episode_id)
                if float(base["raw_max_force"]) < 1000.0:
                    residual_only_catastrophic.append(episode_id)
            if not residual["success"] and base["success"]:
                residual_only_failures.append(episode_id)
            row = {
                "run": name,
                "episode_id": episode_id,
                "base_success": base["success"],
                "residual_success": residual["success"],
                "old_residual_success": old["success"],
                "base_raw_max_force": base["raw_max_force"],
                "residual_raw_max_force": residual["raw_max_force"],
                "old_residual_raw_max_force": old["raw_max_force"],
                "residual_contact_p99": residual["contact_only_p99_force"],
                "old_residual_contact_p99": old["contact_only_p99_force"],
                "residual_filtered_short": residual["filtered_max_force_short_window"],
                "old_residual_filtered_short": old["filtered_max_force_short_window"],
                "residual_filtered_long": residual["filtered_max_force_long_window"],
                "old_residual_filtered_long": old["filtered_max_force_long_window"],
                "residual_action_norm": residual.get("residual_action_norm"),
                "max_residual_action_norm": residual.get("max_residual_action_norm"),
                "torque_saturation_count": residual.get("torque_saturation_count"),
                "final_depth": residual["final_depth"],
                "final_lateral_error": residual["final_lateral_error"],
            }
            episode_rows.append(row)
            if (
                float(residual["raw_max_force"]) >= 1000.0
                or float(old["raw_max_force"]) >= 1000.0
                or (not residual["success"] and base["success"])
            ):
                spike_rows.append(row)

        comparison[name] = {
            "metrics": metrics,
            "delta_vs_old": deltas,
            "catastrophic_episode_ids": catastrophic_episode_ids,
            "residual_only_catastrophic_episode_ids": residual_only_catastrophic,
            "residual_only_failure_episode_ids": residual_only_failures,
        }

    one = comparison["uniform_1x64"]
    two = comparison["uniform_2x64"]
    one_has_valid_improvement = any(
        (
            one["delta_vs_old"]["success_rate"]["absolute"] >= 0.05,
            one["delta_vs_old"]["low_force_success_rate"]["absolute"] >= 0.05,
            one["delta_vs_old"]["bad_case_count"]["absolute"] < 0,
            one["delta_vs_old"]["catastrophic_count"]["absolute"] < 0,
            one["delta_vs_old"]["contact_only_p99_force_mean"]["relative"] <= -0.10,
            one["delta_vs_old"]["filtered_max_force_short_window_mean"]["relative"] <= -0.10,
            one["delta_vs_old"]["filtered_max_force_long_window_mean"]["relative"] <= -0.10,
        )
    )
    two_force_tail_rejection = any(
        two["delta_vs_old"][metric]["relative"] is not None
        and two["delta_vs_old"][metric]["relative"] > 0.10
        for metric in (
            "filtered_max_force_short_window_mean",
            "filtered_max_force_long_window_mean",
        )
    )
    decisions = {
        "uniform_1x64": {
            "passes_development_screening": False,
            "reason": (
                "No qualifying improvement over the old residual BC. Success fell by 0.05, "
                "low-force success and catastrophic/bad-case counts were unchanged, and robust "
                "force metrics did not improve by 10%."
            ),
            "has_qualifying_improvement": bool(one_has_valid_improvement),
        },
        "uniform_2x64": {
            "passes_development_screening": False,
            "reason": (
                "Rejected for severe force-tail amplification in episode 11: filtered short/long "
                "means worsened by far more than 10%, raw force reached about 31 kN, and the "
                "residual action approached the component-wise bounds despite unchanged success."
            ),
            "force_tail_rejection": bool(two_force_tail_rejection),
        },
        "module": {
            "formal_seed_0_1_confirmation_allowed": False,
            "next_step": "Design a targeted second randomized open-loop batch; do not expand architecture.",
        },
    }

    result = {
        "runs": {name: str(path) for name, path in RUNS.items()},
        "validation": {
            "row_counts": {name: len(rows) for name, rows in rows_by_run.items()},
            "base_method_counts": {name: len(rows) for name, rows in base_rows.items()},
            "residual_method_counts": {
                name: len(rows) for name, rows in residual_rows.items()
            },
            "base_perturbations_and_metrics_identical": base_match,
        },
        "comparison": comparison,
        "decisions": decisions,
        "targeted_second_batch_basis": {
            "collect_now": False,
            "priority_state_regions": [
                "tight-clearance late-contact and failed-insertion states",
                "deep-insertion and end-hold contact states",
                "lateral-sweep and direct-insertion conflict-heavy states",
                "low-friction plus tilt combinations that can create late contact instability",
            ],
            "constraints": [
                "Do not reproduce exact seed-9000 episode perturbations.",
                "Keep trajectories open loop and quarantine solver-spike-suspicious episodes.",
                "Use the conflict table to set family/state quotas before choosing episode count.",
            ],
        },
    }

    (OUTPUT_ROOT / "development_comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for filename, rows in (
        ("development_episode_comparison.csv", episode_rows),
        ("representative_spike_index.csv", spike_rows),
    ):
        with (OUTPUT_ROOT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUTPUT_ROOT / "representative_spike_index.json").write_text(
        json.dumps(spike_rows, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    result = analyze()
    print(json.dumps(result["decisions"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
