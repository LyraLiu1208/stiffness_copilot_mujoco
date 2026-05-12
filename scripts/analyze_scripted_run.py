from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PHASE_NAMES = ("approach", "align", "descend", "insert", "done")


def phase_name(phase_id: int) -> str:
    if 0 <= phase_id < len(PHASE_NAMES):
        return PHASE_NAMES[phase_id]
    return f"unknown_{phase_id}"


def analyze_run(run_dir: Path) -> None:
    rows = [json.loads(line) for line in (run_dir / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    regime = {
        "episodes": 0,
        "entered_insert": 0,
        "contact_in_insert": 0,
        "deep_contact": 0,
        "early_contact": 0,
    }

    for row in rows:
        data = np.load(run_dir / row["episode_file"])
        phases = data["phase"]
        info = data["info"]
        entered_insert = bool(np.any(phases == 3))
        onset_step = int(row["contact_onset_step"])
        onset_phase = "none" if onset_step < 0 else phase_name(int(phases[onset_step]))
        max_depth = float(np.max(info[:, 0]))
        max_normal_force = float(np.max(info[:, 6]))
        deep_contact = row["contact_detected"] and max_depth >= 0.03
        early_contact = onset_phase in ("approach", "align", "descend")

        row = dict(row)
        row["entered_insert"] = entered_insert
        row["contact_onset_phase"] = onset_phase
        row["max_depth"] = max_depth
        row["max_normal_force_from_npz"] = max_normal_force
        row["deep_contact"] = deep_contact
        row["early_contact"] = early_contact
        by_scenario[row["scenario"]].append(row)

        regime["episodes"] += 1
        regime["entered_insert"] += int(entered_insert)
        regime["contact_in_insert"] += int(onset_phase == "insert")
        regime["deep_contact"] += int(deep_contact)
        regime["early_contact"] += int(early_contact)

    print("Regime summary")
    for key, value in regime.items():
        print(f"  {key}: {value}")

    for scenario, items in by_scenario.items():
        print(f"\n{scenario}")
        print(f"  episodes: {len(items)}")
        print(f"  success: {sum(item['success'] for item in items)}")
        print(f"  failures: {dict(Counter(item['failure_mode'] for item in items))}")
        print(f"  entered_insert: {sum(item['entered_insert'] for item in items)}")
        print(f"  contact_detected: {sum(item['contact_detected'] for item in items)}")
        print(f"  hole_contact_detected: {sum(item['hole_contact_detected'] for item in items)}")
        print(f"  contact_onset_phase: {dict(Counter(item['contact_onset_phase'] for item in items))}")
        print(f"  deep_contact: {sum(item['deep_contact'] for item in items)}")
        print(f"  avg_final_depth: {sum(item['final_depth'] for item in items) / len(items):.6g}")
        print(f"  avg_final_lateral: {sum(item['final_lateral_error'] for item in items) / len(items):.6g}")
        print(f"  max_normal_force: {max(item['max_normal_force'] for item in items):.6g}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze scripted data collection regime statistics.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    analyze_run(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
