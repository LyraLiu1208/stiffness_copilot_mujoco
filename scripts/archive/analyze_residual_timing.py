from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def load_residual_rows(summary_jsonl: Path) -> list[dict]:
    rows = []
    with summary_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("baseline") == "residual_bc":
                rows.append(row)
    if not rows:
        raise ValueError(f"No residual_bc rows found in {summary_jsonl}.")
    return rows


def phase_group(trace_row: dict, onset_step: int) -> str:
    step = int(trace_row["step"])
    if onset_step >= 0:
        if step < onset_step:
            return "pre_contact"
        if step <= onset_step + 100:
            return "onset"
    phase = str(trace_row.get("phase", ""))
    if phase == "insert":
        return "insertion"
    return phase or "unknown"


def flatten_trace(rows: list[dict]) -> tuple[list[dict], int]:
    flat: list[dict] = []
    max_group_dim = 0
    for episode_index, summary in enumerate(rows):
        trace = summary.get("full_trace") or summary.get("contact_trace") or []
        onset = int(summary.get("contact_onset_step", -1))
        total_steps = max(1, int(summary.get("steps", len(trace) - 1)))
        for item in trace:
            group_delta = [float(v) for v in item.get("group_delta", [])]
            theta_delta = [float(v) for v in item.get("theta_delta", [])]
            max_group_dim = max(max_group_dim, len(group_delta))
            flat.append(
                {
                    "episode_id": int(summary.get("episode_id", episode_index)),
                    "step": int(item["step"]),
                    "time_normalized": float(item["step"]) / total_steps,
                    "contact_onset_offset": math.nan if onset < 0 else int(item["step"]) - onset,
                    "phase": item.get("phase", ""),
                    "phase_group": phase_group(item, onset),
                    "depth": float(item.get("depth", math.nan)),
                    "lateral_error": float(item.get("lateral_error", math.nan)),
                    "contact": bool(item.get("contact", False)),
                    "normal_force": float(item.get("normal_force", 0.0)),
                    "delta_norm": float(item.get("delta_norm", np.linalg.norm(theta_delta) if theta_delta else math.nan)),
                    "k_eig_min": float(item.get("k_eig_min", math.nan)),
                    "k_eig_mid": float(item.get("k_eig_mid", math.nan)),
                    "k_eig_max": float(item.get("k_eig_max", math.nan)),
                    "torque_saturated": bool(item.get("torque_saturated", False)),
                    "group_delta": group_delta,
                }
            )
    return flat, max_group_dim


def write_csv(path: Path, rows: list[dict], group_dim: int) -> None:
    fields = [
        "episode_id",
        "step",
        "time_normalized",
        "contact_onset_offset",
        "phase",
        "phase_group",
        "depth",
        "lateral_error",
        "contact",
        "normal_force",
        "delta_norm",
        "k_eig_min",
        "k_eig_mid",
        "k_eig_max",
        "torque_saturated",
    ] + [f"group_delta_{idx}" for idx in range(group_dim)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {field: row.get(field, "") for field in fields}
            for idx in range(group_dim):
                out[f"group_delta_{idx}"] = row["group_delta"][idx] if idx < len(row["group_delta"]) else ""
            writer.writerow(out)


def summarize(rows: list[dict], group_dim: int) -> dict:
    delta = np.array([row["delta_norm"] for row in rows], dtype=float)
    force = np.array([row["normal_force"] for row in rows], dtype=float)
    corr = float(np.corrcoef(delta, force)[0, 1]) if len(delta) > 1 and np.std(delta) > 1e-12 and np.std(force) > 1e-12 else 0.0
    by_phase: dict[str, dict[str, float | int]] = {}
    for phase in sorted({str(row["phase_group"]) for row in rows}):
        selected = [row for row in rows if row["phase_group"] == phase]
        values = np.array([row["delta_norm"] for row in selected], dtype=float)
        forces = np.array([row["normal_force"] for row in selected], dtype=float)
        by_phase[phase] = {
            "samples": len(selected),
            "mean_delta_norm": float(np.mean(values)),
            "max_delta_norm": float(np.max(values)),
            "mean_normal_force": float(np.mean(forces)),
            "contact_ratio": float(np.mean([row["contact"] for row in selected])),
        }
    onset_rows = [row for row in rows if not math.isnan(float(row["contact_onset_offset"]))]
    pre = np.array([row["delta_norm"] for row in onset_rows if -100 <= float(row["contact_onset_offset"]) < 0], dtype=float)
    post = np.array([row["delta_norm"] for row in onset_rows if 0 <= float(row["contact_onset_offset"]) <= 100], dtype=float)
    jump = float(np.mean(post) - np.mean(pre)) if len(pre) and len(post) else 0.0
    group_abs = []
    for idx in range(group_dim):
        values = [abs(row["group_delta"][idx]) for row in rows if idx < len(row["group_delta"])]
        group_abs.append(float(np.mean(values)) if values else 0.0)
    dominant = max(by_phase, key=lambda key: float(by_phase[key]["mean_delta_norm"])) if by_phase else "unknown"
    claim = (
        "contact_transition_supported"
        if jump > 0.02 and dominant in {"onset", "pre_contact", "insertion"}
        else "residual_not_primarily_onset"
    )
    return {
        "samples": len(rows),
        "mean_delta_norm": float(np.mean(delta)),
        "max_delta_norm": float(np.max(delta)),
        "mean_normal_force": float(np.mean(force)),
        "delta_force_correlation": corr,
        "contact_onset_delta_jump": jump,
        "mean_abs_group_delta": group_abs,
        "by_phase_group": by_phase,
        "dominant_residual_phase_group": dominant,
        "thesis_claim_signal": claim,
    }


def mean_by_x(rows: list[dict], x_key: str, y_key: str) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        x = float(row[x_key])
        if math.isnan(x):
            continue
        buckets[x].append(float(row[y_key]))
    xs = np.array(sorted(buckets), dtype=float)
    ys = np.array([np.mean(buckets[x]) for x in xs], dtype=float)
    return xs, ys


def write_plots(output_dir: Path, rows: list[dict]) -> None:
    xs, delta = mean_by_x(rows, "time_normalized", "delta_norm")
    _, force = mean_by_x(rows, "time_normalized", "normal_force")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(xs, delta, label="||Delta theta||")
    ax.set_xlabel("Normalized episode time")
    ax.set_ylabel("Mean residual norm")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "delta_vs_time.png", dpi=180)
    plt.close(fig)

    aligned = [row for row in rows if not math.isnan(float(row["contact_onset_offset"])) and -200 <= float(row["contact_onset_offset"]) <= 400]
    xs, delta = mean_by_x(aligned, "contact_onset_offset", "delta_norm")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(xs, delta)
    ax.axvline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Steps from contact onset")
    ax.set_ylabel("Mean residual norm")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "delta_vs_contact_onset.png", dpi=180)
    plt.close(fig)

    xs, force = mean_by_x(aligned, "contact_onset_offset", "normal_force")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(xs, force)
    ax.axvline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Steps from contact onset")
    ax.set_ylabel("Mean normal force (N)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "force_vs_contact_onset.png", dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze residual BC timing and contact-onset behavior.")
    parser.add_argument("evaluation_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary_jsonl = args.evaluation_dir / "summary.jsonl" if args.evaluation_dir.is_dir() else args.evaluation_dir
    output_dir = args.output_dir or (summary_jsonl.parent / "timing_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = load_residual_rows(summary_jsonl)
    rows, group_dim = flatten_trace(summaries)
    if not rows:
        raise ValueError("No residual trace rows found. Re-run evaluation with a policy that records full_trace.")
    write_csv(output_dir / "residual_timing.csv", rows, group_dim)
    summary = summarize(rows, group_dim)
    (output_dir / "residual_timing_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_plots(output_dir, rows)
    print(f"wrote: {output_dir}")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
