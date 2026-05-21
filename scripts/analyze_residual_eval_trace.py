from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _parse_int_list(text: str) -> list[int]:
    if not text.strip():
        return []
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def _percentiles(values: list[float] | np.ndarray, points: tuple[float, ...] = (5.0, 25.0, 50.0, 75.0, 95.0, 99.0)) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {f"p{point:g}": 0.0 for point in points}
    result = np.percentile(values, points)
    return {f"p{point:g}": float(value) for point, value in zip(points, result, strict=True)}


def _stats(values: list[float] | np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": float(np.min(values)), "mean": float(np.mean(values)), "max": float(np.max(values))}


def _load_summary_rows(evaluation_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    path = evaluation_dir / "summary.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation summary: {path}")
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            baseline = str(row.get("baseline", ""))
            if baseline not in {"residual_bc", "residual_rrl"}:
                continue
            episode_id = int(row["episode_id"])
            rows[(baseline, episode_id)] = row
    if not rows:
        raise ValueError(f"No residual_bc/residual_rrl rows found in {path}.")
    return rows


def _trace(summary: dict[str, Any]) -> list[dict[str, Any]]:
    trace = summary.get("full_trace") or summary.get("contact_trace") or []
    if not isinstance(trace, list):
        return []
    return [row for row in trace if isinstance(row, dict)]


def _first_threshold_step(trace: list[dict[str, Any]], threshold: float) -> int | None:
    for row in trace:
        if float(row.get("normal_force", 0.0)) >= threshold:
            return int(row.get("step", 0))
    return None


def _max_force_step(trace: list[dict[str, Any]]) -> int | None:
    if not trace:
        return None
    return int(max(trace, key=lambda row: float(row.get("normal_force", 0.0))).get("step", 0))


def _row_by_step(trace: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result = {}
    for row in trace:
        if "step" in row:
            result[int(row["step"])] = row
    return result


def _nearest_row(step: int, by_step: dict[int, dict[str, Any]], sorted_steps: list[int]) -> dict[str, Any] | None:
    if step in by_step:
        return by_step[step]
    if not sorted_steps:
        return None
    pos = int(np.searchsorted(sorted_steps, step))
    candidates = []
    if pos < len(sorted_steps):
        candidates.append(sorted_steps[pos])
    if pos > 0:
        candidates.append(sorted_steps[pos - 1])
    if not candidates:
        return None
    best = min(candidates, key=lambda value: abs(value - step))
    return by_step[best]


def _vector(row: dict[str, Any], key: str) -> np.ndarray:
    value = row.get(key, [])
    if value is None:
        return np.zeros(0, dtype=float)
    return np.asarray(value, dtype=float).reshape(-1)


def _norm_or_nan(values: np.ndarray) -> float:
    if values.size == 0:
        return math.nan
    return float(np.linalg.norm(values))


def _scalar(row: dict[str, Any] | None, key: str, default: float = math.nan) -> float:
    if row is None:
        return default
    value = row.get(key, default)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _aligned_episode_rows(
    *,
    episode_id: int,
    bc_summary: dict[str, Any],
    rrl_summary: dict[str, Any],
    catastrophic_force_threshold: float,
) -> list[dict[str, Any]]:
    bc_trace = _trace(bc_summary)
    rrl_trace = _trace(rrl_summary)
    bc_by_step = _row_by_step(bc_trace)
    rrl_by_step = _row_by_step(rrl_trace)
    bc_steps = sorted(bc_by_step)
    rrl_steps = sorted(rrl_by_step)
    all_steps = sorted(set(bc_steps) | set(rrl_steps))
    bc_spike_step = _first_threshold_step(bc_trace, catastrophic_force_threshold)
    rrl_spike_step = _first_threshold_step(rrl_trace, catastrophic_force_threshold)
    bc_max_step = _max_force_step(bc_trace)
    rrl_max_step = _max_force_step(rrl_trace)
    rows = []
    prev_bc_force = math.nan
    prev_rrl_force = math.nan
    for step in all_steps:
        bc = _nearest_row(step, bc_by_step, bc_steps)
        rrl = _nearest_row(step, rrl_by_step, rrl_steps)
        bc_force = _scalar(bc, "normal_force", 0.0)
        rrl_force = _scalar(rrl, "normal_force", 0.0)
        bc_group = _vector(bc or {}, "group_delta")
        rrl_action = _vector(rrl or {}, "action")
        rrl_bc_action = _vector(rrl or {}, "bc_action")
        if bc_group.size and rrl_action.size:
            action_diff = _norm_or_nan(rrl_action[: min(bc_group.size, rrl_action.size)] - bc_group[: min(bc_group.size, rrl_action.size)])
        elif rrl_action.size and rrl_bc_action.size:
            action_diff = _norm_or_nan(rrl_action[: min(rrl_action.size, rrl_bc_action.size)] - rrl_bc_action[: min(rrl_action.size, rrl_bc_action.size)])
        else:
            action_diff = _scalar(rrl, "bc_deviation")
        rows.append(
            {
                "episode_id": episode_id,
                "step": int(step),
                "bc_spike_step": bc_spike_step if bc_spike_step is not None else "",
                "rrl_spike_step": rrl_spike_step if rrl_spike_step is not None else "",
                "bc_max_force_step": bc_max_step if bc_max_step is not None else "",
                "rrl_max_force_step": rrl_max_step if rrl_max_step is not None else "",
                "bc_depth": _scalar(bc, "depth"),
                "rrl_depth": _scalar(rrl, "depth"),
                "depth_diff": _scalar(rrl, "depth") - _scalar(bc, "depth"),
                "bc_lateral_error": _scalar(bc, "lateral_error"),
                "rrl_lateral_error": _scalar(rrl, "lateral_error"),
                "lateral_error_diff": _scalar(rrl, "lateral_error") - _scalar(bc, "lateral_error"),
                "bc_normal_force": bc_force,
                "rrl_normal_force": rrl_force,
                "force_diff": rrl_force - bc_force,
                "bc_force_rate": 0.0 if not math.isfinite(prev_bc_force) else bc_force - prev_bc_force,
                "rrl_force_rate": 0.0 if not math.isfinite(prev_rrl_force) else rrl_force - prev_rrl_force,
                "bc_contact": int(bool((bc or {}).get("contact", bc_force > 0.0))),
                "rrl_contact": int(bool((rrl or {}).get("contact", rrl_force > 0.0))),
                "bc_delta_norm": _scalar(bc, "delta_norm", _norm_or_nan(bc_group)),
                "rrl_residual_norm": _scalar(rrl, "residual_norm", _norm_or_nan(rrl_action)),
                "rrl_bc_deviation": _scalar(rrl, "bc_deviation", action_diff),
                "action_diff_norm": action_diff,
                "rrl_action_rate": _scalar(rrl, "action_rate"),
                "bc_torque_saturated": int(bool((bc or {}).get("torque_saturated", False))),
                "rrl_torque_saturation_count": int(_scalar(rrl, "torque_saturation_count", 0.0)),
                "rrl_terminal_reason": str((rrl or {}).get("terminal_reason", "")),
            }
        )
        prev_bc_force = bc_force
        prev_rrl_force = rrl_force
    return rows


def _window(
    rows: list[dict[str, Any]],
    *,
    center_step: int | None,
    lookback_steps: int,
    include_post_steps: int,
    include_center: bool = True,
) -> list[dict[str, Any]]:
    if center_step is None:
        return []
    start = center_step - lookback_steps
    stop = center_step + include_post_steps if include_center else center_step - 1
    return [row for row in rows if start <= int(row["step"]) <= stop]


def _summarize_window(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_count": len(rows),
        "bc_force": {"stats": _stats([row["bc_normal_force"] for row in rows]), "percentiles": _percentiles([row["bc_normal_force"] for row in rows])},
        "rrl_force": {"stats": _stats([row["rrl_normal_force"] for row in rows]), "percentiles": _percentiles([row["rrl_normal_force"] for row in rows])},
        "force_diff": {"stats": _stats([row["force_diff"] for row in rows]), "percentiles": _percentiles([row["force_diff"] for row in rows])},
        "rrl_bc_deviation": {"stats": _stats([row["rrl_bc_deviation"] for row in rows]), "percentiles": _percentiles([row["rrl_bc_deviation"] for row in rows])},
        "action_diff_norm": {"stats": _stats([row["action_diff_norm"] for row in rows]), "percentiles": _percentiles([row["action_diff_norm"] for row in rows])},
        "depth_diff_abs": {"stats": _stats([abs(row["depth_diff"]) for row in rows]), "percentiles": _percentiles([abs(row["depth_diff"]) for row in rows])},
        "lateral_error_diff_abs": {
            "stats": _stats([abs(row["lateral_error_diff"]) for row in rows]),
            "percentiles": _percentiles([abs(row["lateral_error_diff"]) for row in rows]),
        },
        "rrl_force_rate": {"stats": _stats([row["rrl_force_rate"] for row in rows]), "percentiles": _percentiles([row["rrl_force_rate"] for row in rows])},
    }


def _episode_summary(
    *,
    episode_id: int,
    bc_summary: dict[str, Any],
    rrl_summary: dict[str, Any],
    aligned_rows: list[dict[str, Any]],
    catastrophic_force_threshold: float,
    lookback_steps: int,
    include_post_steps: int,
) -> dict[str, Any]:
    rrl_spike_step = _first_threshold_step(_trace(rrl_summary), catastrophic_force_threshold)
    bc_spike_step = _first_threshold_step(_trace(bc_summary), catastrophic_force_threshold)
    rrl_max_step = _max_force_step(_trace(rrl_summary))
    bc_max_step = _max_force_step(_trace(bc_summary))
    rrl_center = rrl_spike_step if rrl_spike_step is not None else rrl_max_step
    bc_center = bc_spike_step if bc_spike_step is not None else bc_max_step
    rrl_pre = _window(
        aligned_rows,
        center_step=rrl_center,
        lookback_steps=lookback_steps,
        include_post_steps=0,
        include_center=False,
    )
    rrl_around = _window(aligned_rows, center_step=rrl_center, lookback_steps=lookback_steps, include_post_steps=include_post_steps)
    bc_pre = _window(
        aligned_rows,
        center_step=bc_center,
        lookback_steps=lookback_steps,
        include_post_steps=0,
        include_center=False,
    )
    return {
        "episode_id": episode_id,
        "bc_success": bool(bc_summary.get("completion_like", False)),
        "rrl_success": bool(rrl_summary.get("completion_like", False)),
        "bc_max_normal_force": float(bc_summary.get("max_normal_force", 0.0)),
        "rrl_max_normal_force": float(rrl_summary.get("max_normal_force", 0.0)),
        "bc_catastrophic": float(bc_summary.get("max_normal_force", 0.0)) >= catastrophic_force_threshold,
        "rrl_catastrophic": float(rrl_summary.get("max_normal_force", 0.0)) >= catastrophic_force_threshold,
        "bc_spike_step": bc_spike_step,
        "rrl_spike_step": rrl_spike_step,
        "bc_max_force_step": bc_max_step,
        "rrl_max_force_step": rrl_max_step,
        "bc_contact_onset_step": int(bc_summary.get("contact_onset_step", -1)),
        "rrl_contact_onset_step": int(rrl_summary.get("contact_onset_step", -1)),
        "rrl_pre_spike_window": _summarize_window(rrl_pre),
        "rrl_around_spike_window": _summarize_window(rrl_around),
        "bc_pre_spike_or_max_window": _summarize_window(bc_pre),
        "max_abs_depth_diff": float(np.nanmax(np.abs([row["depth_diff"] for row in aligned_rows]))) if aligned_rows else 0.0,
        "max_abs_lateral_error_diff": float(np.nanmax(np.abs([row["lateral_error_diff"] for row in aligned_rows]))) if aligned_rows else 0.0,
        "max_action_diff_norm": float(np.nanmax([row["action_diff_norm"] for row in aligned_rows])) if aligned_rows else 0.0,
        "max_rrl_bc_deviation": float(np.nanmax([row["rrl_bc_deviation"] for row in aligned_rows])) if aligned_rows else 0.0,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _maybe_write_plots(output: Path, all_rows: list[dict[str, Any]], episode_summaries: list[dict[str, Any]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for item in episode_summaries:
        episode_id = int(item["episode_id"])
        rows = [row for row in all_rows if int(row["episode_id"]) == episode_id]
        if not rows:
            continue
        steps = np.array([row["step"] for row in rows], dtype=float)
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(steps, [row["bc_normal_force"] for row in rows], label="BC")
        axes[0].plot(steps, [row["rrl_normal_force"] for row in rows], label="RRL")
        axes[0].set_ylabel("normal force")
        axes[0].legend()
        axes[1].plot(steps, [row["action_diff_norm"] for row in rows], label="|RRL - BC action|")
        axes[1].plot(steps, [row["rrl_bc_deviation"] for row in rows], label="reported BC deviation", alpha=0.7)
        axes[1].set_ylabel("action diff")
        axes[1].legend()
        axes[2].plot(steps, [abs(row["depth_diff"]) for row in rows], label="|depth diff|")
        axes[2].plot(steps, [abs(row["lateral_error_diff"]) for row in rows], label="|lateral diff|")
        axes[2].set_ylabel("state diff")
        axes[2].set_xlabel("step")
        axes[2].legend()
        fig.suptitle(f"Episode {episode_id} BC vs RRL trace")
        fig.tight_layout()
        fig.savefig(plot_dir / f"episode_{episode_id}_trace.png", dpi=160)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze residual BC vs RRL evaluation traces around force spikes.")
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--focus-episodes", type=str, default="1,8,12,39")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--catastrophic-force-threshold", type=float, default=1000.0)
    parser.add_argument("--lookback-steps", type=int, default=300)
    parser.add_argument("--include-post-steps", type=int, default=100)
    args = parser.parse_args(argv)

    rows_by_key = _load_summary_rows(args.evaluation_dir)
    focus_episodes = _parse_int_list(args.focus_episodes)
    if not focus_episodes:
        focus_episodes = sorted({episode for baseline, episode in rows_by_key if baseline in {"residual_bc", "residual_rrl"}})
    output = args.output or (args.evaluation_dir / "trace_diagnostics")
    output.mkdir(parents=True, exist_ok=False)

    all_aligned_rows: list[dict[str, Any]] = []
    episode_summaries = []
    missing = []
    for episode_id in focus_episodes:
        bc = rows_by_key.get(("residual_bc", episode_id))
        rrl = rows_by_key.get(("residual_rrl", episode_id))
        if bc is None or rrl is None:
            missing.append(episode_id)
            continue
        aligned = _aligned_episode_rows(
            episode_id=episode_id,
            bc_summary=bc,
            rrl_summary=rrl,
            catastrophic_force_threshold=args.catastrophic_force_threshold,
        )
        all_aligned_rows.extend(aligned)
        episode_summaries.append(
            _episode_summary(
                episode_id=episode_id,
                bc_summary=bc,
                rrl_summary=rrl,
                aligned_rows=aligned,
                catastrophic_force_threshold=args.catastrophic_force_threshold,
                lookback_steps=args.lookback_steps,
                include_post_steps=args.include_post_steps,
            )
        )

    _write_csv(output / "bc_vs_rrl_trace_comparison.csv", all_aligned_rows)
    _write_csv(
        output / "episode_trace_summary.csv",
        [
            {
                "episode_id": row["episode_id"],
                "bc_success": int(row["bc_success"]),
                "rrl_success": int(row["rrl_success"]),
                "bc_max_normal_force": row["bc_max_normal_force"],
                "rrl_max_normal_force": row["rrl_max_normal_force"],
                "bc_spike_step": row["bc_spike_step"] if row["bc_spike_step"] is not None else "",
                "rrl_spike_step": row["rrl_spike_step"] if row["rrl_spike_step"] is not None else "",
                "bc_contact_onset_step": row["bc_contact_onset_step"],
                "rrl_contact_onset_step": row["rrl_contact_onset_step"],
                "max_abs_depth_diff": row["max_abs_depth_diff"],
                "max_abs_lateral_error_diff": row["max_abs_lateral_error_diff"],
                "max_action_diff_norm": row["max_action_diff_norm"],
                "max_rrl_bc_deviation": row["max_rrl_bc_deviation"],
            }
            for row in episode_summaries
        ],
    )
    summary = {
        "evaluation_dir": str(args.evaluation_dir),
        "focus_episodes": focus_episodes,
        "missing_episodes": missing,
        "catastrophic_force_threshold": args.catastrophic_force_threshold,
        "lookback_steps": args.lookback_steps,
        "include_post_steps": args.include_post_steps,
        "episode_summaries": episode_summaries,
        "global": {
            "episode_count": len(episode_summaries),
            "rrl_catastrophic_count": int(sum(bool(row["rrl_catastrophic"]) for row in episode_summaries)),
            "bc_catastrophic_count": int(sum(bool(row["bc_catastrophic"]) for row in episode_summaries)),
            "max_action_diff_norm": float(np.nanmax([row["max_action_diff_norm"] for row in episode_summaries])) if episode_summaries else 0.0,
            "max_rrl_bc_deviation": float(np.nanmax([row["max_rrl_bc_deviation"] for row in episode_summaries])) if episode_summaries else 0.0,
            "max_abs_depth_diff": float(np.nanmax([row["max_abs_depth_diff"] for row in episode_summaries])) if episode_summaries else 0.0,
            "max_abs_lateral_error_diff": float(np.nanmax([row["max_abs_lateral_error_diff"] for row in episode_summaries])) if episode_summaries else 0.0,
        },
    }
    (output / "precatastrophe_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _maybe_write_plots(output, all_aligned_rows, episode_summaries)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
