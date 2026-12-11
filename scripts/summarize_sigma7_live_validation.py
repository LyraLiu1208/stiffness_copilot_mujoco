from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.teleop.trace_io import phase_force_statistics, time_series_force_statistics  # noqa: E402


PHASE_INDEX_TO_NAME = {0: "approach", 1: "descend", 2: "insert", 3: "final_hold"}
GROUP_FIELDS = ("scenario", "mode", "policy_path", "residual_scale", "operator")


@dataclass(frozen=True)
class EpisodeArtifact:
    episode_dir: Path
    metadata: dict[str, Any]
    summary: dict[str, Any]
    rollout: dict[str, np.ndarray]


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _discover_episode_dirs(paths: list[Path]) -> list[Path]:
    dirs: dict[Path, None] = {}
    for path in paths:
        if path.is_file() and path.name == "metadata.json":
            dirs[path.parent] = None
            continue
        if path.is_dir():
            for metadata_path in path.rglob("metadata.json"):
                episode_dir = metadata_path.parent
                if (episode_dir / "episode_summary.json").exists() and (episode_dir / "rollout_timeseries.npz").exists():
                    dirs[episode_dir] = None
    return sorted(dirs)


def _load_episode_artifact(episode_dir: Path) -> EpisodeArtifact:
    metadata = _read_json(episode_dir / "metadata.json")
    summary = _read_json(episode_dir / "episode_summary.json")
    rollout = _load_npz(episode_dir / "rollout_timeseries.npz")
    return EpisodeArtifact(episode_dir=episode_dir, metadata=metadata, summary=summary, rollout=rollout)


def _mean_optional(values: list[float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return None
    return float(np.mean(numeric))


def _aggregate_numeric(rows: list[dict[str, Any]], field: str) -> dict[str, float] | None:
    values = np.asarray([float(row[field]) for row in rows], dtype=float)
    if values.size == 0:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
    }


def _validate_force_consistency(artifact: EpisodeArtifact) -> None:
    if "contact_force_norm" not in artifact.rollout:
        raise ValueError(f"{artifact.episode_dir} is missing contact_force_norm in rollout_timeseries.npz.")
    observed = float(artifact.summary["max_contact_force"])
    measured = float(np.max(np.asarray(artifact.rollout["contact_force_norm"], dtype=float)))
    if not np.isclose(observed, measured, atol=1e-9, rtol=0.0):
        raise ValueError(
            f"{artifact.episode_dir} summary max_contact_force {observed} does not match rollout max contact_force_norm {measured}."
        )


def _group_key(metadata: dict[str, Any]) -> tuple[object, ...]:
    return tuple(metadata.get(field) for field in GROUP_FIELDS)


def _group_label(key: tuple[object, ...]) -> str:
    parts = []
    for field, value in zip(GROUP_FIELDS, key, strict=True):
        parts.append(f"{field}={value}")
    return ", ".join(parts)


def _compute_group_summary(
    artifacts: list[EpisodeArtifact],
    *,
    include_timeseries_force_stats: bool,
    include_phase_summaries: bool,
) -> dict[str, Any]:
    summaries = [artifact.summary for artifact in artifacts]
    rollouts = [artifact.rollout for artifact in artifacts]
    out: dict[str, Any] = {
        "num_episodes": int(len(artifacts)),
        "success_rate": float(np.mean([bool(summary["insertion_success"]) for summary in summaries])) if summaries else 0.0,
        "mean_max_contact_force": float(np.mean([float(summary["max_contact_force"]) for summary in summaries])) if summaries else 0.0,
        "median_max_contact_force": float(np.median([float(summary["max_contact_force"]) for summary in summaries])) if summaries else 0.0,
        "p95_max_contact_force": float(np.percentile([float(summary["max_contact_force"]) for summary in summaries], 95.0)) if summaries else 0.0,
        "mean_final_depth": float(np.mean([float(summary["final_depth"]) for summary in summaries])) if summaries else 0.0,
        "mean_final_lateral_error": float(np.mean([float(summary["final_lateral_error"]) for summary in summaries])) if summaries else 0.0,
        "contact_fraction_mean": float(np.mean([float(summary["contact_fraction"]) for summary in summaries])) if summaries else 0.0,
        "episodes": [
            {
                "episode_dir": str(artifact.episode_dir),
                "insertion_success": bool(artifact.summary["insertion_success"]),
                "max_contact_force": float(artifact.summary["max_contact_force"]),
                "final_depth": float(artifact.summary["final_depth"]),
                "final_lateral_error": float(artifact.summary["final_lateral_error"]),
                "contact_fraction": float(artifact.summary["contact_fraction"]),
                "duration_seconds": float(artifact.summary["duration_seconds"]),
                "missing_fields": list(artifact.metadata.get("missing_fields", [])),
            }
            for artifact in artifacts
        ],
    }
    if include_timeseries_force_stats:
        per_episode_stats = [
            time_series_force_statistics(
                time=np.asarray(rollout["time"], dtype=float),
                contact_force_norm=np.asarray(rollout["contact_force_norm"], dtype=float),
                contact_active=np.asarray(rollout["contact_active"], dtype=bool),
            )
            for rollout in rollouts
        ]
        out.update(
            {
                "mean_contact_force_over_time": _mean_optional([stats["mean_contact_force_over_time"] for stats in per_episode_stats]) or 0.0,
                "median_contact_force_over_time": _mean_optional([stats["median_contact_force_over_time"] for stats in per_episode_stats]) or 0.0,
                "p95_contact_force_over_time": _mean_optional([stats["p95_contact_force_over_time"] for stats in per_episode_stats]) or 0.0,
                "mean_contact_duration": _mean_optional([stats["mean_contact_duration"] for stats in per_episode_stats]) or 0.0,
                "mean_time_to_first_contact": _mean_optional([stats["mean_time_to_first_contact"] for stats in per_episode_stats]),
                "mean_force_integral": _mean_optional([stats["mean_force_integral"] for stats in per_episode_stats]) or 0.0,
                "mean_force_impulse_proxy": _mean_optional([stats["mean_force_impulse_proxy"] for stats in per_episode_stats]) or 0.0,
                "mean_peak_force_time": _mean_optional([stats["mean_peak_force_time"] for stats in per_episode_stats]),
            }
        )
    if include_phase_summaries:
        per_phase: dict[str, list[dict[str, float | None]]] = defaultdict(list)
        for rollout in rollouts:
            phase_stats = phase_force_statistics(
                phase_id=np.asarray(rollout["phase_id"], dtype=np.int32),
                time=np.asarray(rollout["time"], dtype=float),
                contact_force_norm=np.asarray(rollout["contact_force_norm"], dtype=float),
                contact_active=np.asarray(rollout["contact_active"], dtype=bool),
            )
            for phase_name, stats in phase_stats.items():
                per_phase[phase_name].append(stats)
        out["phase_summaries"] = {
            phase_name: {
                "mean_contact_force_over_time": _mean_optional([stats["mean_contact_force_over_time"] for stats in stats_list]) or 0.0,
                "median_contact_force_over_time": _mean_optional([stats["median_contact_force_over_time"] for stats in stats_list]) or 0.0,
                "p95_contact_force_over_time": _mean_optional([stats["p95_contact_force_over_time"] for stats in stats_list]) or 0.0,
                "mean_contact_duration": _mean_optional([stats["mean_contact_duration"] for stats in stats_list]) or 0.0,
                "mean_time_to_first_contact": _mean_optional([stats["mean_time_to_first_contact"] for stats in stats_list]),
                "mean_force_integral": _mean_optional([stats["mean_force_integral"] for stats in stats_list]) or 0.0,
                "mean_force_impulse_proxy": _mean_optional([stats["mean_force_impulse_proxy"] for stats in stats_list]) or 0.0,
                "mean_peak_force_time": _mean_optional([stats["mean_peak_force_time"] for stats in stats_list]),
            }
            for phase_name, stats_list in per_phase.items()
        }
        for phase_name in PHASE_INDEX_TO_NAME.values():
            out.setdefault("phase_summaries", {}).setdefault(phase_name, {})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize Sigma.7 live teleop validation runs.")
    parser.add_argument("paths", nargs="+", type=Path, help="Episode run roots or episode artifact directories.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-timeseries-force-stats", action="store_true")
    parser.add_argument("--include-phase-summaries", action="store_true")
    args = parser.parse_args(argv)

    episode_dirs = _discover_episode_dirs([path.resolve() for path in args.paths])
    if not episode_dirs:
        raise ValueError("No Sigma.7 live validation episode artifacts found.")

    artifacts = [_load_episode_artifact(episode_dir) for episode_dir in episode_dirs]
    for artifact in artifacts:
        _validate_force_consistency(artifact)

    grouped: dict[tuple[object, ...], list[EpisodeArtifact]] = defaultdict(list)
    for artifact in artifacts:
        grouped[_group_key(artifact.metadata)].append(artifact)

    groups = []
    for key in sorted(grouped, key=lambda item: tuple(str(value) for value in item)):
        group_artifacts = grouped[key]
        group_summary = _compute_group_summary(
            group_artifacts,
            include_timeseries_force_stats=bool(args.include_timeseries_force_stats),
            include_phase_summaries=bool(args.include_phase_summaries),
        )
        group_summary.update({field: value for field, value in zip(GROUP_FIELDS, key, strict=True)})
        group_summary["episode_dirs"] = [str(artifact.episode_dir) for artifact in group_artifacts]
        group_summary["missing_fields_union"] = sorted({field for artifact in group_artifacts for field in artifact.metadata.get("missing_fields", [])})
        groups.append(group_summary)

    result = {
        "grouping_fields": list(GROUP_FIELDS),
        "num_groups": int(len(groups)),
        "num_episodes": int(len(artifacts)),
        "groups": groups,
    }

    if args.output is None:
        print(json.dumps(_json_ready(result), indent=2, sort_keys=True))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_ready(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
