from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from build_paired_screening_6d_figure_package import (
    DEFAULT_FILTER_CUTOFF_HZ,
    DEFAULT_FILTER_ORDER,
    DEFAULT_SENSITIVITY_CUTOFFS_HZ,
    DEFAULT_SUSTAINED_DURATION_MS,
    PALETTE,
    RAW_CATASTROPHIC_THRESHOLD,
    _add_panel_label,
    _apply_publication_style,
    _condition_metrics,
    _json_ready,
    _save_figure,
    _write_csv,
    _write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = ROOT.parent / "sigma7_screening_results" / "sigma7_residual_bc"
DEFAULT_HUMAN_PROXY_STATS = ROOT / "artifacts" / "analysis" / "paired_screening_6d_figure_package" / "tables" / "continuous_statistics.csv"
DEFAULT_PARTICIPANT = "p01"

SCENE_ORDER = ("circle", "polygon", "star")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon": "Polygon",
    "star": "Star",
}
HUMAN_PROXY_SCENE_MAP = {
    "circle": "circle",
    "polygon": "polygon_circle_logic_v1",
    "star": "star_circle_logic_v1",
}
SCENE_ROOT_CANDIDATES = {
    "circle": ("circle",),
    "polygon": ("polygon", "polygon_circle_logic_v1"),
    "star": ("star", "star_circle_logic_v1"),
}
EPISODE_PATTERN = re.compile(r"_ep(\d{4})_seed(\d+)_")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _scene_label(scene: str) -> str:
    return SCENE_LABELS.get(scene, scene)


def _metric_label(metric: str) -> str:
    return {
        "contact_force_p95": "Contact-force P95",
        "lowpass_filtered_max_force": "Low-pass filtered max",
        "raw_max_force": "Raw max force",
    }[metric]


def _metric_summary_from_pairs(pairs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    baseline = np.asarray([float(row[f"baseline_{metric}"]) for row in pairs], dtype=float)
    residual = np.asarray([float(row[f"residual_{metric}"]) for row in pairs], dtype=float)
    log_diff = np.log10(residual + 1.0) - np.log10(baseline + 1.0)
    wins = int(np.sum(residual < baseline))
    losses = int(np.sum(residual > baseline))
    ties = int(np.sum(np.isclose(residual, baseline, atol=1e-12, rtol=0.0)))
    return {
        "metric": metric,
        "n": int(baseline.size),
        "baseline_median": float(np.median(baseline)),
        "baseline_mean": float(np.mean(baseline)),
        "residual_median": float(np.median(residual)),
        "residual_mean": float(np.mean(residual)),
        "paired_geometric_ratio": float(10.0 ** float(np.median(log_diff))),
        "paired_win_count": wins,
        "paired_loss_count": losses,
        "paired_tie_count": ties,
        "paired_win_rate": float(wins / baseline.size) if baseline.size else 0.0,
    }


def _binary_transition_sentence(row: dict[str, Any], label: str) -> str:
    n = int(row["n"])
    gain = int(row["gain_count"])
    loss = int(row["loss_count"])
    unchanged_success = int(row["unchanged_success_count"])
    unchanged_failure = int(row["unchanged_failure_count"])
    if gain == 0 and loss == 0:
        if unchanged_success == n:
            return f"- {label}: unchanged at 100% across all {n} paired insertions."
        if unchanged_failure == n:
            return f"- {label}: unchanged at 0% across all {n} paired insertions."
        return (
            f"- {label}: baseline {row['baseline_rate']:.0%}, residual {row['residual_rate']:.0%}; "
            f"no discordant pairs."
        )
    return (
        f"- {label}: baseline {row['baseline_rate']:.0%}, residual {row['residual_rate']:.0%}; "
        f"gains/losses = {gain}/{loss}, unchanged success/failure = {unchanged_success}/{unchanged_failure}."
    )


def _load_human_proxy_scene_stats(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (str(row["scene"]), str(row["metric"])): row
        for row in rows
        if row["slice_type"] == "scene"
    }


def _default_output_root(participant: str) -> Path:
    analysis_root = DEFAULT_INPUT_ROOT.parent / "analysis"
    if participant == DEFAULT_PARTICIPANT:
        return analysis_root / "sigma7_live_scene_level_analysis"
    return analysis_root / f"sigma7_live_scene_level_analysis_{participant}"


def _resolve_scene_root(input_root: Path, scene: str, participant: str, condition: str) -> Path:
    for candidate_name in SCENE_ROOT_CANDIDATES[scene]:
        candidate = input_root / candidate_name
        screening_root = candidate / "collection" / "screening" / participant / condition
        if screening_root.exists():
            return candidate
    searched = ", ".join(str(input_root / name) for name in SCENE_ROOT_CANDIDATES[scene])
    raise FileNotFoundError(
        f"Could not resolve scene root for scene={scene!r}, participant={participant!r}, condition={condition!r}. "
        f"Searched candidates: {searched}"
    )


def _discover_latest_valid_runs(scene_root: Path, participant: str, condition: str) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    screening_root = scene_root / "collection" / "screening" / participant / condition
    groups: dict[str, list[Path]] = defaultdict(list)
    selection_rows: list[dict[str, Any]] = []
    for candidate in sorted(screening_root.iterdir()):
        if candidate.name == "latest_run.json" or not candidate.is_dir():
            continue
        match = EPISODE_PATTERN.search(candidate.name)
        if match is None:
            continue
        valid = all((candidate / filename).exists() for filename in ("episode_manifest.json", "summary.json", "trace.jsonl"))
        episode_key = f"ep{match.group(1)}_seed{match.group(2)}"
        selection_rows.append(
            {
                "scene_root": scene_root.name,
                "condition": condition,
                "participant": participant,
                "episode_key": episode_key,
                "run_dir": str(candidate),
                "valid": bool(valid),
            }
        )
        if valid:
            groups[episode_key].append(candidate)
    selected = {key: sorted(paths, key=lambda path: path.name)[-1] for key, paths in groups.items()}
    return selected, selection_rows


def _load_scene_pairs(input_root: Path, scene: str, participant: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_root = _resolve_scene_root(input_root, scene, participant, "baseline")
    residual_root = _resolve_scene_root(input_root, scene, participant, "residual")
    baseline_runs, audit_rows = _discover_latest_valid_runs(baseline_root, participant, "baseline")
    residual_runs, residual_audit_rows = _discover_latest_valid_runs(residual_root, participant, "residual")
    audit_rows.extend(residual_audit_rows)
    shared_keys = sorted(set(baseline_runs) & set(residual_runs))
    pairs: list[dict[str, Any]] = []
    for episode_key in shared_keys:
        baseline_dir = baseline_runs[episode_key]
        residual_dir = residual_runs[episode_key]
        baseline_manifest = _read_json(baseline_dir / "episode_manifest.json")
        residual_manifest = _read_json(residual_dir / "episode_manifest.json")
        baseline_summary = _read_json(baseline_dir / "summary.json")
        residual_summary = _read_json(residual_dir / "summary.json")
        baseline_trace = _read_jsonl(baseline_dir / "trace.jsonl")
        residual_trace = _read_jsonl(residual_dir / "trace.jsonl")
        baseline_metrics = _condition_metrics(
            trace_rows=baseline_trace,
            summary_row=baseline_summary,
            termination_reason=str(baseline_summary.get("termination_reason")),
            filter_order=DEFAULT_FILTER_ORDER,
            main_cutoff_hz=DEFAULT_FILTER_CUTOFF_HZ,
            sensitivity_cutoffs_hz=DEFAULT_SENSITIVITY_CUTOFFS_HZ,
            sustained_duration_ms=DEFAULT_SUSTAINED_DURATION_MS,
            catastrophic_threshold=RAW_CATASTROPHIC_THRESHOLD,
        )
        residual_metrics = _condition_metrics(
            trace_rows=residual_trace,
            summary_row=residual_summary,
            termination_reason=str(residual_summary.get("termination_reason")),
            filter_order=DEFAULT_FILTER_ORDER,
            main_cutoff_hz=DEFAULT_FILTER_CUTOFF_HZ,
            sensitivity_cutoffs_hz=DEFAULT_SENSITIVITY_CUTOFFS_HZ,
            sustained_duration_ms=DEFAULT_SUSTAINED_DURATION_MS,
            catastrophic_threshold=RAW_CATASTROPHIC_THRESHOLD,
        )
        pair = {
            "scene": scene,
            "participant": participant,
            "episode_key": episode_key,
            "episode_spec_id": str(baseline_summary["episode_spec_id"]),
            "episode_seed": int(baseline_summary["episode_seed"]),
            "trajectory_family": str(baseline_summary.get("trajectory_family", "sigma7_live_pose_screening")),
            "baseline_run_dir": str(baseline_dir),
            "residual_run_dir": str(residual_dir),
            "baseline_scene_root": baseline_root.name,
            "residual_scene_root": residual_root.name,
            "baseline_success": bool(baseline_summary.get("depth_reached", False)),
            "residual_success": bool(residual_summary.get("depth_reached", False)),
            "baseline_low_force_success": bool(baseline_summary.get("low_force_success", False)),
            "residual_low_force_success": bool(residual_summary.get("low_force_success", False)),
            "baseline_final_depth": float(baseline_summary.get("final_depth", 0.0)),
            "residual_final_depth": float(residual_summary.get("final_depth", 0.0)),
            "baseline_final_lateral_error": float(baseline_summary.get("final_lateral_error", 0.0)),
            "residual_final_lateral_error": float(residual_summary.get("final_lateral_error", 0.0)),
            "baseline_final_orientation_error": float(baseline_summary.get("final_orientation_error", 0.0)),
            "residual_final_orientation_error": float(residual_summary.get("final_orientation_error", 0.0)),
            "baseline_runtime_seconds": float(baseline_summary.get("runtime_seconds", 0.0)),
            "residual_runtime_seconds": float(residual_summary.get("runtime_seconds", 0.0)),
            "baseline_max_abs_commanded_torque": float(baseline_summary.get("max_abs_commanded_torque", 0.0)),
            "residual_max_abs_commanded_torque": float(residual_summary.get("max_abs_commanded_torque", 0.0)),
            "baseline_scene_alias": baseline_manifest.get("requested_scene", baseline_summary.get("scene")),
            "residual_scene_alias": residual_manifest.get("requested_scene", residual_summary.get("scene")),
        }
        for prefix, metrics in (("baseline", baseline_metrics), ("residual", residual_metrics)):
            pair[f"{prefix}_contact_force_p95"] = float(metrics["contact_force_p95"])
            pair[f"{prefix}_lowpass_filtered_max_force"] = float(metrics["lowpass_filtered_max_force"])
            pair[f"{prefix}_raw_max_force"] = float(metrics["raw_max_force"])
            pair[f"{prefix}_raw_catastrophic"] = bool(metrics["raw_catastrophic"])
            pair[f"{prefix}_contact_duration_s"] = float(metrics["contact_duration_s"])
            pair[f"{prefix}_sampling_frequency_hz"] = float(metrics["sampling_frequency_hz"])
        pairs.append(pair)
    return pairs, audit_rows


def _render_summary(
    *,
    participant: str,
    scene_metric_rows: list[dict[str, Any]],
    binary_rows: list[dict[str, Any]],
    human_proxy_rows: list[dict[str, Any]],
) -> str:
    metric_lookup = {(row["scene"], row["metric"]): row for row in scene_metric_rows}
    binary_lookup = {(row["scene"], row["metric"]): row for row in binary_rows}
    human_lookup = {(row["scene"], row["metric"]): row for row in human_proxy_rows}

    lines = [
        "# Sigma7 Live Screening Analysis",
        "",
        "This analysis reuses the same force preprocessing and metric definitions as the earlier human-proxy paired screening:",
        "- contact-only `contact_force_p95`",
        "- `lowpass_filtered_max_force` with the same offline zero-phase Butterworth filter",
        "- `raw_max_force` as a diagnostic worst-case metric",
        "",
        "The real Sigma7 teleop data differ structurally from the human-proxy screening in two ways:",
        f"- there is one operator (`{participant}`) rather than 40 scripted paired episodes per scene",
        "- all runs use the same live teleoperation family, so family-stratified plots are not meaningful",
        "",
        "Accordingly, the scene-level analysis focuses on paired baseline-vs-residual force changes across the matched insertion tasks in each scene.",
        "",
    ]

    for scene in SCENE_ORDER:
        success_row = binary_lookup[(scene, "success")]
        low_force_row = binary_lookup[(scene, "low_force_success")]
        lines.extend(
            [
                f"## {_scene_label(scene)}",
                "",
                _binary_transition_sentence(success_row, "Success"),
                _binary_transition_sentence(low_force_row, "Low-force success"),
                "",
            ]
        )
        for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"):
            row = metric_lookup[(scene, metric)]
            metric_label = {
                "contact_force_p95": "Contact-force P95",
                "lowpass_filtered_max_force": "Low-pass filtered max force",
                "raw_max_force": "Raw max force",
            }[metric]
            direction = "lower under residual" if float(row["paired_geometric_ratio"]) < 1.0 else "higher under residual"
            lines.append(
                f"- {metric_label}: baseline median {row['baseline_median']:.2f} N, residual median {row['residual_median']:.2f} N, "
                f"paired geometric ratio {row['paired_geometric_ratio']:.3f} ({direction}); paired wins/losses/ties = "
                f"{int(row['paired_win_count'])}/{int(row['paired_loss_count'])}/{int(row['paired_tie_count'])}."
            )
        lines.append("")
        for metric in ("contact_force_p95", "lowpass_filtered_max_force"):
            human_row = human_lookup.get((scene, metric))
            if human_row is None:
                continue
            metric_label = "Contact-force P95" if metric == "contact_force_p95" else "Low-pass filtered max force"
            lines.append(
                f"- Human-proxy reference for {metric_label}: scene-level geometric ratio {float(human_row['human_proxy_paired_geometric_ratio']):.3f} "
                f"over n={int(human_row['human_proxy_n'])} paired episodes."
            )
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            f"- This `{participant}` dataset is still a paired live-teleoperation screening set, so the results are best read descriptively and against the earlier human-proxy trends rather than as standalone confirmatory statistics.",
            "",
        ]
    )
    for scene in SCENE_ORDER:
        filtered_row = metric_lookup[(scene, "lowpass_filtered_max_force")]
        p95_row = metric_lookup[(scene, "contact_force_p95")]
        success_row = binary_lookup[(scene, "success")]
        low_force_row = binary_lookup[(scene, "low_force_success")]
        lines.append(
            f"- {_scene_label(scene)}: filtered max ratio {filtered_row['paired_geometric_ratio']:.3f} "
            f"with wins/losses {int(filtered_row['paired_win_count'])}/{int(filtered_row['paired_loss_count'])}; "
            f"contact-force P95 ratio {p95_row['paired_geometric_ratio']:.3f}; "
            f"success gains/losses {int(success_row['gain_count'])}/{int(success_row['loss_count'])}; "
            f"low-force-success gains/losses {int(low_force_row['gain_count'])}/{int(low_force_row['loss_count'])}."
        )
    lines.append("")
    return "\n".join(lines)


def _plot_grouped_scene_metric(ax: plt.Axes, pairs: list[dict[str, Any]], metric: str, *, show_title: bool = True) -> None:
    positions = np.arange(len(SCENE_ORDER), dtype=float)
    offset = 0.18
    baseline_data = [
        np.asarray([float(row[f"baseline_{metric}"]) for row in pairs if row["scene"] == scene], dtype=float)
        for scene in SCENE_ORDER
    ]
    residual_data = [
        np.asarray([float(row[f"residual_{metric}"]) for row in pairs if row["scene"] == scene], dtype=float)
        for scene in SCENE_ORDER
    ]
    ax.boxplot(
        baseline_data,
        positions=positions - offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="#E6E6E6", edgecolor=PALETTE["baseline"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["baseline"], linewidth=0.9),
        capprops=dict(color=PALETTE["baseline"], linewidth=0.9),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
    )
    ax.boxplot(
        residual_data,
        positions=positions + offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=PALETTE["residual_fill"], edgecolor=PALETTE["residual"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["residual"], linewidth=0.9),
        capprops=dict(color=PALETTE["residual"], linewidth=0.9),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
    )
    for idx, scene in enumerate(SCENE_ORDER):
        scene_rows = [row for row in pairs if row["scene"] == scene]
        baseline_values = np.asarray([float(row[f"baseline_{metric}"]) for row in scene_rows], dtype=float)
        residual_values = np.asarray([float(row[f"residual_{metric}"]) for row in scene_rows], dtype=float)
        jitter = np.linspace(-0.035, 0.035, max(1, len(scene_rows)))
        ax.scatter(np.full(baseline_values.size, positions[idx] - offset) + jitter[: baseline_values.size], baseline_values, s=28, color=PALETTE["baseline"], zorder=3, alpha=0.85)
        ax.scatter(np.full(residual_values.size, positions[idx] + offset) + jitter[: residual_values.size], residual_values, s=28, color=PALETTE["residual"], zorder=3, alpha=0.9)
        for j in range(min(baseline_values.size, residual_values.size)):
            ax.plot(
                [positions[idx] - offset + jitter[j], positions[idx] + offset + jitter[j]],
                [baseline_values[j], residual_values[j]],
                color=PALETTE["neutral_mid"],
                linewidth=0.9,
                alpha=0.28,
                zorder=2,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([_scene_label(scene) for scene in SCENE_ORDER])
    ax.set_yscale("log")
    ax.set_ylabel("Force (N)")
    if show_title:
        ax.set_title(_metric_label(metric), loc="left", fontsize=9.4, fontweight="bold")


def _plot_sigma7_live_force_figure(output_root: Path, pairs: list[dict[str, Any]], *, participant: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 4.6), constrained_layout=True)
    _plot_grouped_scene_metric(ax, pairs, "lowpass_filtered_max_force", show_title=False)
    handles = [
        Line2D([0], [0], marker="s", markersize=7, linewidth=0, markerfacecolor="#E6E6E6", markeredgecolor=PALETTE["baseline"], label="Baseline"),
        Line2D([0], [0], marker="s", markersize=7, linewidth=0, markerfacecolor=PALETTE["residual_fill"], markeredgecolor=PALETTE["residual"], label="Residual"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7.6)
    fig.suptitle(
        "Sigma7 Live Teleop | Low-pass filtered maximum contact force",
        x=0.10,
        ha="left",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_xlabel("Scene")
    ax.set_ylabel("Low-pass filtered max force (N)")
    ax.tick_params(axis="x", labelsize=8.2)
    ax.tick_params(axis="y", labelsize=8.0)
    stem = output_root / "figures" / "sigma7_live_scene_force_comparison"
    _save_figure(fig, stem)
    plt.close(fig)
    filtered_rows = [
        row
        for row in pairs
        if "baseline_lowpass_filtered_max_force" in row and "residual_lowpass_filtered_max_force" in row
    ]
    _write_csv(output_root / "source_data" / "sigma7_live_scene_force_comparison.csv", filtered_rows)


def _plot_sigma7_live_success_figure(output_root: Path, binary_rows: list[dict[str, Any]], *, participant: str) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    filtered = [row for row in binary_rows if row["metric"] == "success"]
    ypos: list[float] = []
    labels: list[str] = []
    categories = [
        ("gain_count", PALETTE["success_gain"], "Gain"),
        ("loss_count", PALETTE["success_loss"], "Loss"),
        ("unchanged_success_count", PALETTE["residual_fill"], "Both success"),
        ("unchanged_failure_count", PALETTE["neutral_light"], "Both fail"),
    ]
    max_n = max(int(row["n"]) for row in filtered) if filtered else 0
    for idx, scene in enumerate(SCENE_ORDER):
        row = next((entry for entry in filtered if entry["scene"] == scene), None)
        if row is None:
            continue
        y = len(SCENE_ORDER) - idx
        ypos.append(float(y))
        labels.append(_scene_label(scene))
        left = 0.0
        for key, color, label in categories:
            width = float(row[key])
            ax.barh(y, width, left=left, color=color, edgecolor="white", height=0.58, label=label if idx == 0 else None)
            if width > 0.0:
                ax.text(left + width / 2.0, y, str(int(width)), fontsize=6.6, ha="center", va="center")
            left += width
        ax.text(
            max_n + 0.35,
            y,
            f"{100.0 * float(row['baseline_rate']):.0f}% -> {100.0 * float(row['residual_rate']):.0f}%",
            fontsize=6.8,
            va="center",
            ha="left",
            color=PALETTE["neutral_dark"],
        )
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlim(0.0, max_n + 3.1)
    ax.set_xlabel("Paired insertion count")
    ax.set_title("Sigma7 Live Teleop | Success rate", loc="left", fontsize=10.0, fontweight="bold")
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["success_gain"], edgecolor="white", label="Gain"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["success_loss"], edgecolor="white", label="Loss"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["residual_fill"], edgecolor="white", label="Both success"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["neutral_light"], edgecolor="white", label="Both fail"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.8, ncol=4, columnspacing=0.9, handlelength=1.4)
    stem = output_root / "figures" / "sigma7_live_scene_success_rate_comparison"
    _save_figure(fig, stem)
    plt.close(fig)
    success_rows = [
        row
        for row in filtered
    ]
    _write_csv(output_root / "source_data" / "sigma7_live_scene_success_rate_comparison.csv", success_rows)


def _plot_sigma7_live_runtime_figure(output_root: Path, pairs: list[dict[str, Any]], *, participant: str) -> None:
    fig, ax_runtime = plt.subplots(1, 1, figsize=(5.6, 4.2), constrained_layout=True)
    positions = np.arange(len(SCENE_ORDER), dtype=float)
    offset = 0.18
    runtime_data_baseline = [
        np.asarray([float(row["baseline_runtime_seconds"]) for row in pairs if row["scene"] == scene], dtype=float)
        for scene in SCENE_ORDER
    ]
    runtime_data_residual = [
        np.asarray([float(row["residual_runtime_seconds"]) for row in pairs if row["scene"] == scene], dtype=float)
        for scene in SCENE_ORDER
    ]
    ax_runtime.boxplot(
        runtime_data_baseline,
        positions=positions - offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="#E6E6E6", edgecolor=PALETTE["baseline"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["baseline"], linewidth=0.9),
        capprops=dict(color=PALETTE["baseline"], linewidth=0.9),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
    )
    ax_runtime.boxplot(
        runtime_data_residual,
        positions=positions + offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=PALETTE["residual_fill"], edgecolor=PALETTE["residual"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["residual"], linewidth=0.9),
        capprops=dict(color=PALETTE["residual"], linewidth=0.9),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
    )
    for idx, scene in enumerate(SCENE_ORDER):
        scene_rows = [row for row in pairs if row["scene"] == scene]
        baseline_values = np.asarray([float(row["baseline_runtime_seconds"]) for row in scene_rows], dtype=float)
        residual_values = np.asarray([float(row["residual_runtime_seconds"]) for row in scene_rows], dtype=float)
        jitter = np.linspace(-0.035, 0.035, max(1, len(scene_rows)))
        ax_runtime.scatter(
            np.full(baseline_values.size, positions[idx] - offset) + jitter[: baseline_values.size],
            baseline_values,
            s=28,
            color=PALETTE["baseline"],
            zorder=3,
            alpha=0.85,
        )
        ax_runtime.scatter(
            np.full(residual_values.size, positions[idx] + offset) + jitter[: residual_values.size],
            residual_values,
            s=28,
            color=PALETTE["residual"],
            zorder=3,
            alpha=0.9,
        )
        for j in range(min(baseline_values.size, residual_values.size)):
            ax_runtime.plot(
                [positions[idx] - offset + jitter[j], positions[idx] + offset + jitter[j]],
                [baseline_values[j], residual_values[j]],
                color=PALETTE["neutral_mid"],
                linewidth=0.9,
                alpha=0.28,
                zorder=2,
            )
    handles = [
        Line2D([0], [0], marker="s", markersize=7, linewidth=0, markerfacecolor="#E6E6E6", markeredgecolor=PALETTE["baseline"], label="Baseline"),
        Line2D([0], [0], marker="s", markersize=7, linewidth=0, markerfacecolor=PALETTE["residual_fill"], markeredgecolor=PALETTE["residual"], label="Residual"),
    ]
    ax_runtime.legend(handles=handles, loc="upper right", fontsize=7.0)
    ax_runtime.set_xticks(positions)
    ax_runtime.set_xticklabels([_scene_label(scene) for scene in SCENE_ORDER])
    ax_runtime.set_xlabel("Scene")
    ax_runtime.set_ylabel("Task runtime (s)")
    fig.suptitle(
        "Sigma7 Live Teleop | Task runtime",
        x=0.10,
        ha="left",
        fontsize=10.8,
        fontweight="bold",
    )
    stem = output_root / "figures" / "sigma7_live_scene_runtime_comparison"
    _save_figure(fig, stem)
    plt.close(fig)
    source_rows = [
        {
            "scene": row["scene"],
            "participant": row["participant"],
            "episode_key": row["episode_key"],
            "episode_spec_id": row["episode_spec_id"],
            "baseline_success": row["baseline_success"],
            "residual_success": row["residual_success"],
            "baseline_runtime_seconds": row["baseline_runtime_seconds"],
            "residual_runtime_seconds": row["residual_runtime_seconds"],
        }
        for row in pairs
    ]
    _write_csv(output_root / "source_data" / "sigma7_live_scene_runtime_comparison.csv", source_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze real Sigma7 live screening results with the same force metrics used for human-proxy paired screening.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--human-proxy-stats", type=Path, default=DEFAULT_HUMAN_PROXY_STATS)
    parser.add_argument("--participant", type=str, default=DEFAULT_PARTICIPANT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _apply_publication_style()
    input_root = args.input_root.expanduser().resolve()
    participant = str(args.participant)
    output_root = (args.output_root if args.output_root is not None else _default_output_root(participant)).expanduser().resolve()

    all_pairs: list[dict[str, Any]] = []
    run_selection_rows: list[dict[str, Any]] = []
    scene_metric_rows: list[dict[str, Any]] = []
    binary_rows: list[dict[str, Any]] = []
    scene_counts: dict[str, int] = {}

    for scene in SCENE_ORDER:
        scene_pairs, audit_rows = _load_scene_pairs(input_root, scene, participant)
        if not scene_pairs:
            raise ValueError(f"Expected at least 1 paired episode for {scene} participant {participant}, found 0.")
        scene_counts[scene] = len(scene_pairs)
        all_pairs.extend(scene_pairs)
        run_selection_rows.extend(audit_rows)

        for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"):
            scene_metric_rows.append({"scene": scene, **_metric_summary_from_pairs(scene_pairs, metric)})

        for metric in ("success", "low_force_success"):
            baseline = np.asarray([bool(row[f"baseline_{metric}"]) for row in scene_pairs], dtype=bool)
            residual = np.asarray([bool(row[f"residual_{metric}"]) for row in scene_pairs], dtype=bool)
            binary_rows.append(
                {
                    "scene": scene,
                    "metric": metric,
                    "n": int(baseline.size),
                    "baseline_rate": float(np.mean(baseline)),
                    "residual_rate": float(np.mean(residual)),
                    "gain_count": int(np.sum((~baseline) & residual)),
                    "loss_count": int(np.sum(baseline & (~residual))),
                    "unchanged_success_count": int(np.sum(baseline & residual)),
                    "unchanged_failure_count": int(np.sum((~baseline) & (~residual))),
                }
            )

    human_proxy_lookup = _load_human_proxy_scene_stats(args.human_proxy_stats.expanduser().resolve())
    human_proxy_rows: list[dict[str, Any]] = []
    for scene in SCENE_ORDER:
        human_scene = HUMAN_PROXY_SCENE_MAP[scene]
        for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"):
            row = human_proxy_lookup.get((human_scene, metric))
            if row is None:
                continue
            human_proxy_rows.append(
                {
                    "scene": scene,
                    "metric": metric,
                    "human_proxy_scene": human_scene,
                    "human_proxy_baseline_median": float(row["baseline_median"]),
                    "human_proxy_residual_median": float(row["residual_median"]),
                    "human_proxy_paired_geometric_ratio": float(row["paired_geometric_ratio"]),
                    "human_proxy_win_rate": float(row["paired_win_rate"]),
                    "human_proxy_n": int(row["n"]),
                }
            )

    summary_text = _render_summary(
        participant=participant,
        scene_metric_rows=scene_metric_rows,
        binary_rows=binary_rows,
        human_proxy_rows=human_proxy_rows,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    _plot_sigma7_live_force_figure(output_root, all_pairs, participant=participant)
    _plot_sigma7_live_success_figure(output_root, binary_rows, participant=participant)
    _plot_sigma7_live_runtime_figure(output_root, all_pairs, participant=participant)
    _write_csv(output_root / "sigma7_live_paired_episode_metrics.csv", all_pairs)
    _write_csv(output_root / "sigma7_live_scene_metric_summary.csv", scene_metric_rows)
    _write_csv(output_root / "sigma7_live_binary_summary.csv", binary_rows)
    _write_csv(output_root / "sigma7_live_run_selection_audit.csv", run_selection_rows)
    _write_csv(output_root / "sigma7_live_human_proxy_reference.csv", human_proxy_rows)
    _write_json(
        output_root / "sigma7_live_analysis_manifest.json",
        {
            "input_root": str(input_root),
            "output_root": str(output_root),
            "participant": participant,
            "human_proxy_stats": str(args.human_proxy_stats.expanduser().resolve()),
            "scene_counts": scene_counts,
            "force_preprocessing": {
                "filter_order": DEFAULT_FILTER_ORDER,
                "filter_cutoff_hz": DEFAULT_FILTER_CUTOFF_HZ,
                "sensitivity_cutoffs_hz": list(DEFAULT_SENSITIVITY_CUTOFFS_HZ),
                "sustained_duration_ms": DEFAULT_SUSTAINED_DURATION_MS,
                "catastrophic_threshold_n": RAW_CATASTROPHIC_THRESHOLD,
            },
            "scene_metric_rows": _json_ready(scene_metric_rows),
            "binary_rows": _json_ready(binary_rows),
            "figures": {
                "sigma7_live_scene_force_comparison": str(output_root / "figures" / "sigma7_live_scene_force_comparison.svg"),
                "sigma7_live_scene_success_rate_comparison": str(output_root / "figures" / "sigma7_live_scene_success_rate_comparison.svg"),
                "sigma7_live_scene_runtime_comparison": str(output_root / "figures" / "sigma7_live_scene_runtime_comparison.svg"),
            },
        },
    )
    (output_root / "sigma7_live_analysis_summary.md").write_text(summary_text + "\n", encoding="utf-8")
    print(f"wrote_sigma7_live_analysis={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
