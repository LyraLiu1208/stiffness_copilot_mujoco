from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

MPLCONFIGDIR = Path("/private/tmp/matplotlib-cache")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))
XDG_CACHE_HOME = Path("/private/tmp/.cache")
XDG_CACHE_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(XDG_CACHE_HOME))

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy import signal, stats


ROOT = Path(__file__).resolve().parents[1]

SCENE_ORDER = ("circle", "polygon_circle_logic_v1", "star_circle_logic_v1")
SCENE_LABELS = {
    "circle": "Circle",
    "polygon_circle_logic_v1": "Polygon",
    "star_circle_logic_v1": "Star",
}
FAMILY_ORDER = (
    "direct_insertion",
    "diagonal_insertion",
    "lateral_sweep_insertion",
    "arc_approach_insertion",
    "decaying_spiral_insertion",
)
DEFAULT_SCENE_ROOTS = {
    "circle": ROOT
    / "artifacts"
    / "v2_complete_v6_6d_full_axis_v1"
    / "circle"
    / "paired_screening_raw"
    / "circle"
    / "circle_calibrated_v1_paired_raw_40ep_seed9201_circle_temporal_h2_dinov3_residual_bc_policy_6d",
    "polygon_circle_logic_v1": ROOT
    / "artifacts"
    / "v2_complete_v6_6d_full_axis_v1"
    / "polygon_circle_logic_v1"
    / "paired_screening_raw"
    / "polygon_circle_logic_v1"
    / "polygon_circle_logic_v1_paired_raw_40ep_seed9202_polygon_circle_logic_v1_temporal_h2_dinov3_residual_bc_policy_6d",
    "star_circle_logic_v1": ROOT
    / "artifacts"
    / "v2_complete_v6_6d_full_axis_v1"
    / "star_circle_logic_v1"
    / "paired_screening_raw"
    / "star_circle_logic_v1"
    / "star_circle_logic_v1_paired_raw_40ep_seed9203_star_circle_logic_v1_temporal_h2_dinov3_residual_bc_policy_6d",
}
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "paired_screening_6d_figure_package"
LOW_FORCE_SUCCESS_THRESHOLD = 200.0
RAW_CATASTROPHIC_THRESHOLD = 1000.0
DEFAULT_FILTER_ORDER = 4
DEFAULT_FILTER_CUTOFF_HZ = 40.0
DEFAULT_SENSITIVITY_CUTOFFS_HZ = (20.0, 40.0, 80.0)
DEFAULT_SUSTAINED_DURATION_MS = 20.0
DEFAULT_BOOTSTRAP_RESAMPLES = 4000
DEFAULT_RANDOM_SEED = 20260710
ANALYSIS_SCOPE_EXPLORATORY = "exploratory_screening"

PALETTE = {
    "baseline": "#767676",
    "baseline_fill": "#D9D9D9",
    "residual": "#0F4D92",
    "residual_fill": "#AFC6E8",
    "success_gain": "#2E9E44",
    "success_loss": "#B64342",
    "neutral_dark": "#272727",
    "neutral_mid": "#767676",
    "neutral_light": "#CFCECE",
    "accent_orange": "#D97706",
    "grid": "#D7D7D7",
}

FAMILY_SHORT_LABELS = {
    "direct_insertion": "direct",
    "diagonal_insertion": "diagonal",
    "lateral_sweep_insertion": "lateral sweep",
    "arc_approach_insertion": "arc approach",
    "decaying_spiral_insertion": "spiral",
}
REPRESENTATIVE_ROLE_ORDER = (
    "residual_rescue",
    "neutral_pair",
    "residual_regression",
    "catastrophic_or_spike_suspicious",
)
REPRESENTATIVE_ROLE_LABELS = {
    "residual_rescue": "Residual rescue",
    "neutral_pair": "Neutral pair",
    "residual_regression": "Residual regression",
    "catastrophic_or_spike_suspicious": "Catastrophic or spike-suspicious",
}
SUBSET_SHORT_LABELS = {
    "baseline_raw_max_ge_100N": "baseline raw max\n>= 100 N",
    "baseline_raw_max_ge_150N": "baseline raw max\n>= 150 N",
    "baseline_raw_max_ge_200N": "baseline raw max\n>= 200 N",
    "baseline_failure": "baseline\nfailure",
    "baseline_non_low_force_success": "baseline non-\nlow-force success",
}


@dataclass(frozen=True)
class FilterConfig:
    force_logging_sampling_frequency_hz: float
    butterworth_order: int
    cutoff_hz: float
    normalized_cutoff: float
    zero_phase_filter: str
    padding_strategy: str
    short_episode_handling: str
    force_magnitude_definition: str
    filter_input_representation: str


def _apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
        }
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_ready(value) for key, value in row.items()})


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


def _parse_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _safe_scene_label(scene: str) -> str:
    return SCENE_LABELS.get(scene, scene)


def _safe_family_label(family: str) -> str:
    return FAMILY_SHORT_LABELS.get(family, family.replace("_", " "))


def _family_sort_key(family: str) -> tuple[int, str]:
    if family in FAMILY_ORDER:
        return (FAMILY_ORDER.index(family), family)
    return (len(FAMILY_ORDER), family)


def _median_dt_seconds(time_s: np.ndarray) -> float:
    if time_s.size < 2:
        raise ValueError("Need at least two time samples to infer the logging frequency.")
    dt = np.diff(time_s)
    dt = dt[dt > 0.0]
    if dt.size == 0:
        raise ValueError("Could not infer a positive logging timestep from the trace.")
    return float(np.median(dt))


def _contiguous_run_lengths(mask: np.ndarray) -> list[int]:
    runs: list[int] = []
    count = 0
    for flag in mask.astype(bool):
        if flag:
            count += 1
        elif count > 0:
            runs.append(count)
            count = 0
    if count > 0:
        runs.append(count)
    return runs


def _extract_force_components(trace_rows: list[dict[str, Any]]) -> np.ndarray:
    components: list[np.ndarray] = []
    for row in trace_rows:
        if "contact_force_world" in row:
            vec = np.asarray(row["contact_force_world"], dtype=float).reshape(-1)
            if vec.size == 3:
                components.append(vec)
                continue
        normal = float(row.get("normal_force", 0.0))
        tangential = float(row.get("tangential_force", 0.0))
        components.append(np.asarray([normal, tangential, 0.0], dtype=float))
    return np.stack(components, axis=0) if components else np.zeros((0, 3), dtype=float)


def _extract_contact_mask(trace_rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [bool(row.get("contact_state", row.get("in_contact", False))) for row in trace_rows],
        dtype=bool,
    )


def _extract_time(trace_rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([float(row.get("time", 0.0)) for row in trace_rows], dtype=float)


def _extract_torque_saturated(trace_rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([bool(row.get("torque_saturated", False)) for row in trace_rows], dtype=bool)


def _butterworth_sos(fs_hz: float, cutoff_hz: float, order: int) -> np.ndarray:
    nyquist = 0.5 * fs_hz
    if not (0.0 < cutoff_hz < nyquist):
        raise ValueError(
            f"cutoff_hz must be between 0 and Nyquist ({nyquist:.3f} Hz), observed {cutoff_hz:.3f} Hz."
        )
    normalized_cutoff = cutoff_hz / nyquist
    return signal.butter(int(order), normalized_cutoff, btype="lowpass", output="sos")


def _filter_force_components(
    force_components: np.ndarray,
    *,
    fs_hz: float,
    cutoff_hz: float,
    order: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if force_components.shape[0] == 0:
        return np.zeros(0, dtype=float), {"filter_applied": False, "reason": "empty_trace", "padlen": 0}
    if force_components.shape[0] < 4:
        return np.linalg.norm(force_components, axis=1), {
            "filter_applied": False,
            "reason": "short_trace_passthrough",
            "padlen": 0,
        }

    sos = _butterworth_sos(fs_hz, cutoff_hz, order)
    padlen = min(force_components.shape[0] - 1, max(1, 3 * (2 * len(sos) + 1)))
    if padlen < 1:
        return np.linalg.norm(force_components, axis=1), {
            "filter_applied": False,
            "reason": "padlen_too_short_passthrough",
            "padlen": int(padlen),
        }
    filtered_components = signal.sosfiltfilt(sos, force_components, axis=0, padtype="odd", padlen=int(padlen))
    return np.linalg.norm(filtered_components, axis=1), {
        "filter_applied": True,
        "reason": "ok",
        "padlen": int(padlen),
    }


def _contact_only_percentile(values: np.ndarray, mask: np.ndarray, percentile: float) -> float:
    subset = values[mask]
    if subset.size == 0:
        return 0.0
    return float(np.percentile(subset, percentile))


def _moving_average_max(values: np.ndarray, window: int = 5) -> float:
    if values.size == 0:
        return 0.0
    window = max(1, min(int(window), int(values.size)))
    kernel = np.ones(window, dtype=float) / float(window)
    filtered = np.convolve(values, kernel, mode="same")
    return float(np.max(filtered))


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    rng: np.random.Generator,
    resamples: int,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    if values.size == 1:
        val = float(stat_fn(values))
        return (val, val)
    indices = rng.integers(0, values.size, size=(int(resamples), values.size))
    sampled = values[indices]
    stats_values = np.apply_along_axis(stat_fn, 1, sampled)
    lo = float(np.percentile(stats_values, 100.0 * alpha / 2.0))
    hi = float(np.percentile(stats_values, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def _mean_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float] | None:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    if values.size == 1:
        val = float(values[0])
        return (val, val)
    mean = float(np.mean(values))
    sem = float(np.std(values, ddof=1) / math.sqrt(values.size))
    if not np.isfinite(sem) or sem == 0.0:
        return (mean, mean)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df=values.size - 1))
    return (mean - tcrit * sem, mean + tcrit * sem)


def _rank_biserial_effect(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    pos = float(np.sum(ranks[nonzero > 0.0]))
    neg = float(np.sum(ranks[nonzero < 0.0]))
    denom = pos + neg
    if denom <= 0.0:
        return 0.0
    return float((pos - neg) / denom)


def _wilcoxon_or_sign_test(differences: np.ndarray) -> dict[str, Any]:
    nonzero = np.asarray([float(value) for value in differences if abs(float(value)) > 0.0], dtype=float)
    if nonzero.size == 0:
        return {
            "primary_test": "sign_test",
            "primary_statistic": 0.0,
            "primary_pvalue": 1.0,
            "robust_effect_size": 0.0,
            "test_note": "All paired differences are zero.",
        }

    try:
        wilcoxon = stats.wilcoxon(nonzero)
        return {
            "primary_test": "wilcoxon_signed_rank",
            "primary_statistic": float(wilcoxon.statistic),
            "primary_pvalue": float(wilcoxon.pvalue),
            "robust_effect_size": _rank_biserial_effect(nonzero),
            "test_note": "",
        }
    except ValueError:
        positives = int(np.sum(nonzero > 0.0))
        negatives = int(np.sum(nonzero < 0.0))
        discordant = positives + negatives
        if discordant == 0:
            pvalue = 1.0
        else:
            pvalue = float(stats.binomtest(min(positives, negatives), discordant, 0.5, alternative="two-sided").pvalue)
        return {
            "primary_test": "exact_sign_test",
            "primary_statistic": float(min(positives, negatives)),
            "primary_pvalue": pvalue,
            "robust_effect_size": float((positives - negatives) / discordant) if discordant > 0 else 0.0,
            "test_note": "Wilcoxon was unstable because of ties or a very small effective sample.",
        }


def _paired_t_sensitivity(differences: np.ndarray) -> dict[str, Any]:
    differences = np.asarray(differences, dtype=float)
    if differences.size == 0:
        return {
            "ttest_pvalue": None,
            "ttest_statistic": None,
            "ttest_cohen_dz": None,
            "ttest_mean_log_effect": None,
            "ttest_mean_log_effect_ci_low": None,
            "ttest_mean_log_effect_ci_high": None,
        }
    if differences.size == 1:
        return {
            "ttest_pvalue": None,
            "ttest_statistic": None,
            "ttest_cohen_dz": None,
            "ttest_mean_log_effect": float(differences[0]),
            "ttest_mean_log_effect_ci_low": float(differences[0]),
            "ttest_mean_log_effect_ci_high": float(differences[0]),
        }
    test = stats.ttest_1samp(differences, 0.0)
    mean_ci = _mean_ci(differences)
    std = float(np.std(differences, ddof=1))
    return {
        "ttest_pvalue": float(test.pvalue),
        "ttest_statistic": float(test.statistic),
        "ttest_cohen_dz": float(np.mean(differences) / std) if std > 0.0 else 0.0,
        "ttest_mean_log_effect": float(np.mean(differences)),
        "ttest_mean_log_effect_ci_low": None if mean_ci is None else float(mean_ci[0]),
        "ttest_mean_log_effect_ci_high": None if mean_ci is None else float(mean_ci[1]),
    }


def _shapiro_diagnostic(differences: np.ndarray) -> dict[str, Any]:
    differences = np.asarray(differences, dtype=float)
    if differences.size < 3:
        return {"shapiro_statistic": None, "shapiro_pvalue": None}
    test = stats.shapiro(differences)
    return {"shapiro_statistic": float(test.statistic), "shapiro_pvalue": float(test.pvalue)}


def _holm_adjust(rows: list[dict[str, Any]], *, pvalue_key: str, adjusted_key: str) -> None:
    indexed = [(idx, float(row[pvalue_key])) for idx, row in enumerate(rows) if row.get(pvalue_key) is not None]
    if not indexed:
        return
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    adjusted: list[float] = [0.0] * m
    running_max = 0.0
    for rank, (_, pvalue) in enumerate(indexed):
        candidate = min(1.0, (m - rank) * pvalue)
        running_max = max(running_max, candidate)
        adjusted[rank] = running_max
    for (idx, _), value in zip(indexed, adjusted, strict=False):
        rows[idx][adjusted_key] = float(value)


def _bh_adjust(rows: list[dict[str, Any]], *, pvalue_key: str, adjusted_key: str) -> None:
    indexed = [(idx, float(row[pvalue_key])) for idx, row in enumerate(rows) if row.get(pvalue_key) is not None]
    if not indexed:
        return
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    adjusted: list[float] = [0.0] * m
    running_min = 1.0
    for rev_rank, (_, pvalue) in enumerate(reversed(indexed), start=1):
        rank = m - rev_rank + 1
        candidate = min(1.0, pvalue * m / rank)
        running_min = min(running_min, candidate)
        adjusted[m - rev_rank] = running_min
    for (idx, _), value in zip(indexed, adjusted, strict=False):
        rows[idx][adjusted_key] = float(value)


def _binary_transition_counts(baseline: np.ndarray, residual: np.ndarray) -> dict[str, int]:
    baseline = baseline.astype(bool)
    residual = residual.astype(bool)
    return {
        "gain": int(np.sum((~baseline) & residual)),
        "loss": int(np.sum(baseline & (~residual))),
        "unchanged_success": int(np.sum(baseline & residual)),
        "unchanged_failure": int(np.sum((~baseline) & (~residual))),
    }


def _binary_bootstrap_ci(
    baseline: np.ndarray,
    residual: np.ndarray,
    *,
    rng: np.random.Generator,
    resamples: int,
) -> tuple[float, float] | None:
    n = baseline.size
    if n == 0:
        return None
    indices = rng.integers(0, n, size=(int(resamples), n))
    sampled_baseline = baseline[indices]
    sampled_residual = residual[indices]
    deltas = np.mean(sampled_residual.astype(float) - sampled_baseline.astype(float), axis=1)
    return (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)))


def _continuous_stats_row(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    slice_type: str,
    scene: str,
    label: str,
    exploratory: bool,
    rng: np.random.Generator,
    bootstrap_resamples: int,
) -> dict[str, Any]:
    baseline = np.asarray([float(row[f"baseline_{metric}"]) for row in rows], dtype=float)
    residual = np.asarray([float(row[f"residual_{metric}"]) for row in rows], dtype=float)
    log_diff = np.log10(residual + 1.0) - np.log10(baseline + 1.0)
    win = int(np.sum(residual < baseline))
    loss = int(np.sum(residual > baseline))
    ties = int(np.sum(np.isclose(residual, baseline, atol=1e-12, rtol=0.0)))
    ci_log = _bootstrap_ci(log_diff, np.median, rng=rng, resamples=bootstrap_resamples)
    median_log_effect = float(np.median(log_diff)) if log_diff.size else 0.0
    primary = _wilcoxon_or_sign_test(log_diff)
    sensitivity = _paired_t_sensitivity(log_diff)
    shapiro = _shapiro_diagnostic(log_diff)
    return {
        "slice_type": slice_type,
        "scene": scene,
        "slice_label": label,
        "metric": metric,
        "exploratory": exploratory,
        "n": int(log_diff.size),
        "baseline_mean": float(np.mean(baseline)) if baseline.size else None,
        "baseline_median": float(np.median(baseline)) if baseline.size else None,
        "baseline_p95": float(np.percentile(baseline, 95.0)) if baseline.size else None,
        "residual_mean": float(np.mean(residual)) if residual.size else None,
        "residual_median": float(np.median(residual)) if residual.size else None,
        "residual_p95": float(np.percentile(residual, 95.0)) if residual.size else None,
        "paired_log_effect_median": median_log_effect,
        "paired_geometric_ratio": float(10.0**median_log_effect),
        "paired_log_effect_ci_low": None if ci_log is None else float(ci_log[0]),
        "paired_log_effect_ci_high": None if ci_log is None else float(ci_log[1]),
        "paired_geometric_ratio_ci_low": None if ci_log is None else float(10.0 ** ci_log[0]),
        "paired_geometric_ratio_ci_high": None if ci_log is None else float(10.0 ** ci_log[1]),
        "paired_win_rate": float(win / max(1, log_diff.size)),
        "paired_win_count": win,
        "paired_loss_count": loss,
        "paired_tie_count": ties,
        **primary,
        **sensitivity,
        **shapiro,
        "raw_pvalue": primary["primary_pvalue"],
        "adjusted_pvalue": None,
    }


def _binary_stats_row(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    slice_type: str,
    scene: str,
    label: str,
    exploratory: bool,
    rng: np.random.Generator,
    bootstrap_resamples: int,
) -> dict[str, Any]:
    baseline = np.asarray([bool(row[f"baseline_{metric}"]) for row in rows], dtype=bool)
    residual = np.asarray([bool(row[f"residual_{metric}"]) for row in rows], dtype=bool)
    counts = _binary_transition_counts(baseline, residual)
    discordant = counts["gain"] + counts["loss"]
    note = ""
    if discordant == 0:
        pvalue = None
        note = "No events observed; no discordant pairs; paired test not informative."
    else:
        pvalue = float(stats.binomtest(min(counts["gain"], counts["loss"]), discordant, 0.5, alternative="two-sided").pvalue)
    risk_diff = float(np.mean(residual.astype(float) - baseline.astype(float))) if baseline.size else 0.0
    ci = _binary_bootstrap_ci(baseline, residual, rng=rng, resamples=bootstrap_resamples)
    return {
        "slice_type": slice_type,
        "scene": scene,
        "slice_label": label,
        "metric": metric,
        "exploratory": exploratory,
        "n": int(baseline.size),
        "baseline_rate": float(np.mean(baseline)) if baseline.size else None,
        "residual_rate": float(np.mean(residual)) if residual.size else None,
        "gain_count": counts["gain"],
        "loss_count": counts["loss"],
        "unchanged_success_count": counts["unchanged_success"],
        "unchanged_failure_count": counts["unchanged_failure"],
        "discordant_count": discordant,
        "paired_risk_difference": risk_diff,
        "paired_risk_difference_ci_low": None if ci is None else float(ci[0]),
        "paired_risk_difference_ci_high": None if ci is None else float(ci[1]),
        "raw_pvalue": pvalue,
        "adjusted_pvalue": None,
        "test_name": "exact_mcnemar",
        "test_note": note,
    }


def _sample_rate_summary(values: Iterable[float]) -> dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    return {
        "mean_hz": float(np.mean(arr)),
        "median_hz": float(np.median(arr)),
        "min_hz": float(np.min(arr)),
        "max_hz": float(np.max(arr)),
        "std_hz": float(np.std(arr)),
    }


def _save_figure(fig: mpl.figure.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.10, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def _scene_root_from_args(args: argparse.Namespace, scene: str) -> Path:
    if scene == "circle":
        return args.circle_root
    if scene == "polygon_circle_logic_v1":
        return args.polygon_root
    if scene == "star_circle_logic_v1":
        return args.star_root
    raise KeyError(scene)


def _load_scene_episode_rows(scene_root: Path) -> list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]]:
    manifests = sorted(scene_root.rglob("episode_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No episode manifests found under {scene_root}")
    out: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for manifest_path in manifests:
        manifest = _read_json(manifest_path)
        episode_dir = Path(manifest["episode_dir"])
        baseline_trace = _read_jsonl(episode_dir / "baseline_trace.jsonl")
        residual_trace = _read_jsonl(episode_dir / "residual_trace.jsonl")
        out.append((manifest, manifest["baseline"], baseline_trace, residual_trace))
    return out


def _condition_metrics(
    *,
    trace_rows: list[dict[str, Any]],
    summary_row: dict[str, Any],
    termination_reason: str | None,
    filter_order: int,
    main_cutoff_hz: float,
    sensitivity_cutoffs_hz: tuple[float, ...],
    sustained_duration_ms: float,
    catastrophic_threshold: float,
) -> dict[str, Any]:
    time_s = _extract_time(trace_rows)
    contact_mask = _extract_contact_mask(trace_rows)
    torque_saturated = _extract_torque_saturated(trace_rows)
    components = _extract_force_components(trace_rows)
    raw_force_magnitude = np.linalg.norm(components, axis=1) if components.size else np.zeros(0, dtype=float)
    dt = _median_dt_seconds(time_s)
    fs_hz = 1.0 / dt
    cutoff_values = tuple(sorted(set(float(value) for value in (main_cutoff_hz, *sensitivity_cutoffs_hz))))
    filtered_by_cutoff: dict[float, np.ndarray] = {}
    filter_notes: dict[float, dict[str, Any]] = {}
    for cutoff_hz in cutoff_values:
        filtered_force, note = _filter_force_components(components, fs_hz=fs_hz, cutoff_hz=cutoff_hz, order=filter_order)
        filtered_by_cutoff[float(cutoff_hz)] = filtered_force
        filter_notes[float(cutoff_hz)] = note

    filtered_main = filtered_by_cutoff[float(main_cutoff_hz)]
    raw_above = raw_force_magnitude >= float(catastrophic_threshold)
    filtered_above = filtered_main >= float(catastrophic_threshold)
    sustained_samples_required = max(1, int(math.ceil((float(sustained_duration_ms) / 1000.0) * fs_hz)))
    raw_run_lengths = _contiguous_run_lengths(raw_above)
    filtered_run_lengths = _contiguous_run_lengths(filtered_above & contact_mask)
    raw_sample_count = int(np.sum(raw_above))
    raw_longest_run = int(max(raw_run_lengths, default=0))
    filtered_longest_run = int(max(filtered_run_lengths, default=0))
    raw_max_force = float(np.max(raw_force_magnitude)) if raw_force_magnitude.size else 0.0
    filtered_contact_force = filtered_main[contact_mask]
    filtered_max_force = float(np.max(filtered_contact_force)) if filtered_contact_force.size else 0.0
    contact_force_p95 = _contact_only_percentile(raw_force_magnitude, contact_mask, 95.0)
    moving_average_short_max_force = _moving_average_max(raw_force_magnitude, window=5)
    raw_catastrophic = bool(raw_max_force >= float(catastrophic_threshold))
    sustained_catastrophic = bool(filtered_longest_run >= sustained_samples_required and filtered_max_force >= float(catastrophic_threshold))
    torque_saturated_any = bool(np.any(torque_saturated))
    spike_like = (
        raw_catastrophic
        and not sustained_catastrophic
        and raw_sample_count <= max(2, sustained_samples_required // 4)
        and filtered_max_force < float(catastrophic_threshold)
        and not torque_saturated_any
        and str(termination_reason) != "torque_saturation"
    )
    physical_like = bool(sustained_catastrophic or torque_saturated_any or str(termination_reason) == "torque_saturation")
    if not raw_catastrophic:
        catastrophic_class = "none"
    elif spike_like and not physical_like:
        catastrophic_class = "numerical_spike"
    elif physical_like and not spike_like:
        catastrophic_class = "physical_jamming"
    else:
        catastrophic_class = "mixed"

    return {
        "sampling_frequency_hz": float(fs_hz),
        "sampling_dt_s": float(dt),
        "contact_sample_count": int(np.sum(contact_mask)),
        "contact_duration_s": float(np.sum(contact_mask) * dt),
        "raw_force_magnitude": raw_force_magnitude.tolist(),
        "filtered_force_magnitude_main": filtered_main.tolist(),
        "contact_mask": contact_mask.astype(int).tolist(),
        "time_s": time_s.tolist(),
        "raw_max_force": raw_max_force,
        "contact_force_p95": contact_force_p95,
        "lowpass_filtered_max_force": filtered_max_force,
        "moving_average_short_max_force": moving_average_short_max_force,
        "raw_catastrophic": raw_catastrophic,
        "sustained_catastrophic": sustained_catastrophic,
        "raw_catastrophic_sample_count": raw_sample_count,
        "raw_catastrophic_longest_run_samples": raw_longest_run,
        "raw_catastrophic_longest_run_ms": float(raw_longest_run * dt * 1000.0),
        "filtered_catastrophic_longest_run_samples": filtered_longest_run,
        "filtered_catastrophic_longest_run_ms": float(filtered_longest_run * dt * 1000.0),
        "torque_saturated_any": torque_saturated_any,
        "terminal_condition": termination_reason,
        "catastrophic_classification": catastrophic_class,
        "success": bool(summary_row.get("success", summary_row.get("depth_reached", False))),
        "low_force_success": bool(summary_row.get("low_force_success", False)),
        "termination_reason": summary_row.get("termination_reason", termination_reason),
        "filter_cutoff_sensitivity": {
            f"{cutoff_hz:g}Hz": {
                "lowpass_filtered_max_force": float(np.max(filtered_by_cutoff[cutoff_hz][contact_mask])) if np.any(contact_mask) else 0.0,
                "filter_applied": bool(filter_notes[cutoff_hz]["filter_applied"]),
                "filter_note": str(filter_notes[cutoff_hz]["reason"]),
                "padlen": int(filter_notes[cutoff_hz]["padlen"]),
            }
            for cutoff_hz in cutoff_values
        },
    }


def _pair_row(
    *,
    scene: str,
    manifest: dict[str, Any],
    baseline_metrics: dict[str, Any],
    residual_metrics: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "scene": scene,
        "scene_label": _safe_scene_label(scene),
        "trajectory_family": str(manifest["trajectory_family"]),
        "trajectory_family_id": int(manifest["trajectory_family_id"]),
        "episode_id": int(manifest["episode_id"]),
        "episode_order": int(manifest["episode_order"]),
        "episode_spec_id": str(manifest["episode_spec_id"]),
        "policy_path": str(manifest["policy_path"]),
        "paired_seed": int(manifest["paired_seed"]),
        "baseline_termination_reason": str(baseline_metrics["termination_reason"]),
        "residual_termination_reason": str(residual_metrics["termination_reason"]),
    }
    for prefix, metrics in (("baseline", baseline_metrics), ("residual", residual_metrics)):
        for key, value in metrics.items():
            if key in {"raw_force_magnitude", "filtered_force_magnitude_main", "contact_mask", "time_s", "filter_cutoff_sensitivity"}:
                continue
            row[f"{prefix}_{key}"] = value

    for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force", "moving_average_short_max_force"):
        baseline_value = float(row[f"baseline_{metric}"])
        residual_value = float(row[f"residual_{metric}"])
        row[f"{metric}_difference"] = residual_value - baseline_value
        row[f"{metric}_log_difference"] = float(np.log10(residual_value + 1.0) - np.log10(baseline_value + 1.0))

    for outcome in ("success", "low_force_success", "raw_catastrophic", "sustained_catastrophic"):
        baseline_value = bool(row[f"baseline_{outcome}"])
        residual_value = bool(row[f"residual_{outcome}"])
        if (not baseline_value) and residual_value:
            transition = "gain"
        elif baseline_value and (not residual_value):
            transition = "loss"
        elif baseline_value and residual_value:
            transition = "unchanged_positive"
        else:
            transition = "unchanged_negative"
        row[f"{outcome}_transition"] = transition
    return row


def _paired_subset_rows(all_rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    subsets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for scene in SCENE_ORDER:
        scene_rows = [row for row in all_rows if row["scene"] == scene]
        subsets[(scene, "baseline_raw_max_ge_100N")] = [row for row in scene_rows if float(row["baseline_raw_max_force"]) >= 100.0]
        subsets[(scene, "baseline_raw_max_ge_150N")] = [row for row in scene_rows if float(row["baseline_raw_max_force"]) >= 150.0]
        subsets[(scene, "baseline_raw_max_ge_200N")] = [row for row in scene_rows if float(row["baseline_raw_max_force"]) >= 200.0]
        subsets[(scene, "baseline_failure")] = [row for row in scene_rows if not bool(row["baseline_success"])]
        subsets[(scene, "baseline_non_low_force_success")] = [row for row in scene_rows if not bool(row["baseline_low_force_success"])]
    return subsets


def _build_statistics(
    all_rows: list[dict[str, Any]],
    *,
    rng_seed: int,
    bootstrap_resamples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    continuous_rows: list[dict[str, Any]] = []
    binary_rows: list[dict[str, Any]] = []
    normality_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []

    metrics_continuous = ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force", "moving_average_short_max_force")
    metrics_binary = ("success", "low_force_success", "raw_catastrophic", "sustained_catastrophic")
    subsets = _paired_subset_rows(all_rows)

    for scene in SCENE_ORDER:
        scene_rows = [row for row in all_rows if row["scene"] == scene]
        if not scene_rows:
            continue
        for metric in metrics_continuous:
            row = _continuous_stats_row(
                scene_rows,
                metric=metric,
                slice_type="scene",
                scene=scene,
                label="scene_overall",
                exploratory=True,
                rng=np.random.default_rng(rng_seed + len(continuous_rows)),
                bootstrap_resamples=bootstrap_resamples,
            )
            continuous_rows.append(row)
            normality_rows.append(
                {
                    "slice_type": "scene",
                    "scene": scene,
                    "slice_label": "scene_overall",
                    "metric": metric,
                    "n": row["n"],
                    "shapiro_statistic": row["shapiro_statistic"],
                    "shapiro_pvalue": row["shapiro_pvalue"],
                }
            )
        for metric in metrics_binary:
            binary_rows.append(
                _binary_stats_row(
                    scene_rows,
                    metric=metric,
                    slice_type="scene",
                    scene=scene,
                    label="scene_overall",
                    exploratory=True,
                    rng=np.random.default_rng(rng_seed + 1000 + len(binary_rows)),
                    bootstrap_resamples=bootstrap_resamples,
                )
            )

        for family in sorted({str(row["trajectory_family"]) for row in scene_rows}, key=_family_sort_key):
            family_rows = [row for row in scene_rows if row["trajectory_family"] == family]
            for metric in metrics_continuous:
                row = _continuous_stats_row(
                    family_rows,
                    metric=metric,
                    slice_type="family",
                    scene=scene,
                    label=family,
                    exploratory=True,
                    rng=np.random.default_rng(rng_seed + 2000 + len(continuous_rows)),
                    bootstrap_resamples=bootstrap_resamples,
                )
                continuous_rows.append(row)
                normality_rows.append(
                    {
                        "slice_type": "family",
                        "scene": scene,
                        "slice_label": family,
                        "metric": metric,
                        "n": row["n"],
                        "shapiro_statistic": row["shapiro_statistic"],
                        "shapiro_pvalue": row["shapiro_pvalue"],
                    }
                )
            for metric in ("success", "low_force_success"):
                binary_rows.append(
                    _binary_stats_row(
                        family_rows,
                        metric=metric,
                        slice_type="family",
                        scene=scene,
                        label=family,
                        exploratory=True,
                        rng=np.random.default_rng(rng_seed + 3000 + len(binary_rows)),
                        bootstrap_resamples=bootstrap_resamples,
                    )
                )

        for subset_label in (
            "baseline_raw_max_ge_100N",
            "baseline_raw_max_ge_150N",
            "baseline_raw_max_ge_200N",
            "baseline_failure",
            "baseline_non_low_force_success",
        ):
            subset_rows = subsets[(scene, subset_label)]
            if not subset_rows:
                continue
            for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"):
                row = _continuous_stats_row(
                    subset_rows,
                    metric=metric,
                    slice_type="difficulty_subset",
                    scene=scene,
                    label=subset_label,
                    exploratory=True,
                    rng=np.random.default_rng(rng_seed + 4000 + len(continuous_rows)),
                    bootstrap_resamples=bootstrap_resamples,
                )
                continuous_rows.append(row)
                normality_rows.append(
                    {
                        "slice_type": "difficulty_subset",
                        "scene": scene,
                        "slice_label": subset_label,
                        "metric": metric,
                        "n": row["n"],
                        "shapiro_statistic": row["shapiro_statistic"],
                        "shapiro_pvalue": row["shapiro_pvalue"],
                    }
                )
            for metric in ("success", "low_force_success"):
                binary_rows.append(
                    _binary_stats_row(
                        subset_rows,
                        metric=metric,
                        slice_type="difficulty_subset",
                        scene=scene,
                        label=subset_label,
                        exploratory=True,
                        rng=np.random.default_rng(rng_seed + 5000 + len(binary_rows)),
                        bootstrap_resamples=bootstrap_resamples,
                    )
                )

        sensitivity_values = sorted(
            {
                float(key.removesuffix("Hz"))
                for row in scene_rows
                for key in row["baseline_filter_cutoff_sensitivity"].keys()
            }
        )
        for cutoff_hz in sensitivity_values:
            values = []
            for row in scene_rows:
                baseline_value = float(row["baseline_filter_cutoff_sensitivity"][f"{cutoff_hz:g}Hz"]["lowpass_filtered_max_force"])
                residual_value = float(row["residual_filter_cutoff_sensitivity"][f"{cutoff_hz:g}Hz"]["lowpass_filtered_max_force"])
                values.append(
                    {
                        "baseline_lowpass_filtered_max_force": baseline_value,
                        "residual_lowpass_filtered_max_force": residual_value,
                    }
                )
            sensitivity_stat = _continuous_stats_row(
                values,
                metric="lowpass_filtered_max_force",
                slice_type="cutoff_sensitivity",
                scene=scene,
                label=f"{cutoff_hz:g}Hz",
                exploratory=True,
                rng=np.random.default_rng(rng_seed + 6000 + len(sensitivity_rows)),
                bootstrap_resamples=bootstrap_resamples,
            )
            sensitivity_stat["cutoff_hz"] = cutoff_hz
            sensitivity_rows.append(sensitivity_stat)

    for metric in ("contact_force_p95", "lowpass_filtered_max_force"):
        group = [row for row in continuous_rows if row["slice_type"] == "scene" and row["metric"] == metric]
        _holm_adjust(group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
    for metric in ("success", "low_force_success", "raw_catastrophic", "sustained_catastrophic"):
        group = [row for row in binary_rows if row["slice_type"] == "scene" and row["metric"] == metric]
        _holm_adjust(group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
    for scene in SCENE_ORDER:
        for metric in ("contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"):
            group = [row for row in continuous_rows if row["slice_type"] == "family" and row["scene"] == scene and row["metric"] == metric]
            _bh_adjust(group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
            subset_group = [
                row
                for row in continuous_rows
                if row["slice_type"] == "difficulty_subset" and row["scene"] == scene and row["metric"] == metric
            ]
            _bh_adjust(subset_group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
        for metric in ("success", "low_force_success"):
            group = [row for row in binary_rows if row["slice_type"] == "family" and row["scene"] == scene and row["metric"] == metric]
            _bh_adjust(group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
            subset_group = [
                row
                for row in binary_rows
                if row["slice_type"] == "difficulty_subset" and row["scene"] == scene and row["metric"] == metric
            ]
            _bh_adjust(subset_group, pvalue_key="raw_pvalue", adjusted_key="adjusted_pvalue")
    return continuous_rows, binary_rows, normality_rows, sensitivity_rows


def _forest_rows_for_main(continuous_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for scene in SCENE_ORDER:
        for metric in ("contact_force_p95", "lowpass_filtered_max_force"):
            matches = [
                row
                for row in continuous_rows
                if row["slice_type"] == "scene" and row["scene"] == scene and row["metric"] == metric
            ]
            if matches:
                out.append(matches[0])
    return out


def _binary_rows_for_main(binary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for scene in SCENE_ORDER:
        for metric in ("success", "low_force_success"):
            matches = [
                row
                for row in binary_rows
                if row["slice_type"] == "scene" and row["scene"] == scene and row["metric"] == metric
            ]
            if matches:
                out.append(matches[0])
    return out


def _family_effect_map_rows(continuous_rows: list[dict[str, Any]], binary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_binary = {
        (row["scene"], row["slice_label"], row["metric"]): row
        for row in binary_rows
        if row["slice_type"] == "family" and row["metric"] == "success"
    }
    out: list[dict[str, Any]] = []
    for scene in SCENE_ORDER:
        for family in FAMILY_ORDER:
            metric_rows = [
                row
                for row in continuous_rows
                if row["slice_type"] == "family"
                and row["scene"] == scene
                and row["slice_label"] == family
                and row["metric"] in {"contact_force_p95", "lowpass_filtered_max_force"}
            ]
            success_row = by_binary.get((scene, family, "success"))
            for row in metric_rows:
                out.append(
                    {
                        "scene": scene,
                        "family": family,
                        "metric": row["metric"],
                        "paired_geometric_ratio": row["paired_geometric_ratio"],
                        "paired_geometric_ratio_ci_low": row["paired_geometric_ratio_ci_low"],
                        "paired_geometric_ratio_ci_high": row["paired_geometric_ratio_ci_high"],
                        "paired_win_rate": row["paired_win_rate"],
                        "n": row["n"],
                        "success_gain_count": None if success_row is None else success_row["gain_count"],
                        "success_loss_count": None if success_row is None else success_row["loss_count"],
                        "adjusted_pvalue": row["adjusted_pvalue"],
                    }
                )
    return out


def _representative_episode_selection(scene_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def unique_take(candidates: list[dict[str, Any]], used_specs: set[str]) -> dict[str, Any] | None:
        for row in candidates:
            if row["episode_spec_id"] not in used_specs:
                used_specs.add(str(row["episode_spec_id"]))
                return row
        return None

    used_specs: set[str] = set()
    selections: list[dict[str, Any]] = []
    rescue_candidates = sorted(
        [row for row in scene_rows if not bool(row["baseline_success"]) and bool(row["residual_success"])],
        key=lambda row: float(row["contact_force_p95_log_difference"]),
    )
    rescue = unique_take(rescue_candidates, used_specs)
    if rescue is not None:
        selections.append({"role": "residual_rescue", **rescue})

    neutral_candidates = sorted(
        [
            row
            for row in scene_rows
            if bool(row["baseline_success"]) == bool(row["residual_success"])
            and bool(row["baseline_low_force_success"]) == bool(row["residual_low_force_success"])
        ],
        key=lambda row: abs(float(row["contact_force_p95_log_difference"])),
    )
    neutral = unique_take(neutral_candidates, used_specs)
    if neutral is not None:
        selections.append({"role": "neutral_pair", **neutral})

    regression_candidates = sorted(
        scene_rows,
        key=lambda row: float(row["contact_force_p95_log_difference"]),
        reverse=True,
    )
    regression = unique_take(regression_candidates, used_specs)
    if regression is not None:
        selections.append({"role": "residual_regression", **regression})

    catastrophic_candidates = sorted(
        [
            row
            for row in scene_rows
            if bool(row["baseline_raw_catastrophic"])
            or bool(row["residual_raw_catastrophic"])
            or str(row["baseline_catastrophic_classification"]) != "none"
            or str(row["residual_catastrophic_classification"]) != "none"
        ],
        key=lambda row: max(float(row["baseline_raw_max_force"]), float(row["residual_raw_max_force"])),
        reverse=True,
    )
    catastrophic = unique_take(catastrophic_candidates, used_specs)
    if catastrophic is not None:
        selections.append({"role": "catastrophic_or_spike_suspicious", **catastrophic})
    return selections


def _plot_pairing_schematic(ax: plt.Axes) -> None:
    ax.set_axis_off()
    ax.set_title("Paired evaluation protocol", loc="left", fontsize=9.5, fontweight="bold")
    x0, y0 = 0.08, 0.72
    width, height = 0.22, 0.14
    labels = ["Circle", "Polygon", "Star"]
    for idx, label in enumerate(labels):
        rect = Rectangle((x0 + idx * 0.26, y0), width, height, facecolor="white", edgecolor=PALETTE["neutral_mid"], linewidth=0.8)
        ax.add_patch(rect)
        ax.text(x0 + idx * 0.26 + width / 2, y0 + height / 2, label, ha="center", va="center", fontsize=8, fontweight="bold")
    spec_rect = Rectangle((0.10, 0.45), 0.22, 0.12, facecolor="#F8FAFC", edgecolor=PALETTE["neutral_mid"], linewidth=0.8)
    ax.add_patch(spec_rect)
    ax.text(0.21, 0.51, "Same episode\nspecification", ha="center", va="center", fontsize=8)
    base_rect = Rectangle((0.45, 0.60), 0.18, 0.12, facecolor=PALETTE["baseline_fill"], edgecolor=PALETTE["baseline"], linewidth=0.9)
    resid_rect = Rectangle((0.45, 0.33), 0.18, 0.12, facecolor=PALETTE["residual_fill"], edgecolor=PALETTE["residual"], linewidth=0.9)
    ax.add_patch(base_rect)
    ax.add_patch(resid_rect)
    ax.text(0.54, 0.66, "Baseline", ha="center", va="center", fontsize=8, color=PALETTE["neutral_dark"])
    ax.text(0.54, 0.39, "Residual", ha="center", va="center", fontsize=8, color=PALETTE["residual"])
    for y in (0.66, 0.39):
        arrow = FancyArrowPatch((0.32, 0.51), (0.45, y), arrowstyle="->", mutation_scale=10, linewidth=0.8, color=PALETTE["neutral_dark"])
        ax.add_patch(arrow)
    endpoint_text = (
        "Primary endpoints\n"
        "• success\n"
        "• contact-force P95\n\n"
        "Secondary endpoints\n"
        "• low-force success\n"
        "• low-pass filtered max force\n"
        "• sustained catastrophic\n\n"
        "Diagnostic endpoints\n"
        "• raw max force\n"
        "• raw catastrophic\n"
        "• spike / jamming audit"
    )
    ax.text(0.70, 0.74, endpoint_text, ha="left", va="top", fontsize=7.6)


def _plot_scene_level_forest(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    metric_spec = {
        "contact_force_p95": ("P95", "o", PALETTE["baseline"]),
        "lowpass_filtered_max_force": ("LP max", "s", PALETTE["residual"]),
    }
    y_positions: list[float] = []
    labels: list[str] = []
    for scene_idx, scene in enumerate(SCENE_ORDER):
        base_y = float(len(SCENE_ORDER) - scene_idx)
        scene_rows = [row for row in rows if row["scene"] == scene]
        for offset, metric in zip((0.12, -0.12), ("contact_force_p95", "lowpass_filtered_max_force"), strict=False):
            match = next((row for row in scene_rows if row["metric"] == metric), None)
            if match is None:
                continue
            y = base_y + offset
            y_positions.append(y)
            if metric == "contact_force_p95":
                labels.append(_safe_scene_label(scene))
            ratio = float(match["paired_geometric_ratio"])
            ci_low = float(match["paired_geometric_ratio_ci_low"])
            ci_high = float(match["paired_geometric_ratio_ci_high"])
            marker_label, marker, color = metric_spec[metric]
            ax.plot([ci_low, ci_high], [y, y], color=color, linewidth=1.4)
            ax.scatter([ratio], [y], marker=marker, s=40, color=color, zorder=3, label=marker_label if scene_idx == 0 else None)
            ax.text(ci_high * 1.03, y, f"n={match['n']}", fontsize=6.8, va="center", ha="left")
    ax.axvline(1.0, color=PALETTE["neutral_dark"], linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 3.0)
    ax.set_yticks([3.0, 2.0, 1.0])
    ax.set_yticklabels([_safe_scene_label(scene) for scene in SCENE_ORDER])
    ax.set_xlabel("Paired geometric force ratio (residual / baseline)")
    ax.set_title("Scene-level paired force effects", loc="left", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7)


def _plot_binary_transitions(ax: plt.Axes, rows: list[dict[str, Any]], *, show_pvalues: bool = True) -> None:
    categories = [
        ("gain", PALETTE["success_gain"], "Gain"),
        ("loss", PALETTE["success_loss"], "Loss"),
        ("unchanged_success", PALETTE["residual_fill"], "Both success"),
        ("unchanged_failure", PALETTE["neutral_light"], "Both fail"),
    ]
    labels = []
    ypos = []
    for scene_idx, scene in enumerate(SCENE_ORDER):
        for metric_idx, metric in enumerate(("success", "low_force_success")):
            match = next((row for row in rows if row["scene"] == scene and row["metric"] == metric), None)
            if match is None:
                continue
            y = len(SCENE_ORDER) * 2 - (scene_idx * 2 + metric_idx)
            ypos.append(y)
            labels.append(f"{_safe_scene_label(scene)} · {'Success' if metric == 'success' else 'Low-force'}")
            left = 0.0
            values = {
                "gain": int(match["gain_count"]),
                "loss": int(match["loss_count"]),
                "unchanged_success": int(match["unchanged_success_count"]),
                "unchanged_failure": int(match["unchanged_failure_count"]),
            }
            for key, color, text_label in categories:
                width = float(values[key])
                ax.barh(y, width, left=left, color=color, edgecolor="white", height=0.62, label=text_label if y == ypos[0] else None)
                if width > 0.0:
                    ax.text(left + width / 2.0, y, str(int(width)), ha="center", va="center", fontsize=6.8)
                left += width
            if show_pvalues:
                if match["raw_pvalue"] is None:
                    ptext = "No discordant pairs"
                else:
                    ptext = f"p={match['raw_pvalue']:.3g}"
                ax.text(41.4, y, ptext, fontsize=6.2, va="center", ha="left")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 46.0 if show_pvalues else 41.5)
    ax.set_xlabel("Episode count")
    ax.set_title("Paired binary outcome transitions", loc="left", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.2)


def _plot_family_effect_map(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    metrics = ("contact_force_p95", "lowpass_filtered_max_force")
    y_labels: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    colors_values: list[float] = []
    sizes: list[float] = []
    annotations: list[tuple[float, float, str]] = []
    row_idx = 0
    for scene in SCENE_ORDER:
        for family in FAMILY_ORDER:
            y_labels.append(f"{_safe_scene_label(scene)} · {_safe_family_label(family)}")
            scene_family_rows = [row for row in rows if row["scene"] == scene and row["family"] == family]
            for x_idx, metric in enumerate(metrics):
                match = next((row for row in scene_family_rows if row["metric"] == metric), None)
                if match is None:
                    continue
                ratio = float(match["paired_geometric_ratio"])
                xs.append(float(x_idx))
                ys.append(float(row_idx))
                colors_values.append(float(np.log10(ratio)))
                sizes.append(50.0 + 220.0 * abs(float(match["paired_win_rate"]) - 0.5))
                annotations.append((float(x_idx), float(row_idx), f"n={int(match['n'])}"))
            success_gain = next((row["success_gain_count"] for row in scene_family_rows if row["metric"] == metrics[0]), None)
            success_loss = next((row["success_loss_count"] for row in scene_family_rows if row["metric"] == metrics[0]), None)
            if success_gain is not None and success_loss is not None:
                annotations.append((2.15, float(row_idx), f"+{success_gain}/-{success_loss}"))
            row_idx += 1
    cmap = plt.get_cmap("coolwarm_r")
    norm = colors.TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=0.35)
    sc = ax.scatter(xs, ys, c=colors_values, s=sizes, cmap=cmap, norm=norm, edgecolor="black", linewidth=0.4)
    for x, y, text in annotations:
        ax.text(x + 0.08, y, text, fontsize=5.9, va="center", ha="left")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["P95 ratio", "LP max ratio"])
    ax.set_yticks(np.arange(len(y_labels), dtype=float))
    ax.set_yticklabels(y_labels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 2.65)
    ax.set_title("Scene-by-family effect map", loc="left", fontsize=9.5, fontweight="bold")
    cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("log10 geometric ratio")


def _plot_main_figure(
    output_root: Path,
    all_rows: list[dict[str, Any]],
    continuous_rows: list[dict[str, Any]],
    binary_rows: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    _plot_pairing_schematic(ax_a)
    _plot_scene_level_forest(ax_b, _forest_rows_for_main(continuous_rows))
    _plot_binary_transitions(ax_c, _binary_rows_for_main(binary_rows))
    _plot_family_effect_map(ax_d, _family_effect_map_rows(continuous_rows, binary_rows))
    for ax, label in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d"), strict=False):
        _add_panel_label(ax, label)
    fig.suptitle("6D paired-screening evaluation across circle, polygon, and star scenes", y=0.99, fontsize=10.5, fontweight="bold")
    stem = output_root / "figures" / "main" / "paired_screening_6d_main_figure"
    _save_figure(fig, stem)
    plt.close(fig)

    panel_a_rows: list[dict[str, Any]] = []
    for row in all_rows:
        panel_a_rows.append(
            {
                "scene": row["scene"],
                "episode_spec_id": row["episode_spec_id"],
                "trajectory_family": row["trajectory_family"],
                "baseline_raw_max_force": row["baseline_raw_max_force"],
                "residual_raw_max_force": row["residual_raw_max_force"],
            }
        )
    _write_csv(output_root / "source_data" / "main_panel_scene_raw_max_force.csv", panel_a_rows)
    _write_csv(output_root / "source_data" / "main_panel_scene_force_forest.csv", _forest_rows_for_main(continuous_rows))
    _write_csv(output_root / "source_data" / "main_panel_binary_transitions.csv", _binary_rows_for_main(binary_rows))
    _write_csv(output_root / "source_data" / "main_panel_family_effect_map.csv", _family_effect_map_rows(continuous_rows, binary_rows))


def _plot_grouped_distribution_panel(
    ax: plt.Axes,
    scene_rows: list[dict[str, Any]],
    *,
    metric: str,
    title: str,
    title_fontsize: float = 8.8,
    tick_fontsize: float = 6.2,
    point_size: float = 10.0,
    connector_alpha: float = 0.12,
) -> None:
    families = sorted({str(row["trajectory_family"]) for row in scene_rows}, key=_family_sort_key)
    positions = np.arange(len(families), dtype=float)
    offset = 0.18
    baseline_data = [np.asarray([float(row[f"baseline_{metric}"]) for row in scene_rows if row["trajectory_family"] == family], dtype=float) for family in families]
    residual_data = [np.asarray([float(row[f"residual_{metric}"]) for row in scene_rows if row["trajectory_family"] == family], dtype=float) for family in families]
    ax.boxplot(
        baseline_data,
        positions=positions - offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=PALETTE["baseline_fill"], edgecolor=PALETTE["baseline"], linewidth=1.0),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["baseline"], linewidth=0.9),
        capprops=dict(color=PALETTE["baseline"], linewidth=0.9),
    )
    ax.boxplot(
        residual_data,
        positions=positions + offset,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor=PALETTE["residual_fill"], edgecolor=PALETTE["residual"], linewidth=1.0),
        medianprops=dict(color=PALETTE["neutral_dark"], linewidth=1.0),
        whiskerprops=dict(color=PALETTE["residual"], linewidth=0.9),
        capprops=dict(color=PALETTE["residual"], linewidth=0.9),
    )
    for idx, family in enumerate(families):
        family_rows = [row for row in scene_rows if row["trajectory_family"] == family]
        base_values = np.asarray([float(row[f"baseline_{metric}"]) for row in family_rows], dtype=float)
        resid_values = np.asarray([float(row[f"residual_{metric}"]) for row in family_rows], dtype=float)
        jitter = np.linspace(-0.04, 0.04, max(1, len(family_rows)))
        ax.scatter(np.full(base_values.size, positions[idx] - offset) + jitter[: base_values.size], base_values, s=point_size, color=PALETTE["baseline"], alpha=0.65)
        ax.scatter(np.full(resid_values.size, positions[idx] + offset) + jitter[: resid_values.size], resid_values, s=point_size, color=PALETTE["residual"], alpha=0.65)
        for j in range(min(base_values.size, resid_values.size)):
            ax.plot(
                [positions[idx] - offset + jitter[j], positions[idx] + offset + jitter[j]],
                [base_values[j], resid_values[j]],
                color=PALETTE["neutral_mid"],
                alpha=connector_alpha,
                linewidth=0.7,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([family.replace("_", "\n") for family in families], fontsize=tick_fontsize)
    ax.set_yscale("log")
    ax.set_ylabel("Force (N)")
    ax.set_title(title, loc="left", fontsize=title_fontsize, fontweight="bold")


def _plot_family_effect_forest(ax: plt.Axes, rows: list[dict[str, Any]], scene: str) -> None:
    filtered_rows = [row for row in rows if row["scene"] == scene and row["slice_type"] == "family" and row["metric"] in {"contact_force_p95", "lowpass_filtered_max_force", "raw_max_force"}]
    ordered = sorted(filtered_rows, key=lambda row: (_family_sort_key(str(row["slice_label"])), row["metric"]))
    y_values = np.arange(len(ordered), dtype=float)
    y_labels: list[str] = []
    metric_spec = {
        "contact_force_p95": ("P95", "o", PALETTE["baseline"]),
        "lowpass_filtered_max_force": ("LP max", "s", PALETTE["residual"]),
        "raw_max_force": ("Raw max", "^", PALETTE["accent_orange"]),
    }
    for y, row in zip(y_values, ordered, strict=False):
        _, marker, color = metric_spec[row["metric"]]
        y_labels.append(f"{_safe_family_label(str(row['slice_label']))} · {metric_spec[row['metric']][0]}")
        ax.plot(
            [row["paired_geometric_ratio_ci_low"], row["paired_geometric_ratio_ci_high"]],
            [y, y],
            color=color,
            linewidth=1.1,
        )
        ax.scatter([row["paired_geometric_ratio"]], [y], marker=marker, s=28, color=color, zorder=3)
    ax.axvline(1.0, color=PALETTE["neutral_dark"], linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y_values)
    ax.set_yticklabels(y_labels, fontsize=5.7)
    ax.set_xlabel("Geometric ratio (residual / baseline)")
    ax.set_title("Paired effect sizes by family", loc="left", fontsize=8.8, fontweight="bold")


def _plot_family_binary_transitions(ax: plt.Axes, rows: list[dict[str, Any]], scene: str) -> None:
    filtered = [row for row in rows if row["scene"] == scene and row["slice_type"] == "family" and row["metric"] in {"success", "low_force_success"}]
    labels = []
    ypos = []
    for idx, row in enumerate(sorted(filtered, key=lambda row: (_family_sort_key(str(row["slice_label"])), row["metric"]))):
        y = len(filtered) - idx
        ypos.append(y)
        labels.append(f"{_safe_family_label(str(row['slice_label']))} · {'success' if row['metric'] == 'success' else 'low-force'}")
        left = 0.0
        for key, color in (("gain_count", PALETTE["success_gain"]), ("loss_count", PALETTE["success_loss"]), ("unchanged_success_count", PALETTE["residual_fill"]), ("unchanged_failure_count", PALETTE["neutral_light"])):
            width = float(row[key])
            ax.barh(y, width, left=left, color=color, edgecolor="white", height=0.55)
            if width > 0.0:
                ax.text(left + width / 2.0, y, str(int(width)), fontsize=5.8, ha="center", va="center")
            left += width
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=5.4)
    ax.set_xlabel("Episode count")
    ax.set_title("Gain/loss counts", loc="left", fontsize=8.8, fontweight="bold")


def _add_condition_legend(ax: plt.Axes, *, loc: str = "upper right", fontsize: float = 7.2) -> None:
    handles = [
        Line2D([0], [0], color=PALETTE["baseline"], linewidth=1.4, marker="s", markersize=6, markerfacecolor=PALETTE["baseline_fill"], label="Baseline"),
        Line2D([0], [0], color=PALETTE["residual"], linewidth=1.4, marker="s", markersize=6, markerfacecolor=PALETTE["residual_fill"], label="Residual"),
    ]
    ax.legend(handles=handles, loc=loc, fontsize=fontsize, handlelength=1.8, borderaxespad=0.4)


def _add_binary_transition_legend(ax: plt.Axes, *, loc: str = "upper right", fontsize: float = 7.0) -> None:
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["success_gain"], edgecolor="white", label="Gain"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["success_loss"], edgecolor="white", label="Loss"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["residual_fill"], edgecolor="white", label="Both success"),
        Rectangle((0, 0), 1, 1, facecolor=PALETTE["neutral_light"], edgecolor="white", label="Both fail"),
    ]
    ax.legend(handles=handles, loc=loc, fontsize=fontsize, handlelength=1.2, borderaxespad=0.4)


def _plot_subset_panel(ax: plt.Axes, rows: list[dict[str, Any]], scene: str) -> None:
    filtered = [
        row
        for row in rows
        if row["scene"] == scene
        and row["slice_type"] == "difficulty_subset"
        and row["metric"] == "contact_force_p95"
    ]
    ordered_labels = [
        "baseline_raw_max_ge_100N",
        "baseline_raw_max_ge_150N",
        "baseline_raw_max_ge_200N",
        "baseline_failure",
        "baseline_non_low_force_success",
    ]
    filtered.sort(key=lambda row: ordered_labels.index(str(row["slice_label"])) if str(row["slice_label"]) in ordered_labels else len(ordered_labels))
    y_values = np.arange(len(filtered), dtype=float)
    for y, row in zip(y_values, filtered, strict=False):
        ax.plot([row["paired_geometric_ratio_ci_low"], row["paired_geometric_ratio_ci_high"]], [y, y], color=PALETTE["residual"], linewidth=1.1)
        ax.scatter([row["paired_geometric_ratio"]], [y], color=PALETTE["residual"], s=30, zorder=3)
        ax.text(
            row["paired_geometric_ratio_ci_high"] * 1.02,
            y,
            f"n={row['n']} · win={row['paired_win_rate']:.2f}",
            fontsize=5.8,
            va="center",
            ha="left",
        )
    ax.axvline(1.0, color=PALETTE["neutral_dark"], linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y_values)
    ax.set_yticklabels([SUBSET_SHORT_LABELS.get(str(row["slice_label"]), str(row["slice_label"])) for row in filtered], fontsize=5.6)
    ax.set_xlabel("P95 geometric ratio")
    ax.set_title("Exploratory difficulty-conditioned analyses", loc="left", fontsize=8.8, fontweight="bold")


def _trace_source_rows(selection: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_force = np.asarray(selection["baseline_raw_force_trace"], dtype=float)
    baseline_filtered = np.asarray(selection["baseline_filtered_force_trace"], dtype=float)
    residual_force = np.asarray(selection["residual_raw_force_trace"], dtype=float)
    residual_filtered = np.asarray(selection["residual_filtered_force_trace"], dtype=float)
    time_s = np.asarray(selection["time_s"], dtype=float)
    base_rows = [
        {
            "role": selection["role"],
            "condition": "baseline",
            "time_s": float(t),
            "raw_force": float(raw),
            "filtered_force": float(filtered),
        }
        for t, raw, filtered in zip(time_s, baseline_force, baseline_filtered, strict=False)
    ]
    resid_rows = [
        {
            "role": selection["role"],
            "condition": "residual",
            "time_s": float(t),
            "raw_force": float(raw),
            "filtered_force": float(filtered),
        }
        for t, raw, filtered in zip(time_s, residual_force, residual_filtered, strict=False)
    ]
    return base_rows, resid_rows


def _plot_trace_ax(ax: plt.Axes, selection: dict[str, Any]) -> None:
    time_s = np.asarray(selection["time_s"], dtype=float)
    baseline_force = np.asarray(selection["baseline_raw_force_trace"], dtype=float)
    baseline_filtered = np.asarray(selection["baseline_filtered_force_trace"], dtype=float)
    residual_force = np.asarray(selection["residual_raw_force_trace"], dtype=float)
    residual_filtered = np.asarray(selection["residual_filtered_force_trace"], dtype=float)
    ax.plot(time_s, np.clip(baseline_force, 1e-2, None), color=PALETTE["baseline"], linewidth=0.9, alpha=0.35, label="Baseline raw")
    ax.plot(time_s, np.clip(baseline_filtered, 1e-2, None), color=PALETTE["baseline"], linewidth=1.5, label="Baseline filtered")
    ax.plot(time_s, np.clip(residual_force, 1e-2, None), color=PALETTE["residual"], linewidth=0.9, alpha=0.35, label="Residual raw")
    ax.plot(time_s, np.clip(residual_filtered, 1e-2, None), color=PALETTE["residual"], linewidth=1.5, label="Residual filtered")
    ax.set_yscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (N)")
    ax.set_title(
        f"{selection['role']} · {selection['trajectory_family']} · {selection['episode_spec_id']}",
        loc="left",
        fontsize=6.8,
        fontweight="bold",
    )


def _plot_filtered_trace_ax(
    ax: plt.Axes,
    selection: dict[str, Any],
    *,
    show_legend: bool,
    show_xlabel: bool,
) -> None:
    time_s = np.asarray(selection["time_s"], dtype=float)
    baseline_filtered = np.asarray(selection["baseline_filtered_force_trace"], dtype=float)
    residual_filtered = np.asarray(selection["residual_filtered_force_trace"], dtype=float)
    ax.plot(time_s, np.clip(baseline_filtered, 0.0, None), color=PALETTE["baseline"], linewidth=1.8, label="Baseline LP force")
    ax.plot(time_s, np.clip(residual_filtered, 0.0, None), color=PALETTE["residual"], linewidth=1.8, label="Residual LP force")
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Time (s)" if show_xlabel else "")
    ax.set_ylabel("LP force (N)")
    role_label = REPRESENTATIVE_ROLE_LABELS.get(str(selection["role"]), str(selection["role"]).replace("_", " "))
    ax.set_title(
        f"{role_label} | {_safe_family_label(str(selection['trajectory_family']))} | spec={selection['episode_spec_id']}",
        loc="left",
        fontsize=7.6,
        fontweight="bold",
    )
    if show_legend:
        ax.legend(loc="upper right", fontsize=6.8, handlelength=2.4)


def _plot_scene_supplement(
    output_root: Path,
    scene: str,
    scene_rows: list[dict[str, Any]],
    continuous_rows: list[dict[str, Any]],
    binary_rows: list[dict[str, Any]],
    trace_selection: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(12.0, 12.4))
    gs = GridSpec(4, 3, figure=fig, height_ratios=[1.0, 1.1, 0.9, 1.3], hspace=0.48, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, :2])
    ax_e = fig.add_subplot(gs[1, 2])
    ax_f = fig.add_subplot(gs[2, :])
    trace_gs = gs[3, :].subgridspec(2, 2, hspace=0.46, wspace=0.34)
    trace_axes = [fig.add_subplot(trace_gs[i, j]) for i in range(2) for j in range(2)]

    _plot_grouped_distribution_panel(ax_a, scene_rows, metric="contact_force_p95", title="Family-stratified contact-force P95")
    _plot_grouped_distribution_panel(ax_b, scene_rows, metric="lowpass_filtered_max_force", title="Family-stratified low-pass filtered max")
    _plot_grouped_distribution_panel(ax_c, scene_rows, metric="raw_max_force", title="Raw maximum force (diagnostic)")
    _plot_family_effect_forest(ax_d, continuous_rows, scene)
    _plot_family_binary_transitions(ax_e, binary_rows, scene)
    _plot_subset_panel(ax_f, continuous_rows, scene)

    for ax, selection in zip(trace_axes, trace_selection[:4], strict=False):
        _plot_trace_ax(ax, selection)
    for ax in trace_axes[len(trace_selection[:4]) :]:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No qualifying example", ha="center", va="center", fontsize=7.0)

    for ax, label in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), ("a", "b", "c", "d", "e", "f"), strict=False):
        _add_panel_label(ax, label)
    _add_panel_label(trace_axes[0], "g")
    fig.suptitle(f"{_safe_scene_label(scene)} supplementary analysis", y=0.995, fontsize=10.5, fontweight="bold")
    stem = output_root / "figures" / "supplementary" / f"{scene}_supplementary"
    _save_figure(fig, stem)
    plt.close(fig)

    _write_csv(output_root / "source_data" / f"{scene}_panel_family_contact_force_p95.csv", scene_rows)
    _write_csv(output_root / "source_data" / f"{scene}_panel_family_effect_sizes.csv", [row for row in continuous_rows if row["scene"] == scene and row["slice_type"] == "family"])
    _write_csv(output_root / "source_data" / f"{scene}_panel_family_binary_transitions.csv", [row for row in binary_rows if row["scene"] == scene and row["slice_type"] == "family"])
    _write_csv(output_root / "source_data" / f"{scene}_panel_difficulty_subsets.csv", [row for row in continuous_rows if row["scene"] == scene and row["slice_type"] == "difficulty_subset"])
    trace_rows: list[dict[str, Any]] = []
    for selection in trace_selection:
        base_rows, resid_rows = _trace_source_rows(selection)
        trace_rows.extend(base_rows)
        trace_rows.extend(resid_rows)
    _write_csv(output_root / "source_data" / f"{scene}_panel_representative_traces.csv", trace_rows)


def _plot_selected_main_binary(output_root: Path, binary_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    _plot_binary_transitions(ax, _binary_rows_for_main(binary_rows), show_pvalues=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.37, 1.00), ncol=4, fontsize=7.0, columnspacing=1.0, handlelength=1.6)
    stem = output_root / "figures" / "selected_panels" / "main_c_paired_binary_outcome_transitions"
    _save_figure(fig, stem)
    plt.close(fig)
    _write_csv(output_root / "source_data" / "selected_main_c_paired_binary_outcome_transitions.csv", _binary_rows_for_main(binary_rows))


def _plot_selected_scene_lowpass_distribution(output_root: Path, scene: str, scene_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    _plot_grouped_distribution_panel(
        ax,
        scene_rows,
        metric="lowpass_filtered_max_force",
        title=f"{_safe_scene_label(scene)} | Family-stratified low-pass filtered max",
        title_fontsize=9.4,
        tick_fontsize=7.0,
        point_size=14.0,
        connector_alpha=0.16,
    )
    _add_condition_legend(ax, loc="upper right", fontsize=7.0)
    stem = output_root / "figures" / "selected_panels" / f"{scene}_supplementary_b_family_lowpass_filtered_max"
    _save_figure(fig, stem)
    plt.close(fig)
    _write_csv(output_root / "source_data" / f"selected_{scene}_supplementary_b_family_lowpass_filtered_max.csv", scene_rows)


def _plot_selected_scene_gain_loss(output_root: Path, scene: str, binary_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    _plot_family_binary_transitions(ax, binary_rows, scene)
    ax.set_title(f"{_safe_scene_label(scene)} | Gain/loss counts", loc="left", fontsize=9.4, fontweight="bold")
    _add_binary_transition_legend(ax, loc="upper right", fontsize=6.8)
    stem = output_root / "figures" / "selected_panels" / f"{scene}_supplementary_e_gain_loss_counts"
    _save_figure(fig, stem)
    plt.close(fig)
    _write_csv(
        output_root / "source_data" / f"selected_{scene}_supplementary_e_gain_loss_counts.csv",
        [row for row in binary_rows if row["scene"] == scene and row["slice_type"] == "family" and row["metric"] in {"success", "low_force_success"}],
    )


def _plot_selected_scene_filtered_traces(output_root: Path, scene: str, trace_selection: list[dict[str, Any]]) -> None:
    ordered = sorted(
        trace_selection,
        key=lambda row: REPRESENTATIVE_ROLE_ORDER.index(str(row["role"])) if str(row["role"]) in REPRESENTATIVE_ROLE_ORDER else len(REPRESENTATIVE_ROLE_ORDER),
    )
    missing_roles = [REPRESENTATIVE_ROLE_LABELS[role] for role in REPRESENTATIVE_ROLE_ORDER if role not in {str(row["role"]) for row in ordered}]
    figure_height = max(3.1, 2.45 * max(1, len(ordered)) + (0.45 if missing_roles else 0.0))
    fig, axes = plt.subplots(max(1, len(ordered)), 1, figsize=(7.2, figure_height), squeeze=False, sharex=True)
    axes_flat = [ax for row in axes for ax in row]

    if ordered:
        for idx, (ax, selection) in enumerate(zip(axes_flat, ordered, strict=False)):
            _plot_filtered_trace_ax(ax, selection, show_legend=(idx == 0), show_xlabel=(idx == len(ordered) - 1))
    else:
        ax = axes_flat[0]
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No qualifying representative traces", ha="center", va="center", fontsize=8.0)

    for ax in axes_flat[len(ordered) :]:
        ax.set_axis_off()

    fig.suptitle(f"{_safe_scene_label(scene)} | Representative low-pass force traces", y=0.995, fontsize=10.2, fontweight="bold")
    if missing_roles:
        note = "Not observed in this scene: " + "; ".join(missing_roles) + "."
        fig.text(0.01, 0.012, note, ha="left", va="bottom", fontsize=6.9, color=PALETTE["neutral_mid"])
    stem = output_root / "figures" / "selected_panels" / f"{scene}_supplementary_g_filtered_representative_traces"
    _save_figure(fig, stem)
    plt.close(fig)
    trace_rows = []
    for selection in ordered:
        time_s = np.asarray(selection["time_s"], dtype=float)
        baseline_filtered = np.asarray(selection["baseline_filtered_force_trace"], dtype=float)
        residual_filtered = np.asarray(selection["residual_filtered_force_trace"], dtype=float)
        trace_rows.extend(
            {
                "scene": scene,
                "role": selection["role"],
                "episode_spec_id": selection["episode_spec_id"],
                "trajectory_family": selection["trajectory_family"],
                "time_s": float(t),
                "baseline_filtered_force": float(b),
                "residual_filtered_force": float(r),
            }
            for t, b, r in zip(time_s, baseline_filtered, residual_filtered, strict=False)
        )
    _write_csv(output_root / "source_data" / f"selected_{scene}_supplementary_g_filtered_representative_traces.csv", trace_rows)


def _plot_scene_level_qq(output_root: Path, continuous_rows: list[dict[str, Any]], all_rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(len(SCENE_ORDER), 2, figsize=(7.2, 8.0), constrained_layout=True)
    for row_idx, scene in enumerate(SCENE_ORDER):
        scene_rows = [row for row in all_rows if row["scene"] == scene]
        for col_idx, metric in enumerate(("contact_force_p95", "lowpass_filtered_max_force")):
            ax = axes[row_idx, col_idx]
            baseline = np.asarray([float(row[f"baseline_{metric}"]) for row in scene_rows], dtype=float)
            residual = np.asarray([float(row[f"residual_{metric}"]) for row in scene_rows], dtype=float)
            log_diff = np.log10(residual + 1.0) - np.log10(baseline + 1.0)
            stats.probplot(log_diff, dist="norm", plot=ax)
            ax.set_title(f"{_safe_scene_label(scene)} · {metric}", loc="left", fontsize=8.4, fontweight="bold")
    stem = output_root / "diagnostics" / "qq_scene_level_force_metrics"
    _save_figure(fig, stem)
    plt.close(fig)
    _write_csv(
        output_root / "diagnostics" / "normality_scene_level_rows.csv",
        [row for row in continuous_rows if row["slice_type"] == "scene" and row["metric"] in {"contact_force_p95", "lowpass_filtered_max_force"}],
    )


def _plot_filter_sensitivity(output_root: Path, sensitivity_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    markers = {"circle": "o", "polygon_circle_logic_v1": "s", "star_circle_logic_v1": "^"}
    for scene in SCENE_ORDER:
        scene_rows = sorted([row for row in sensitivity_rows if row["scene"] == scene], key=lambda row: float(row["cutoff_hz"]))
        if not scene_rows:
            continue
        x = np.asarray([float(row["cutoff_hz"]) for row in scene_rows], dtype=float)
        y = np.asarray([float(row["paired_geometric_ratio"]) for row in scene_rows], dtype=float)
        ax.plot(x, y, marker=markers[scene], color=PALETTE["residual"], linewidth=1.2, label=_safe_scene_label(scene))
    ax.axhline(1.0, color=PALETTE["neutral_dark"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Butterworth cutoff (Hz)")
    ax.set_ylabel("Scene-level LP max geometric ratio")
    ax.set_title("Filter-cutoff sensitivity", loc="left", fontsize=9.5, fontweight="bold")
    ax.legend(loc="best", fontsize=7)
    stem = output_root / "diagnostics" / "filter_cutoff_sensitivity"
    _save_figure(fig, stem)
    plt.close(fig)


def _legend_text(
    *,
    filter_config: FilterConfig,
    sustained_duration_ms: float,
    analysis_scope: str,
) -> dict[str, str]:
    main_legend = (
        "Fig. 1 | Paired 6D residual-policy evaluation across circle, polygon, and star scenes. "
        "Each episode specification was replayed once with the fixed baseline controller and once with the residual controller. "
        "Primary endpoints were task success and contact-force P95, where contact-force P95 was computed from the contact-only distribution of the raw contact-force magnitude. "
        "Secondary endpoints were low-force success, low-pass filtered maximum force, and sustained catastrophic events. "
        "Diagnostic endpoints included raw maximum force, raw catastrophic events, and catastrophic-event classification. "
        f"Contact-force magnitude was computed as the Euclidean norm of `contact_force_world`, with a shared sampling frequency of {filter_config.force_logging_sampling_frequency_hz:.3f} Hz. "
        f"Low-pass filtering used an offline zero-phase Butterworth filter (order {filter_config.butterworth_order}, cutoff {filter_config.cutoff_hz:.1f} Hz, normalized cutoff {filter_config.normalized_cutoff:.4f}) implemented with `scipy.signal.sosfiltfilt`, "
        "applied to force components before magnitude calculation. "
        f"Sustained catastrophic events required the filtered force to exceed {RAW_CATASTROPHIC_THRESHOLD:.0f} N for at least {sustained_duration_ms:.1f} ms. "
        "Continuous paired comparisons used episode-level log differences, with Wilcoxon signed-rank tests as the primary analysis, paired t-tests as sensitivity analyses, bootstrap confidence intervals, and Holm correction for predefined scene-level comparisons. "
        "Binary paired outcomes used exact McNemar analysis on discordant pairs. "
        f"This analysis is labeled `{analysis_scope}` because the paired-screening set functions as a screening dataset rather than an independent held-out confirmatory test set."
    )
    return {
        "main_figure_legend": main_legend,
        "circle_supplementary_legend": "Supplementary figure for the circle scene. Family-stratified distributions, paired effect sizes, exploratory baseline-conditioned subsets, and representative rescue/neutral/regression/catastrophic traces are shown.",
        "polygon_supplementary_legend": "Supplementary figure for the polygon scene. Emphasis is placed on family-selective effects, especially diagonal and lateral-sweep trajectories, while retaining the direct-insertion regressions and the exploratory difficulty-conditioned subsets.",
        "star_supplementary_legend": "Supplementary figure for the star scene. The figure highlights robustness gains and the arc-approach rescue cases while preserving the mixed raw-peak behavior in decaying-spiral trajectories.",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Nature-style paired-screening figure package for 6D residual policies.")
    parser.add_argument("--circle-root", type=Path, default=DEFAULT_SCENE_ROOTS["circle"])
    parser.add_argument("--polygon-root", type=Path, default=DEFAULT_SCENE_ROOTS["polygon_circle_logic_v1"])
    parser.add_argument("--star-root", type=Path, default=DEFAULT_SCENE_ROOTS["star_circle_logic_v1"])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--filter-order", type=int, default=DEFAULT_FILTER_ORDER)
    parser.add_argument("--filter-cutoff-hz", type=float, default=DEFAULT_FILTER_CUTOFF_HZ)
    parser.add_argument("--sensitivity-cutoffs-hz", type=float, nargs="*", default=list(DEFAULT_SENSITIVITY_CUTOFFS_HZ))
    parser.add_argument("--sustained-duration-ms", type=float, default=DEFAULT_SUSTAINED_DURATION_MS)
    parser.add_argument("--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--analysis-scope", type=str, default=ANALYSIS_SCOPE_EXPLORATORY)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _apply_publication_style()

    output_root = args.output_root.expanduser().resolve()
    scene_rows_by_name: dict[str, list[dict[str, Any]]] = {scene: [] for scene in SCENE_ORDER}
    paired_rows: list[dict[str, Any]] = []
    filter_sampling_hz: list[float] = []
    catastrophic_audit_rows: list[dict[str, Any]] = []
    representative_trace_rows: list[dict[str, Any]] = []

    for scene in SCENE_ORDER:
        scene_root = _scene_root_from_args(args, scene).expanduser().resolve()
        loaded = _load_scene_episode_rows(scene_root)
        for manifest, baseline_summary, baseline_trace, residual_trace in loaded:
            residual_summary = manifest["residual"]
            baseline_metrics = _condition_metrics(
                trace_rows=baseline_trace,
                summary_row=baseline_summary,
                termination_reason=str(baseline_summary.get("termination_reason")),
                filter_order=int(args.filter_order),
                main_cutoff_hz=float(args.filter_cutoff_hz),
                sensitivity_cutoffs_hz=tuple(float(value) for value in args.sensitivity_cutoffs_hz),
                sustained_duration_ms=float(args.sustained_duration_ms),
                catastrophic_threshold=RAW_CATASTROPHIC_THRESHOLD,
            )
            residual_metrics = _condition_metrics(
                trace_rows=residual_trace,
                summary_row=residual_summary,
                termination_reason=str(residual_summary.get("termination_reason")),
                filter_order=int(args.filter_order),
                main_cutoff_hz=float(args.filter_cutoff_hz),
                sensitivity_cutoffs_hz=tuple(float(value) for value in args.sensitivity_cutoffs_hz),
                sustained_duration_ms=float(args.sustained_duration_ms),
                catastrophic_threshold=RAW_CATASTROPHIC_THRESHOLD,
            )
            pair = _pair_row(scene=scene, manifest=manifest, baseline_metrics=baseline_metrics, residual_metrics=residual_metrics)
            pair["baseline_filter_cutoff_sensitivity"] = baseline_metrics["filter_cutoff_sensitivity"]
            pair["residual_filter_cutoff_sensitivity"] = residual_metrics["filter_cutoff_sensitivity"]
            pair["baseline_raw_force_trace"] = baseline_metrics["raw_force_magnitude"]
            pair["baseline_filtered_force_trace"] = baseline_metrics["filtered_force_magnitude_main"]
            pair["residual_raw_force_trace"] = residual_metrics["raw_force_magnitude"]
            pair["residual_filtered_force_trace"] = residual_metrics["filtered_force_magnitude_main"]
            pair["time_s"] = baseline_metrics["time_s"]
            paired_rows.append(pair)
            scene_rows_by_name[scene].append(pair)
            filter_sampling_hz.append(float(baseline_metrics["sampling_frequency_hz"]))
            filter_sampling_hz.append(float(residual_metrics["sampling_frequency_hz"]))
            for prefix in ("baseline", "residual"):
                if bool(pair[f"{prefix}_raw_catastrophic"]) or str(pair[f"{prefix}_catastrophic_classification"]) != "none":
                    catastrophic_audit_rows.append(
                        {
                            "scene": scene,
                            "trajectory_family": pair["trajectory_family"],
                            "episode_spec_id": pair["episode_spec_id"],
                            "condition": prefix,
                            "raw_max_force": pair[f"{prefix}_raw_max_force"],
                            "lowpass_filtered_max_force": pair[f"{prefix}_lowpass_filtered_max_force"],
                            "raw_catastrophic": pair[f"{prefix}_raw_catastrophic"],
                            "sustained_catastrophic": pair[f"{prefix}_sustained_catastrophic"],
                            "raw_catastrophic_sample_count": pair[f"{prefix}_raw_catastrophic_sample_count"],
                            "raw_catastrophic_longest_run_samples": pair[f"{prefix}_raw_catastrophic_longest_run_samples"],
                            "raw_catastrophic_longest_run_ms": pair[f"{prefix}_raw_catastrophic_longest_run_ms"],
                            "filtered_catastrophic_longest_run_samples": pair[f"{prefix}_filtered_catastrophic_longest_run_samples"],
                            "filtered_catastrophic_longest_run_ms": pair[f"{prefix}_filtered_catastrophic_longest_run_ms"],
                            "torque_saturated_any": pair[f"{prefix}_torque_saturated_any"],
                            "terminal_condition": pair[f"{prefix}_terminal_condition"],
                            "contact_duration_s": pair[f"{prefix}_contact_duration_s"],
                            "catastrophic_classification": pair[f"{prefix}_catastrophic_classification"],
                        }
                    )

    specs = [str(row["episode_spec_id"]) for row in paired_rows]
    if len(specs) != len(set(specs)):
        raise ValueError("Duplicate episode_spec_id entries were found in the paired dataset.")

    continuous_rows, binary_rows, normality_rows, sensitivity_rows = _build_statistics(
        paired_rows,
        rng_seed=DEFAULT_RANDOM_SEED,
        bootstrap_resamples=int(args.bootstrap_resamples),
    )

    sample_rate_summary = _sample_rate_summary(filter_sampling_hz)
    filter_config = FilterConfig(
        force_logging_sampling_frequency_hz=float(sample_rate_summary["median_hz"]),
        butterworth_order=int(args.filter_order),
        cutoff_hz=float(args.filter_cutoff_hz),
        normalized_cutoff=float(args.filter_cutoff_hz) / (0.5 * float(sample_rate_summary["median_hz"])),
        zero_phase_filter="scipy.signal.sosfiltfilt",
        padding_strategy="odd reflection with adaptive padlen=min(n-1, 3*(2*n_sections+1))",
        short_episode_handling="passthrough without filtering when fewer than four samples are available",
        force_magnitude_definition="Euclidean norm of contact_force_world",
        filter_input_representation="Filter force components before magnitude calculation",
    )

    for scene in SCENE_ORDER:
        selections = _representative_episode_selection(scene_rows_by_name[scene])
        representative_trace_rows.extend(
            {
                "scene": scene,
                "role": selection["role"],
                "episode_spec_id": selection["episode_spec_id"],
                "trajectory_family": selection["trajectory_family"],
                "baseline_success": selection["baseline_success"],
                "residual_success": selection["residual_success"],
                "baseline_contact_force_p95": selection["baseline_contact_force_p95"],
                "residual_contact_force_p95": selection["residual_contact_force_p95"],
            }
            for selection in selections
        )
        _plot_selected_scene_lowpass_distribution(output_root, scene, scene_rows_by_name[scene])
        _plot_selected_scene_gain_loss(output_root, scene, binary_rows)

    _plot_selected_main_binary(output_root, binary_rows)

    legends = _legend_text(
        filter_config=filter_config,
        sustained_duration_ms=float(args.sustained_duration_ms),
        analysis_scope=str(args.analysis_scope),
    )
    for name, text in legends.items():
        path = output_root / "legends" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")

    qa_summary = {
        "pair_count": int(len(paired_rows)),
        "scene_counts": {scene: int(len(scene_rows_by_name[scene])) for scene in SCENE_ORDER},
        "sample_rate_summary": sample_rate_summary,
        "force_component_definition": "Euclidean norm of contact_force_world",
        "contact_mask_definition": "contact_state if present, otherwise in_contact",
        "circle_baseline_raw_catastrophic_count": int(np.sum([bool(row["baseline_raw_catastrophic"]) for row in scene_rows_by_name["circle"]])),
        "polygon_baseline_raw_catastrophic_count": int(np.sum([bool(row["baseline_raw_catastrophic"]) for row in scene_rows_by_name["polygon_circle_logic_v1"]])),
        "star_baseline_raw_catastrophic_count": int(np.sum([bool(row["baseline_raw_catastrophic"]) for row in scene_rows_by_name["star_circle_logic_v1"]])),
        "circle_success_rate_baseline": float(np.mean([bool(row["baseline_success"]) for row in scene_rows_by_name["circle"]])),
        "circle_success_rate_residual": float(np.mean([bool(row["residual_success"]) for row in scene_rows_by_name["circle"]])),
        "polygon_success_rate_baseline": float(np.mean([bool(row["baseline_success"]) for row in scene_rows_by_name["polygon_circle_logic_v1"]])),
        "polygon_success_rate_residual": float(np.mean([bool(row["residual_success"]) for row in scene_rows_by_name["polygon_circle_logic_v1"]])),
        "star_success_rate_baseline": float(np.mean([bool(row["baseline_success"]) for row in scene_rows_by_name["star_circle_logic_v1"]])),
        "star_success_rate_residual": float(np.mean([bool(row["residual_success"]) for row in scene_rows_by_name["star_circle_logic_v1"]])),
    }
    if qa_summary["circle_baseline_raw_catastrophic_count"] != 4:
        raise ValueError("QA failed: expected circle baseline raw catastrophic count to remain 4.")
    if qa_summary["polygon_baseline_raw_catastrophic_count"] != 0:
        raise ValueError("QA failed: expected polygon baseline raw catastrophic count to remain 0.")
    if qa_summary["star_baseline_raw_catastrophic_count"] != 0:
        raise ValueError("QA failed: expected star baseline raw catastrophic count to remain 0.")

    _write_csv(output_root / "tables" / "paired_episode_metrics.csv", paired_rows)
    _write_csv(output_root / "tables" / "continuous_statistics.csv", continuous_rows)
    _write_csv(output_root / "tables" / "binary_statistics.csv", binary_rows)
    _write_csv(output_root / "tables" / "normality_diagnostics.csv", normality_rows)
    _write_csv(output_root / "tables" / "filter_sensitivity_statistics.csv", sensitivity_rows)
    _write_csv(output_root / "tables" / "catastrophic_event_audit.csv", catastrophic_audit_rows)
    _write_csv(output_root / "tables" / "representative_trace_selection.csv", representative_trace_rows)
    _write_json(output_root / "filter_configuration.json", {"filter_configuration": filter_config.__dict__})
    _write_json(
        output_root / "analysis_manifest.json",
        {
            "scene_roots": {scene: str(_scene_root_from_args(args, scene).expanduser().resolve()) for scene in SCENE_ORDER},
            "output_root": str(output_root),
            "analysis_scope": str(args.analysis_scope),
            "filter_configuration": filter_config.__dict__,
            "qa_summary": qa_summary,
            "legend_files": {name: str(output_root / "legends" / f"{name}.md") for name in legends},
            "figures": {
                "selected_panels": {
                    "main_c": str(output_root / "figures" / "selected_panels" / "main_c_paired_binary_outcome_transitions.svg"),
                    "supplementary_b": {
                        scene: str(output_root / "figures" / "selected_panels" / f"{scene}_supplementary_b_family_lowpass_filtered_max.svg")
                        for scene in SCENE_ORDER
                    },
                    "supplementary_e": {
                        scene: str(output_root / "figures" / "selected_panels" / f"{scene}_supplementary_e_gain_loss_counts.svg")
                        for scene in SCENE_ORDER
                    },
                },
            },
        },
    )

    print(f"wrote_analysis_manifest={output_root / 'analysis_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
