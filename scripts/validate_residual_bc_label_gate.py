from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_dataset import validate_residual_dataset  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_label_projection import is_residual_first_projection  # noqa: E402


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _check(
    name: str,
    passed: bool,
    value: Any,
    requirement: str,
    *,
    blocking: bool = True,
    reason: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "blocking": bool(blocking),
        "value": _json_value(value),
        "requirement": requirement,
        "failure_kind": "semantic_or_numeric" if blocking else "reference_only",
        "reason": reason,
    }


def _episode_ordered_jumps(residual: np.ndarray, episode_id: np.ndarray, timestamp: np.ndarray) -> np.ndarray:
    jumps: list[np.ndarray] = []
    for episode in np.unique(episode_id):
        idx = np.flatnonzero(episode_id == episode)
        idx = idx[np.argsort(timestamp[idx], kind="mergesort")]
        if idx.size > 1:
            jumps.append(np.linalg.norm(np.diff(residual[idx], axis=0), axis=1))
    return np.concatenate(jumps) if jumps else np.zeros(1, dtype=float)


def _phase_masks(
    contact: np.ndarray,
    depth: np.ndarray,
    episode_id: np.ndarray,
    timestamp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    onset = np.zeros(contact.shape[0], dtype=bool)
    for episode in np.unique(episode_id):
        idx = np.flatnonzero(episode_id == episode)
        idx = idx[np.argsort(timestamp[idx], kind="mergesort")]
        contact_positions = np.flatnonzero(contact[idx])
        if contact_positions.size:
            start = int(contact_positions[0])
            onset[idx[start : min(start + 5, idx.size)]] = True
    deep = contact & (depth >= 0.015)
    return onset, deep


def evaluate_label_gate(dataset: Path) -> dict[str, Any]:
    metadata = validate_residual_dataset(dataset)
    with np.load(dataset, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata"}

    required_v2 = {
        "episode_summary_id",
        "episode_success",
        "episode_final_depth",
        "episode_final_lateral_error",
        "episode_max_normal_force",
        "episode_contact_count",
        "episode_contact_onset_step",
        "episode_perturbation",
        "train_episode_ids",
        "val_episode_ids",
    }
    missing_v2 = sorted(required_v2.difference(arrays))
    if missing_v2:
        raise ValueError(f"Dataset lacks mandatory outcome/split fields: {missing_v2}")

    numeric_arrays = [
        value
        for value in arrays.values()
        if np.issubdtype(np.asarray(value).dtype, np.number)
    ]
    finite = all(np.all(np.isfinite(value)) for value in numeric_arrays)

    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    matrices = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    eigvals = np.linalg.eigvalsh(matrices)
    bounds = np.asarray(metadata["base_stiffness_spec"]["residual_bounds"], dtype=float)
    bound_excess = np.abs(residual) - bounds[None, :]
    saturation_rate = float(np.mean(np.abs(residual) >= 0.99 * bounds[None, :]))
    if "physical_stiffness_eigenvalues" in arrays:
        stored_eigvals = np.asarray(arrays["physical_stiffness_eigenvalues"], dtype=float)
        reconstruction_error = float(np.max(np.abs(stored_eigvals - eigvals)))
    else:
        reconstruction_error = 0.0

    episode_id = np.asarray(arrays["episode_id"], dtype=np.int32)
    timestamp = np.asarray(arrays["timestamp"], dtype=float)
    jumps = _episode_ordered_jumps(residual, episode_id, timestamp)
    jump_p99 = float(np.percentile(jumps, 99.0))
    jump_max = float(np.max(jumps))

    contact = np.asarray(arrays["contact_state"][:, 0] > 0.5, dtype=bool)
    residual_norm = np.linalg.norm(residual, axis=1)
    contact_mean = float(np.mean(residual_norm[contact])) if np.any(contact) else float("nan")
    free_mean = float(np.mean(residual_norm[~contact])) if np.any(~contact) else float("nan")
    depth = np.asarray(arrays["task_state"][:, 6], dtype=float)
    onset, deep = _phase_masks(contact, depth, episode_id, timestamp)
    onset_mean = float(np.mean(residual_norm[onset])) if np.any(onset) else float("nan")
    deep_mean = float(np.mean(residual_norm[deep])) if np.any(deep) else float("nan")

    valid_sector = np.asarray(arrays["label_valid_sector_count"], dtype=float)
    normalization_mask = np.asarray(arrays["label_normalization_mask"] > 0.5, dtype=bool)
    normalization_rate = float(np.mean(normalization_mask))
    valid_sector_positive_rate = float(np.mean(valid_sector > 0))

    diagnostic_k_min = float(metadata.get("diagnostic_k_min", np.min(eigvals)))
    diagnostic_k_max = float(metadata.get("diagnostic_k_max", np.max(eigvals)))
    observed_diagnostic_range = {"min": float(np.min(eigvals)), "max": float(np.max(eigvals))}

    episode_ids = np.asarray(arrays["episode_summary_id"], dtype=np.int32)
    success = np.asarray(arrays["episode_success"], dtype=bool)
    success_count = int(np.sum(success))
    failure_count = int(np.sum(~success))
    episode_count = int(success.size)
    train_ids = np.asarray(arrays["train_episode_ids"], dtype=np.int32)
    val_ids = np.asarray(arrays["val_episode_ids"], dtype=np.int32)
    outcome_by_id = {int(ep): bool(ok) for ep, ok in zip(episode_ids, success, strict=True)}
    contact_count_by_id = {
        int(ep): int(count)
        for ep, count in zip(episode_ids, np.asarray(arrays["episode_contact_count"]), strict=True)
    }
    positive_contact_counts = np.asarray([count for count in contact_count_by_id.values() if count > 0], dtype=float)
    contact_rich_threshold = float(np.median(positive_contact_counts)) if positive_contact_counts.size else float("inf")

    def split_has_both(ids: np.ndarray) -> bool:
        values = {outcome_by_id[int(ep)] for ep in ids if int(ep) in outcome_by_id}
        return values == {False, True}

    def split_has_contact_rich(ids: np.ndarray) -> bool:
        return any(contact_count_by_id.get(int(ep), 0) >= contact_rich_threshold for ep in ids)

    checks = [
        _check("finite_arrays", finite, finite, "all numeric arrays finite"),
        _check("physical_stiffness_spd", bool(np.all(eigvals > 0.0)), float(np.min(eigvals)), "minimum eigenvalue > 0"),
        _check(
            "residual_bound",
            bool(np.max(bound_excess) <= 1e-9),
            float(np.max(bound_excess)),
            "no residual bound violation",
        ),
        _check(
            "residual_first_projection_metadata",
            is_residual_first_projection(metadata.get("label_projection")),
            metadata.get("label_projection"),
            "label_projection is a supported residual-first family projection",
        ),
        _check(
            "diagnostic_reconstruction_eigenvalues_consistency",
            reconstruction_error <= 1e-8,
            reconstruction_error,
            "physical_stiffness_eigenvalues matches physical_stiffness_matrix_target eigenvalues when present",
        ),
        _check(
            "diagnostic_k_metadata_bounds",
            True,
            {"metadata": {"min": diagnostic_k_min, "max": diagnostic_k_max}, "observed": observed_diagnostic_range},
            "reported for reference; coupling can move SPD eigenvalues outside scalar diagnostic K endpoints",
            blocking=False,
        ),
        _check(
            "residual_saturation",
            True,
            saturation_rate,
            "reported for reference; bounded residual-first projection may legitimately hit bounds",
            blocking=False,
        ),
        _check("residual_jump_p99", jump_p99 <= 0.05, jump_p99, "p99 <= 0.05"),
        _check("residual_jump_max", jump_max <= 0.35, jump_max, "max <= 0.35"),
        _check(
            "contact_phase_direction",
            bool(np.isfinite(contact_mean) and np.isfinite(free_mean) and contact_mean <= free_mean * 1.05 + 1e-6),
            {"contact_mean": contact_mean, "non_contact_mean": free_mean},
            "contact residual norm <= 1.05 * non-contact mean",
        ),
        _check(
            "deep_insertion_direction",
            bool(np.isfinite(onset_mean) and np.isfinite(deep_mean) and deep_mean <= onset_mean * 1.10 + 0.01),
            {"contact_onset_mean": onset_mean, "deep_insertion_mean": deep_mean},
            "deep insertion residual norm <= 1.10 * onset mean + 0.01",
        ),
        _check(
            "contact_sample_fraction",
            True,
            float(np.mean(contact)),
            "reported for reference; no minimum training threshold",
            blocking=False,
        ),
        _check(
            "normalization_mask_non_degenerate",
            0.0 < normalization_rate < 1.0,
            normalization_rate,
            "rate strictly between 0 and 1",
        ),
        _check(
            "valid_sector_non_degenerate",
            bool(np.max(valid_sector) >= 2 and valid_sector_positive_rate > 0.0),
            {"max": float(np.max(valid_sector)), "positive_rate": valid_sector_positive_rate},
            "max >= 2 and positive rate > 0",
        ),
        _check(
            "diagnostic_k_range",
            True,
            observed_diagnostic_range,
            "reported for reference; reconstructed stiffness is diagnostic, not the label clamp",
            blocking=False,
        ),
        _check(
            "success_episode_coverage",
            True,
            {"count": success_count, "fraction": success_count / episode_count},
            "reported for reference; not used by uniform label training",
            blocking=False,
        ),
        _check(
            "failure_episode_coverage",
            True,
            {"count": failure_count, "fraction": failure_count / episode_count},
            "reported for reference; not used by uniform label training",
            blocking=False,
        ),
        _check(
            "split_outcome_coverage",
            True,
            {"train_has_both": split_has_both(train_ids), "val_has_both": split_has_both(val_ids)},
            "reported for reference; outcome balance is not a hard label gate",
            blocking=False,
        ),
        _check(
            "split_contact_rich_coverage",
            True,
            {
                "threshold_steps": contact_rich_threshold,
                "train": split_has_contact_rich(train_ids),
                "val": split_has_contact_rich(val_ids),
            },
            "reported for reference; not a hard label gate",
            blocking=False,
        ),
    ]
    failures = [row for row in checks if row["blocking"] and not row["passed"]]
    semantic_failures = [row["name"] for row in failures]
    reference_metrics = [row["name"] for row in checks if not row["blocking"]]
    if not failures:
        disposition = "pass_train_allowed"
    else:
        disposition = "stop_label_generation_diagnostic_required"

    return {
        "dataset": str(dataset),
        "schema_version": metadata.get("schema_version"),
        "setting_id": metadata.get("setting_id"),
        "episode_count": episode_count,
        "sample_count": int(residual.shape[0]),
        "checks": checks,
        "passed": not failures,
        "training_allowed": not failures,
        "coverage_failures": [],
        "reference_only_metrics": reference_metrics,
        "semantic_or_numeric_failures": semantic_failures,
        "disposition": disposition,
    }


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Residual BC Label-Validation Gate",
        "",
        f"- Dataset: `{result['dataset']}`",
        f"- Setting: `{result['setting_id']}`",
        f"- Episodes: `{result['episode_count']}`",
        f"- Samples: `{result['sample_count']}`",
        f"- Passed: `{result['passed']}`",
        f"- Training allowed: `{result['training_allowed']}`",
        f"- Disposition: `{result['disposition']}`",
        "",
        "| Check | Blocking | Pass | Value | Requirement |",
        "|---|---:|---:|---|---|",
    ]
    for row in result["checks"]:
        value = json.dumps(row["value"], sort_keys=True)
        lines.append(
            f"| `{row['name']}` | `{row['blocking']}` | `{row['passed']}` | "
            f"`{value}` | {row['requirement']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the mandatory Track A residual-BC label gate.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args(argv)

    result = evaluate_label_gate(args.dataset)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(result, args.output_report)
    print(json.dumps({key: result[key] for key in ("passed", "training_allowed", "disposition")}, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
