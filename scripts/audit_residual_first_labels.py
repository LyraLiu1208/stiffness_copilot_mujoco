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


DEFAULT_DATASET_ROOT = ROOT / "artifacts" / "datasets" / "residual_bc_residual_first_v1"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "analysis" / "residual_first_label_audit_v1"


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return {"count": 0, "mean": float("nan"), "min": float("nan"), "max": float("nan"), "p95": float("nan")}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95.0)),
    }


def _dataset_summary(path: Path) -> dict[str, Any]:
    metadata = validate_residual_dataset(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files if key != "metadata"}

    residual = np.asarray(arrays["residual_group_target"], dtype=float)
    physical = np.asarray(arrays["physical_stiffness_matrix_target"], dtype=float)
    eigvals = np.linalg.eigvalsh(physical)
    if "physical_stiffness_eigenvalues" in arrays:
        reconstruction_error = float(np.max(np.abs(np.asarray(arrays["physical_stiffness_eigenvalues"], dtype=float) - eigvals)))
    else:
        reconstruction_error = 0.0
    bounds = np.asarray(metadata["base_stiffness_spec"]["residual_bounds"], dtype=float)
    saturation = np.abs(residual) >= (0.99 * bounds[None, :])
    return {
        "dataset": str(path),
        "schema_version": metadata.get("schema_version"),
        "scene": metadata.get("scene"),
        "setting_id": metadata.get("setting_id"),
        "label_projection": metadata.get("label_projection"),
        "label_projection_ok": is_residual_first_projection(metadata.get("label_projection")),
        "sample_count": int(residual.shape[0]),
        "residual_dim": int(residual.shape[1]),
        "residual_bound": metadata.get("residual_bound"),
        "baseline_k": metadata.get("baseline_k"),
        "diagnostic_k_min": metadata.get("diagnostic_k_min"),
        "diagnostic_k_max": metadata.get("diagnostic_k_max"),
        "diagnostic_reconstruction_role": metadata.get("diagnostic_reconstruction_role"),
        "observed_diagnostic_k_min": float(np.min(eigvals)),
        "observed_diagnostic_k_max": float(np.max(eigvals)),
        "max_reconstruction_abs_error": reconstruction_error,
        "residual_norm": _stats(np.linalg.norm(residual, axis=1)),
        "residual_saturation_rate_by_dim": np.mean(saturation, axis=0).tolist(),
        "residual_bound_excess_max": float(np.max(np.abs(residual) - bounds[None, :])),
    }


def _find_datasets(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("eligible_residual_bc.npz") if path.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Track A residual-first label artifacts.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    datasets = _find_datasets(args.dataset_root)
    summaries = [_dataset_summary(path) for path in datasets]
    aggregate = {
        "schema_version": "residual_first_label_audit_v1",
        "dataset_root": str(args.dataset_root),
        "dataset_count": len(summaries),
        "datasets": summaries,
        "all_label_projection_ok": all(row["label_projection_ok"] for row in summaries),
        "max_reconstruction_abs_error": max((row["max_reconstruction_abs_error"] for row in summaries), default=0.0),
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "audit_summary.json"
    summary_path.write_text(json.dumps(_json_ready(aggregate), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Residual-First Label Audit",
        "",
        f"- Dataset root: `{args.dataset_root}`",
        f"- Dataset count: `{len(summaries)}`",
        f"- All residual-first: `{aggregate['all_label_projection_ok']}`",
        f"- Max reconstruction abs error: `{aggregate['max_reconstruction_abs_error']}`",
        "",
        "| Dataset | Projection | Samples | Residual bound | Baseline K | Diagnostic K range | Reconstruction error |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| `{Path(str(row['dataset'])).name}` | `{row['label_projection']}` | {row['sample_count']} | "
            f"`{row['residual_bound']}` | {row['baseline_k']} | "
            f"{row['observed_diagnostic_k_min']:.6g} to {row['observed_diagnostic_k_max']:.6g} | "
            f"{row['max_reconstruction_abs_error']:.3g} |"
        )
    report_path = args.output_root / "audit_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote: {summary_path}")
    print(f"wrote: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
