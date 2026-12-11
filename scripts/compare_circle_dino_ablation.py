from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _as_float(value: Any) -> float:
    return float(value)


def _as_int(value: Any) -> int:
    return int(value)


def _normalize_path(value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    return (ROOT / path).resolve()


def _same_path(left: Any, right: Any) -> bool:
    try:
        return _normalize_path(left) == _normalize_path(right)
    except Exception:
        return str(left) == str(right)


@dataclass(frozen=True)
class RunMetrics:
    method: str
    backbone_type: str
    controller_id: str
    dataset_path: str
    train_split_path: str
    paired_episode_specs_path: str
    episode_ids: list[int]
    episode_spec_ids: list[str]
    success_rate: float
    mean_max_contact_force: float
    median_max_contact_force: float
    force_delta_vs_baseline: float
    force_delta_vs_small_cnn: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "backbone_type": self.backbone_type,
            "controller_id": self.controller_id,
            "dataset_path": self.dataset_path,
            "train_split_path": self.train_split_path,
            "paired_episode_specs_path": self.paired_episode_specs_path,
            "episode_ids": self.episode_ids,
            "episode_spec_ids": self.episode_spec_ids,
            "success_rate": self.success_rate,
            "mean_max_contact_force": self.mean_max_contact_force,
            "median_max_contact_force": self.median_max_contact_force,
            "force_delta_vs_baseline": self.force_delta_vs_baseline,
            "force_delta_vs_small_cnn": self.force_delta_vs_small_cnn,
        }


@dataclass(frozen=True)
class Thread3RunMetrics:
    method: str
    augmentation_mode: str
    backbone_type: str
    controller_id: str
    dataset_path: str
    train_split_path: str
    paired_episode_specs_path: str
    episode_ids: list[int]
    episode_spec_ids: list[str]
    success_rate: float
    mean_max_contact_force: float
    median_max_contact_force: float
    force_delta_vs_baseline: float
    force_delta_vs_dinov3_no_aug: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "augmentation_mode": self.augmentation_mode,
            "backbone_type": self.backbone_type,
            "controller_id": self.controller_id,
            "dataset_path": self.dataset_path,
            "train_split_path": self.train_split_path,
            "paired_episode_specs_path": self.paired_episode_specs_path,
            "episode_ids": self.episode_ids,
            "episode_spec_ids": self.episode_spec_ids,
            "success_rate": self.success_rate,
            "mean_max_contact_force": self.mean_max_contact_force,
            "median_max_contact_force": self.median_max_contact_force,
            "force_delta_vs_baseline": self.force_delta_vs_baseline,
            "force_delta_vs_dinov3_no_aug": self.force_delta_vs_dinov3_no_aug,
        }


def _load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _read_json(run_dir / "paired_v2_metadata.json")
    rows = _read_csv(run_dir / "paired_v2_episodes.csv")
    return metadata, rows


def _check_episode_alignment(left: list[dict[str, Any]], right: list[dict[str, Any]], *, label_left: str, label_right: str) -> None:
    if len(left) != len(right):
        raise ValueError(f"{label_left} and {label_right} have different episode counts: {len(left)} vs {len(right)}.")
    for index, (a, b) in enumerate(zip(left, right, strict=True)):
        if _as_int(a["episode_id"]) != _as_int(b["episode_id"]) or str(a["episode_spec_id"]) != str(b["episode_spec_id"]):
            raise ValueError(
                f"{label_left} and {label_right} differ at row {index}: "
                f"{a['episode_id']}/{a['episode_spec_id']} vs {b['episode_id']}/{b['episode_spec_id']}."
            )


def _summary(rows: list[dict[str, Any]], *, success_key: str, force_key: str) -> tuple[float, float, float]:
    success = np.asarray([_as_bool(row[success_key]) for row in rows], dtype=bool)
    forces = np.asarray([_as_float(row[force_key]) for row in rows], dtype=float)
    return (
        float(success.mean()) if success.size else 0.0,
        float(forces.mean()) if forces.size else 0.0,
        float(np.median(forces)) if forces.size else 0.0,
    )


def _format_table(rows: list[RunMetrics]) -> str:
    lines = [
        "# Circle DINOv3 Feasibility Ablation",
        "",
        "| method | backbone_type | controller_id | dataset_path | train_split_path | paired_episode_specs_path | success_rate | mean_max_contact_force | median_max_contact_force | force_delta_vs_baseline | force_delta_vs_small_cnn |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {method} | {backbone_type} | {controller_id} | {dataset_path} | {train_split_path} | {paired_episode_specs_path} | {success_rate:.6f} | {mean_max_contact_force:.6f} | {median_max_contact_force:.6f} | {force_delta_vs_baseline:.6f} | {force_delta_vs_small_cnn:.6f} |".format(
                **row.to_dict()
            )
        )
    return "\n".join(lines) + "\n"


def _format_thread3_table(rows: list[Thread3RunMetrics]) -> str:
    lines = [
        "# Circle DINOv3 Conservative Augmentation Ablation",
        "",
        "| method | augmentation_mode | backbone_type | controller_id | dataset_path | train_split_path | paired_episode_specs_path | success_rate | mean_max_contact_force | median_max_contact_force | force_delta_vs_baseline | force_delta_vs_dinov3_no_aug |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {method} | {augmentation_mode} | {backbone_type} | {controller_id} | {dataset_path} | {train_split_path} | {paired_episode_specs_path} | {success_rate:.6f} | {mean_max_contact_force:.6f} | {median_max_contact_force:.6f} | {force_delta_vs_baseline:.6f} | {force_delta_vs_dinov3_no_aug:.6f} |".format(
                **row.to_dict()
            )
        )
    return "\n".join(lines) + "\n"


def _run_legacy_comparison(args: Any) -> int:
    small_meta, small_rows = _load_run(args.small_cnn_screening)
    dino_meta, dino_rows = _load_run(args.dinov3_screening)
    _check_episode_alignment(small_rows, dino_rows, label_left="small-cnn run", label_right="DINOv3 run")

    if str(small_meta.get("episode_specs_path")) != str(args.paired_episode_specs_path):
        raise ValueError("small-CNN run did not use the frozen paired episode_specs file.")
    if str(dino_meta.get("episode_specs_path")) != str(args.paired_episode_specs_path):
        raise ValueError("DINOv3 run did not use the frozen paired episode_specs file.")

    if str(small_meta.get("controllers_yaml")) != str(dino_meta.get("controllers_yaml")):
        raise ValueError("Runs do not share the same controller registry.")
    if str(small_meta.get("reference_controller_id")) != str(dino_meta.get("reference_controller_id")):
        raise ValueError("Runs do not share the same controller_id.")
    for index, (small_row, dino_row) in enumerate(zip(small_rows, dino_rows, strict=True)):
        if _as_bool(small_row["baseline_insertion_success"]) != _as_bool(dino_row["baseline_insertion_success"]):
            raise ValueError(f"Baseline success differs between runs at row {index}.")
        if not np.isclose(_as_float(small_row["baseline_max_contact_force"]), _as_float(dino_row["baseline_max_contact_force"]), atol=1e-9, rtol=0.0):
            raise ValueError(f"Baseline max_contact_force differs between runs at row {index}.")

    baseline_rows = small_rows
    small_res_rows = small_rows
    dino_res_rows = dino_rows

    baseline_success, baseline_mean, baseline_median = _summary(
        baseline_rows,
        success_key="baseline_insertion_success",
        force_key="baseline_max_contact_force",
    )
    small_res_success, small_res_mean, small_res_median = _summary(
        small_res_rows,
        success_key="residual_insertion_success",
        force_key="residual_max_contact_force",
    )
    dino_res_success, dino_res_mean, dino_res_median = _summary(
        dino_res_rows,
        success_key="residual_insertion_success",
        force_key="residual_max_contact_force",
    )

    baseline_row = RunMetrics(
        method="fixed_baseline_controller",
        backbone_type="fixed_controller",
        controller_id=str(small_meta["baseline_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in baseline_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in baseline_rows],
        success_rate=baseline_success,
        mean_max_contact_force=baseline_mean,
        median_max_contact_force=baseline_median,
        force_delta_vs_baseline=0.0,
        force_delta_vs_small_cnn=baseline_mean - small_res_mean,
    )
    small_row = RunMetrics(
        method="old_small_cnn_residual",
        backbone_type=str(small_meta.get("backbone_type", "small_cnn_trainable")),
        controller_id=str(small_meta["reference_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in small_res_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in small_res_rows],
        success_rate=small_res_success,
        mean_max_contact_force=small_res_mean,
        median_max_contact_force=small_res_median,
        force_delta_vs_baseline=small_res_mean - baseline_mean,
        force_delta_vs_small_cnn=0.0,
    )
    dino_row = RunMetrics(
        method="frozen_dinov3_residual",
        backbone_type=str(dino_meta.get("backbone_type", "dinov3_small_frozen")),
        controller_id=str(dino_meta["reference_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in dino_res_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in dino_res_rows],
        success_rate=dino_res_success,
        mean_max_contact_force=dino_res_mean,
        median_max_contact_force=dino_res_median,
        force_delta_vs_baseline=dino_res_mean - baseline_mean,
        force_delta_vs_small_cnn=dino_res_mean - small_res_mean,
    )

    rows = [baseline_row, small_row, dino_row]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_payload = {
        "dataset_path": str(args.dataset_path),
        "train_split_path": str(args.train_split_path),
        "paired_episode_specs_path": str(args.paired_episode_specs_path),
        "small_cnn_screening": str(args.small_cnn_screening),
        "dinov3_screening": str(args.dinov3_screening),
        "rows": [row.to_dict() for row in rows],
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "comparison.md").write_text(_format_table(rows), encoding="utf-8")
    with (args.output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "method",
            "backbone_type",
            "controller_id",
            "dataset_path",
            "train_split_path",
            "paired_episode_specs_path",
            "success_rate",
            "mean_max_contact_force",
            "median_max_contact_force",
            "force_delta_vs_baseline",
            "force_delta_vs_small_cnn",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: getattr(row, key) for key in fieldnames})
    print(json.dumps(comparison_payload, indent=2, sort_keys=True))
    return 0


def _run_thread3_comparison(args: Any) -> int:
    no_aug_screening = args.no_aug_screening or args.dinov3_screening
    if args.no_aug_screening is not None and str(args.no_aug_screening) != str(args.dinov3_screening):
        raise ValueError("--no-aug-screening and --dinov3-screening must refer to the same no-aug run when both are provided.")

    no_aug_meta, no_aug_rows = _load_run(no_aug_screening)
    light_meta, light_rows = _load_run(args.light_aug_screening)
    _check_episode_alignment(no_aug_rows, light_rows, label_left="DINOv3 no-aug run", label_right="DINOv3 light-aug run")

    if not _same_path(no_aug_meta.get("episode_specs_path"), args.paired_episode_specs_path):
        raise ValueError("DINOv3 no-aug run did not use the frozen paired episode_specs file.")
    if not _same_path(light_meta.get("episode_specs_path"), args.paired_episode_specs_path):
        raise ValueError("DINOv3 light-aug run did not use the frozen paired episode_specs file.")
    if not _same_path(no_aug_meta.get("controllers_yaml"), light_meta.get("controllers_yaml")):
        raise ValueError("No-aug and light-aug runs do not share the same controller registry.")
    if str(no_aug_meta.get("reference_controller_id")) != str(light_meta.get("reference_controller_id")):
        raise ValueError("No-aug and light-aug runs do not share the same controller_id.")
    if str(no_aug_meta.get("baseline_controller_id")) != str(light_meta.get("baseline_controller_id")):
        raise ValueError("No-aug and light-aug runs do not share the same baseline controller.")
    for index, (no_aug_row, light_row) in enumerate(zip(no_aug_rows, light_rows, strict=True)):
        if _as_bool(no_aug_row["baseline_insertion_success"]) != _as_bool(light_row["baseline_insertion_success"]):
            raise ValueError(f"Baseline success differs between no-aug and light-aug runs at row {index}.")
        if not np.isclose(_as_float(no_aug_row["baseline_max_contact_force"]), _as_float(light_row["baseline_max_contact_force"]), atol=1e-9, rtol=0.0):
            raise ValueError(f"Baseline max_contact_force differs between no-aug and light-aug runs at row {index}.")

    baseline_success, baseline_mean, baseline_median = _summary(
        no_aug_rows,
        success_key="baseline_insertion_success",
        force_key="baseline_max_contact_force",
    )
    no_aug_success, no_aug_mean, no_aug_median = _summary(
        no_aug_rows,
        success_key="residual_insertion_success",
        force_key="residual_max_contact_force",
    )
    light_success, light_mean, light_median = _summary(
        light_rows,
        success_key="residual_insertion_success",
        force_key="residual_max_contact_force",
    )

    baseline_row = Thread3RunMetrics(
        method="fixed_baseline_controller",
        augmentation_mode="fixed_controller",
        backbone_type="fixed_controller",
        controller_id=str(no_aug_meta["baseline_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in no_aug_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in no_aug_rows],
        success_rate=baseline_success,
        mean_max_contact_force=baseline_mean,
        median_max_contact_force=baseline_median,
        force_delta_vs_baseline=0.0,
        force_delta_vs_dinov3_no_aug=baseline_mean - no_aug_mean,
    )
    no_aug_row = Thread3RunMetrics(
        method="frozen_dinov3_no_aug",
        augmentation_mode="none",
        backbone_type=str(no_aug_meta.get("backbone_type", "dinov3_small_frozen")),
        controller_id=str(no_aug_meta["reference_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in no_aug_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in no_aug_rows],
        success_rate=no_aug_success,
        mean_max_contact_force=no_aug_mean,
        median_max_contact_force=no_aug_median,
        force_delta_vs_baseline=no_aug_mean - baseline_mean,
        force_delta_vs_dinov3_no_aug=0.0,
    )
    light_row = Thread3RunMetrics(
        method="frozen_dinov3_light_aug",
        augmentation_mode="light",
        backbone_type=str(light_meta.get("backbone_type", "dinov3_small_frozen")),
        controller_id=str(light_meta["reference_controller_id"]),
        dataset_path=str(args.dataset_path),
        train_split_path=str(args.train_split_path),
        paired_episode_specs_path=str(args.paired_episode_specs_path),
        episode_ids=[_as_int(row["episode_id"]) for row in light_rows],
        episode_spec_ids=[str(row["episode_spec_id"]) for row in light_rows],
        success_rate=light_success,
        mean_max_contact_force=light_mean,
        median_max_contact_force=light_median,
        force_delta_vs_baseline=light_mean - baseline_mean,
        force_delta_vs_dinov3_no_aug=light_mean - no_aug_mean,
    )

    rows = [baseline_row, no_aug_row, light_row]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_payload = {
        "mode": "thread3_conservative_augmentation_ablation",
        "dataset_path": str(args.dataset_path),
        "train_split_path": str(args.train_split_path),
        "paired_episode_specs_path": str(args.paired_episode_specs_path),
        "small_cnn_screening": str(args.small_cnn_screening),
        "dinov3_screening": str(args.dinov3_screening),
        "no_aug_screening": str(no_aug_screening),
        "light_aug_screening": str(args.light_aug_screening),
        "rows": [row.to_dict() for row in rows],
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(comparison_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "comparison.md").write_text(_format_thread3_table(rows), encoding="utf-8")
    with (args.output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "method",
            "augmentation_mode",
            "backbone_type",
            "controller_id",
            "dataset_path",
            "train_split_path",
            "paired_episode_specs_path",
            "success_rate",
            "mean_max_contact_force",
            "median_max_contact_force",
            "force_delta_vs_baseline",
            "force_delta_vs_dinov3_no_aug",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: getattr(row, key) for key in fieldnames})
    print(json.dumps(comparison_payload, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare the circle small-CNN residual against frozen DINOv3 residual.")
    parser.add_argument("--small-cnn-screening", type=Path, required=True)
    parser.add_argument("--dinov3-screening", type=Path, required=True)
    parser.add_argument("--no-aug-screening", type=Path, default=None)
    parser.add_argument("--light-aug-screening", type=Path, default=None)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--train-split-path", type=Path, required=True)
    parser.add_argument("--paired-episode-specs-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.light_aug_screening is not None:
        return _run_thread3_comparison(args)
    return _run_legacy_comparison(args)


if __name__ == "__main__":
    raise SystemExit(main())
