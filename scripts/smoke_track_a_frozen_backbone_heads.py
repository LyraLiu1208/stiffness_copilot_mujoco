from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.frozen_vision_backbone import (  # noqa: E402
    FrozenBackbonePreprocessConfig,
    build_synthetic_rgb_batch,
    run_frozen_backbone_head_smoke,
)
from stiffness_copilot_mujoco.scenes import scene_names  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "track_a_backbone_smoke"


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_run_dir(output_root: Path, *, dinov3_entrypoint: str, seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = output_root / f"{stamp}_{dinov3_entrypoint}_seed{seed}"
    run_dir = base
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{stamp}_{dinov3_entrypoint}_seed{seed}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a local-only frozen DINOv3 small backbone with scene-specific heads.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset", type=Path, default=None, help="Optional artifact dataset with rgb_images for smoke input.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--dinov3-checkpoint", type=Path, required=True)
    parser.add_argument("--dinov3-entrypoint", type=str, required=True)
    parser.add_argument("--head-hidden-dim", type=int, default=64)
    parser.add_argument("--scene", action="append", choices=scene_names(), help="Limit the smoke to one or more scenes.")
    parser.add_argument(
        "--synthetic-rgb",
        action="store_true",
        help="Force synthetic RGB input even if --dataset is provided.",
    )
    args = parser.parse_args(argv)

    scene_list = tuple(args.scene or scene_names())
    run_dir = _make_run_dir(args.output_root, dinov3_entrypoint=args.dinov3_entrypoint, seed=args.seed)
    config_payload = {
        "output_root": str(args.output_root),
        "run_dir": str(run_dir),
        "dataset": None if args.dataset is None else str(args.dataset),
        "batch_size": int(args.batch_size),
        "image_width": int(args.image_width),
        "image_height": int(args.image_height),
        "seed": int(args.seed),
        "dinov3_repo": str(args.dinov3_repo),
        "dinov3_checkpoint": str(args.dinov3_checkpoint),
        "dinov3_entrypoint": args.dinov3_entrypoint,
        "head_hidden_dim": int(args.head_hidden_dim),
        "scenes": list(scene_list),
        "synthetic_rgb": bool(args.synthetic_rgb),
        "preprocessing_config": FrozenBackbonePreprocessConfig().to_metadata(),
    }
    _write_json(run_dir / "run_config.json", config_payload)

    try:
        if args.synthetic_rgb or args.dataset is None:
            rgb_batch = build_synthetic_rgb_batch(
                batch_size=args.batch_size,
                height=args.image_height,
                width=args.image_width,
                seed=args.seed,
            )
            dataset_path = None
        else:
            rgb_batch = None
            dataset_path = args.dataset
        report = run_frozen_backbone_head_smoke(
            rgb_batch=rgb_batch,
            dataset_path=dataset_path,
            batch_size=args.batch_size,
            hidden_dim=args.head_hidden_dim,
            seed=args.seed,
            dinov3_repo=args.dinov3_repo,
            dinov3_checkpoint=args.dinov3_checkpoint,
            dinov3_entrypoint=args.dinov3_entrypoint,
            preprocess_config=FrozenBackbonePreprocessConfig(),
            scenes=scene_list,
        )
        _write_json(run_dir / "smoke_report.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # pragma: no cover - smoke failure path
        error_payload = {
            "status": "failed",
            "error_type": exc.__class__.__name__,
            "error": str(exc),
            "run_dir": str(run_dir),
            "config": config_payload,
        }
        _write_json(run_dir / "smoke_error.json", error_payload)
        print(json.dumps(error_payload, indent=2, sort_keys=True), file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
