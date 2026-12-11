"""Read-only Track A mainline artifact contract audit.

Canonical usage:
PYTHONPATH=src python scripts/check_track_a_artifact_contracts.py \
  --json-output artifacts/track_a_artifact_audit.json \
  --markdown-output artifacts/track_a_artifact_audit.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.track_a_artifact_audit import (  # noqa: E402
    AUDIT_VERSION,
    audit_track_a_mainline_contracts,
    render_markdown_summary,
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Track A mainline artifact contracts in a read-only way.")
    parser.add_argument(
        "--scene",
        action="append",
        choices=("circle", "polygon", "star"),
        help="Limit audit to one or more scenes. Defaults to all current mainline scenes.",
    )
    parser.add_argument("--json-output", type=Path, default=None, help="Optional path to write the JSON audit report.")
    parser.add_argument("--markdown-output", type=Path, default=None, help="Optional path to write a markdown summary.")
    args = parser.parse_args(argv)

    scenes = tuple(args.scene or ("circle", "polygon", "star"))
    report = audit_track_a_mainline_contracts(scenes=scenes)
    report["audit_version"] = AUDIT_VERSION
    report["scenes"] = list(scenes)
    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(json_text, end="")
    if args.json_output is not None:
        _write_text(args.json_output, json_text)
    if args.markdown_output is not None:
        _write_text(args.markdown_output, render_markdown_summary(report))
    failed_records = [record for record in report.get("records", []) if record.get("status") == "failed"]
    if failed_records:
        for record in failed_records:
            errors = record.get("errors") or ["unknown invariant failure"]
            first_error = errors[0]
            print(f"ERROR: scene {record.get('scene')} failed: {first_error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover - CLI failure path
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
