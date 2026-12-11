#!/usr/bin/env python3
"""Generate a dry-safe codebase map for the thesis MuJoCo project.

The generator is intentionally static: it does not import project modules and
does not run training or evaluation commands. It only uses filesystem scans,
AST parsing, text matching, and lightweight artifact directory summaries.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_IMPORT_PREFIX = "stiffness_copilot_mujoco"
LARGE_ARTIFACT_SUFFIXES = {
    ".npz",
    ".npy",
    ".csv",
    ".tsv",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".pptx",
    ".xlsx",
}

TRACK_A_ACTIVE = {
    "collect_residual_bc_dataset.py",
    "train_residual_bc.py",
    "evaluate_residual_bc.py",
    "evaluate_residual_bc_pareto.py",
    "relabel_residual_bc_dataset.py",
}

TRACK_B_ACTIVE = {
    "train_residual_rrl.py",
    "evaluate_residual_rrl.py",
}

SHARED_DIAGNOSTIC = {
    "view_base_controller.py",
    "evaluate_base_controller.py",
    "check_contact_state.py",
    "analyze_residual_timing.py",
    "analyze_residual_eval_trace.py",
    "analyze_residual_bc_separability.py",
    "render_scene_xml.py",
}

LEGACY_ACTIVE_OR_AVAILABLE = {
    "collect_learning_dataset.py",
    "train_supervised_baseline.py",
    "evaluate_learned_stiffness_baseline.py",
    "evaluate_fixed_stiffness_baselines.py",
    "plot_fixed_stiffness_baselines.py",
    "view_fixed_stiffness_baseline.py",
    "check_learning_dataset.py",
    "inspect_learning_dataset.py",
}

DIAGNOSTIC_CONTROL_BRANCH = {
    "build_augmented_residual_bc_dataset.py",
    "train_augmented_residual_bc.py",
    "evaluate_augmented_residual_bc.py",
}

ACTIVE_ENTRYPOINTS = sorted(TRACK_A_ACTIVE | TRACK_B_ACTIVE)

PREFERRED_SCRIPT_ORDER = {
    "collect_residual_bc_dataset.py": 10,
    "train_residual_bc.py": 20,
    "evaluate_residual_bc.py": 30,
    "evaluate_residual_bc_pareto.py": 40,
    "relabel_residual_bc_dataset.py": 50,
    "train_residual_rrl.py": 60,
    "evaluate_residual_rrl.py": 70,
}

REQUIRED_MARKDOWN_SECTIONS = [
    "## Source Of Truth",
    "## Known Documentation Conflicts",
    "## Track A Active Entry Points",
    "## Track B Active Entry Points",
    "## Shared Evaluation And Diagnostic Tools",
    "## Legacy Deprecated Experimental Inventory",
    "## Manual Review Notes / Caveats",
    "## Config And Scene Map",
    "## Artifact Naming Convention",
    "## Report Naming Convention",
    "## Current Git Status",
    "## Immediate Next Gate",
]


@dataclass
class ScriptInfo:
    path: str
    argparse_description: str | None = None
    cli_arguments: list[str] = field(default_factory=list)
    project_imports: list[str] = field(default_factory=list)
    has_main_guard: bool = False
    output_root_literals: list[str] = field(default_factory=list)
    readme_mentions: list[str] = field(default_factory=list)
    inferred_category: str = "Unclassified / review required"
    confidence: str = "low"
    evidence: list[str] = field(default_factory=list)
    parse_error: str | None = None


def relpath(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if limit is not None:
        return text[:limit]
    return text


def iter_files(root: Path, patterns: tuple[str, ...], skip_dirs: set[str] | None = None) -> list[Path]:
    skip_dirs = skip_dirs or {".git", "__pycache__", ".pytest_cache", ".venv"}
    found: list[Path] = []
    if not root.exists():
        return found
    for path in root.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file() and any(path.match(pattern) for pattern in patterns):
            found.append(path)
    return sorted(found)


def ast_string(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def looks_like_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    left = test.left
    right = test.comparators[0]
    names = []
    for item in (left, right):
        if isinstance(item, ast.Name):
            names.append(item.id)
        elif isinstance(item, ast.Constant):
            names.append(item.value)
    return "__name__" in names and "__main__" in names and isinstance(test.ops[0], ast.Eq)


def literal_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return node.__class__.__name__


def extract_python_script_info(path: Path, repo_root: Path, readme_index: dict[str, list[str]]) -> ScriptInfo:
    text = read_text(path)
    info = ScriptInfo(path=relpath(path, repo_root))
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        info.parse_error = f"{exc.msg} at line {exc.lineno}"
        info.evidence.append("syntax parse failed")
        classify_script(info)
        return info

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node.func)
            if name.endswith("ArgumentParser"):
                for keyword in node.keywords:
                    if keyword.arg == "description":
                        description = ast_string(keyword.value)
                        if description:
                            info.argparse_description = description.strip()
            if name.endswith("add_argument"):
                flags = [ast_string(arg) for arg in node.args]
                info.cli_arguments.extend(flag for flag in flags if flag and flag.startswith("-"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PROJECT_IMPORT_PREFIX):
                    info.project_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith(PROJECT_IMPORT_PREFIX):
                info.project_imports.append(node.module)
        elif isinstance(node, ast.If) and looks_like_main_guard(node):
            info.has_main_guard = True
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets: list[ast.AST]
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
                value = node.value
            else:
                targets = [node.target]
                value = node.value
            target_names = [literal_unparse(target) for target in targets]
            target_joined = " ".join(target_names).upper()
            value_text = literal_unparse(value) if value is not None else ""
            if (
                "OUTPUT" in target_joined
                or "ARTIFACT" in target_joined
                or "DEFAULT_OUTPUT_ROOT" in target_joined
            ) and ("artifacts" in value_text or "OUTPUT" in target_joined):
                info.output_root_literals.append(f"{', '.join(target_names)} = {value_text}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "artifacts" in node.value:
            literal = node.value.strip()
            if literal not in info.output_root_literals:
                info.output_root_literals.append(literal)

    info.cli_arguments = sorted(set(info.cli_arguments))
    info.project_imports = sorted(set(info.project_imports))
    info.output_root_literals = sorted(set(info.output_root_literals))
    info.readme_mentions = readme_index.get(path.name, [])
    classify_script(info)
    return info


def classify_script(info: ScriptInfo) -> None:
    name = Path(info.path).name
    text = " ".join(
        [
            name,
            info.path,
            info.argparse_description or "",
            " ".join(info.project_imports),
            " ".join(info.output_root_literals),
        ]
    ).lower()
    evidence: list[str] = []

    if name == "generate_codebase_map.py":
        info.inferred_category = "Codebase organization automation"
        info.confidence = "high"
        info.evidence = ["this generator is the Module 0 automation deliverable"]
        return

    if "scripts/research_sweeps/" in info.path:
        evidence.append("path is under scripts/research_sweeps")
        if "residual_bc" in text:
            evidence.append("residual BC sweep naming/imports")
        info.inferred_category = "Research sweep / experimental inventory"
        info.confidence = "high"
        info.evidence = evidence
        return

    if name in TRACK_A_ACTIVE:
        evidence.append("seed rule: known residual BC active entry point")
        if "residual_bc" in text:
            evidence.append("residual_bc appears in filename, description, imports, or artifacts")
        if info.readme_mentions:
            evidence.append(f"mentioned in {', '.join(info.readme_mentions)}")
        info.inferred_category = "Track A active: residual BC"
        info.confidence = "high"
        info.evidence = evidence
        return

    if name in TRACK_B_ACTIVE:
        evidence.append("seed rule: known residual RRL active entry point")
        if "residual_rrl" in text or "ppo" in text:
            evidence.append("residual_rrl/PPO appears in filename, description, imports, or artifacts")
        if info.readme_mentions:
            evidence.append(f"mentioned in {', '.join(info.readme_mentions)}")
        info.inferred_category = "Track B active: direct residual RRL"
        info.confidence = "high"
        info.evidence = evidence
        return

    if name in DIAGNOSTIC_CONTROL_BRANCH:
        evidence.append("seed rule: augmented residual BC diagnostic/control branch")
        if "augmented_residual_bc" in text:
            evidence.append("augmented_residual_bc appears in filename, description, imports, or artifacts")
        if info.readme_mentions:
            evidence.append(f"mentioned in {', '.join(info.readme_mentions)}")
        info.inferred_category = "Diagnostic/control branch: augmented residual BC"
        info.confidence = "high"
        info.evidence = evidence
        return

    if name in SHARED_DIAGNOSTIC:
        evidence.append("seed rule: shared baseline, scene, or diagnostic utility")
        if any(token in text for token in ("analyze", "check", "base_controller", "trace", "contact", "scene")):
            evidence.append("diagnostic/base/contact/scene keywords")
        if info.readme_mentions:
            evidence.append(f"mentioned in {', '.join(info.readme_mentions)}")
        info.inferred_category = "Shared evaluation / diagnostic tool"
        info.confidence = "high"
        info.evidence = evidence
        return

    if name in LEGACY_ACTIVE_OR_AVAILABLE:
        evidence.append("seed rule: legacy supervised/fixed/learned stiffness baseline or old learning dataset utility")
        if any(token in text for token in ("supervised", "fixed_stiffness", "learned_stiffness", "learning_dataset")):
            evidence.append("legacy baseline or old learning dataset keywords")
        if info.readme_mentions:
            evidence.append(f"mentioned in {', '.join(info.readme_mentions)}")
        info.inferred_category = "Legacy / deprecated / compatibility utility"
        info.confidence = "high"
        info.evidence = evidence
        return

    if "residual_rrl" in text or "ppo" in text:
        info.inferred_category = "Track B candidate: residual RRL"
        info.confidence = "medium"
        info.evidence = ["residual_rrl/PPO evidence without active seed rule"]
    elif "residual_bc" in text:
        info.inferred_category = "Track A candidate: residual BC"
        info.confidence = "medium"
        info.evidence = ["residual_bc evidence without active seed rule"]
    elif any(token in text for token in ("analyze", "check", "diagnostic", "trace", "contact")):
        info.inferred_category = "Shared diagnostic candidate"
        info.confidence = "medium"
        info.evidence = ["diagnostic/check/analyze keywords"]
    else:
        info.inferred_category = "Unclassified / review required"
        info.confidence = "low"
        info.evidence = ["no seed rule or strong keyword evidence"]


def build_readme_index(repo_root: Path) -> dict[str, list[str]]:
    docs = [
        repo_root / "README.md",
        repo_root / "scripts" / "README.md",
    ]
    index: dict[str, list[str]] = defaultdict(list)
    script_names = [path.name for path in iter_files(repo_root / "scripts", ("*.py",))]
    for doc in docs:
        text = read_text(doc, limit=200_000)
        if not text:
            continue
        rel = relpath(doc, repo_root)
        for script_name in script_names:
            if script_name in text:
                index[script_name].append(rel)
    return dict(index)


def inventory_scripts(repo_root: Path) -> list[ScriptInfo]:
    readme_index = build_readme_index(repo_root)
    paths = iter_files(repo_root / "scripts", ("*.py",))
    infos = [extract_python_script_info(path, repo_root, readme_index) for path in paths]
    seen = Counter(info.path for info in infos)
    duplicates = [path for path, count in seen.items() if count != 1]
    if duplicates:
        raise RuntimeError(f"Script inventory duplicates or missing uniqueness: {duplicates}")
    return infos


def summarize_tree(root: Path, repo_root: Path, patterns: tuple[str, ...]) -> dict[str, Any]:
    files = iter_files(root, patterns)
    by_dir: dict[str, int] = Counter(relpath(path.parent, repo_root) for path in files)
    by_suffix: dict[str, int] = Counter(path.suffix or "[no suffix]" for path in files)
    return {
        "root": relpath(root, repo_root),
        "file_count": len(files),
        "by_dir": dict(sorted(by_dir.items())),
        "by_suffix": dict(sorted(by_suffix.items())),
        "files": [relpath(path, repo_root) for path in files],
    }


def summarize_source_modules(repo_root: Path) -> dict[str, Any]:
    src_root = repo_root / "src" / PROJECT_IMPORT_PREFIX
    files = iter_files(src_root, ("*.py",))
    by_package: dict[str, list[str]] = defaultdict(list)
    for path in files:
        rel = relpath(path, src_root)
        package = rel.split("/", 1)[0] if "/" in rel else "[root]"
        by_package[package].append(relpath(path, repo_root))
    return {
        "root": relpath(src_root, repo_root),
        "file_count": len(files),
        "packages": {key: sorted(value) for key, value in sorted(by_package.items())},
    }


def summarize_artifacts(repo_root: Path, max_depth: int = 3) -> dict[str, Any]:
    artifacts_root = repo_root / "artifacts"
    if not artifacts_root.exists():
        return {"root": "artifacts", "exists": False, "directories": [], "suffix_counts": {}}

    directories: list[dict[str, Any]] = []
    suffix_counts: Counter[str] = Counter()
    skipped_large_suffix_counts: Counter[str] = Counter()

    for directory in sorted(path for path in artifacts_root.rglob("*") if path.is_dir()):
        rel = relpath(directory, artifacts_root)
        depth = 0 if rel == "." else len(Path(rel).parts)
        if depth > max_depth:
            continue
        immediate_files = [path for path in directory.iterdir() if path.is_file()]
        child_dirs = [path for path in directory.iterdir() if path.is_dir()]
        for file_path in immediate_files:
            suffix = file_path.suffix or "[no suffix]"
            suffix_counts[suffix] += 1
            if suffix.lower() in LARGE_ARTIFACT_SUFFIXES:
                skipped_large_suffix_counts[suffix] += 1
        directories.append(
            {
                "path": relpath(directory, repo_root),
                "depth": depth,
                "immediate_files": len(immediate_files),
                "child_dirs": len(child_dirs),
                "suffix_counts": dict(sorted(Counter(path.suffix or "[no suffix]" for path in immediate_files).items())),
            }
        )

    root_files = [path for path in artifacts_root.iterdir() if path.is_file()]
    if root_files:
        directories.insert(
            0,
            {
                "path": relpath(artifacts_root, repo_root),
                "depth": 0,
                "immediate_files": len(root_files),
                "child_dirs": len([path for path in artifacts_root.iterdir() if path.is_dir()]),
                "suffix_counts": dict(sorted(Counter(path.suffix or "[no suffix]" for path in root_files).items())),
            },
        )

    return {
        "root": relpath(artifacts_root, repo_root),
        "exists": True,
        "max_depth": max_depth,
        "directories": directories,
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "large_artifact_suffixes_not_parsed": dict(sorted(skipped_large_suffix_counts.items())),
    }


def summarize_configs_and_scenes(repo_root: Path) -> dict[str, Any]:
    configs = summarize_tree(repo_root / "configs", repo_root, ("*.yaml", "*.yml", "*.json", "*.toml"))
    scenes = summarize_tree(repo_root / "models" / "scenes", repo_root, ("*.xml", "*.yaml", "*.yml", "*.json", "*.toml"))
    geometry_terms = ("circle", "polygon", "star")
    geometry_map: dict[str, dict[str, list[str]]] = {}
    all_files = configs["files"] + scenes["files"]
    for geometry in geometry_terms:
        geometry_map[geometry] = {
            "configs": [path for path in configs["files"] if geometry in Path(path).name.lower()],
            "scene_xml": [path for path in scenes["files"] if geometry in Path(path).name.lower()],
        }
    return {
        "configs": configs,
        "scenes": scenes,
        "geometry_map": geometry_map,
    }


def summarize_docs(repo_root: Path, workspace_root: Path, thesis_root: Path) -> dict[str, Any]:
    docs = summarize_tree(repo_root / "docs", repo_root, ("*.md",))
    thesis_files = []
    if thesis_root.exists():
        for path in iter_files(thesis_root, ("*.md",)):
            thesis_files.append(relpath(path, workspace_root))
    project_files = [
        relpath(path, repo_root)
        for path in [
            repo_root / "README.md",
            repo_root / "scripts" / "README.md",
            repo_root / "pyproject.toml",
            repo_root / "setup.py",
            repo_root / "setup.cfg",
        ]
        if path.exists()
    ]
    return {
        "project_docs": docs,
        "project_root_files": project_files,
        "thesis_notes": sorted(thesis_files),
    }


def find_shell_scripts(repo_root: Path) -> list[str]:
    return [
        relpath(path, repo_root)
        for path in sorted(repo_root.rglob("*.sh"))
        if ".git" not in path.parts and "__pycache__" not in path.parts and ".venv" not in path.parts
    ]


def git_status(repo_root: Path) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--short"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        return [f"[git status unavailable: {exc}]"]
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0:
        lines.append(f"[git status exited {result.returncode}: {result.stderr.strip()}]")
    return lines


def detect_documentation_conflicts(repo_root: Path) -> list[str]:
    root_readme = read_text(repo_root / "README.md", limit=200_000)
    scripts_readme = read_text(repo_root / "scripts" / "README.md", limit=200_000)
    conflicts: list[str] = []
    if "No end-to-end PPO" in root_readme and "Residual RL" in scripts_readme:
        conflicts.append(
            "Root README still says no end-to-end PPO, while scripts/README.md documents an active Residual RL path."
        )
    if (
        "Residual BC remains the stable baseline and prior" in scripts_readme
        and "active path is torque-level" in root_readme
    ):
        conflicts.append(
            "Root README frames the active path as torque-level impedance and stiffness-label preparation, while scripts/README.md frames residual BC plus residual RRL as the current research path."
        )
    if not conflicts:
        conflicts.append("No high-signal README conflict detected by text rules; still review manually before citing old docs.")
    return conflicts


def command_for_script(script_path: str, extra_args: str = "") -> str:
    suffix = f" {extra_args}" if extra_args else ""
    return f"PYTHONPATH=src /opt/anaconda3/bin/python3 {script_path}{suffix}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    def clean(value: str) -> str:
        return value.replace("\n", " ").replace("|", "\\|").strip()

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(clean(item) for item in row) + " |")
    return "\n".join(lines)


def sort_scripts_for_display(scripts: list[ScriptInfo]) -> list[ScriptInfo]:
    return sorted(scripts, key=lambda info: (PREFERRED_SCRIPT_ORDER.get(Path(info.path).name, 999), info.path))


def render_script_rows(scripts: list[ScriptInfo], category_filter: str | None = None) -> list[list[str]]:
    rows: list[list[str]] = []
    for info in sort_scripts_for_display(scripts):
        if category_filter and category_filter not in info.inferred_category:
            continue
        rows.append(
            [
                info.path,
                info.inferred_category,
                info.confidence,
                "; ".join(info.evidence),
                info.argparse_description or "",
            ]
        )
    return rows


def render_markdown(inventory: dict[str, Any]) -> str:
    scripts = [ScriptInfo(**item) for item in inventory["scripts"]]
    track_a = [item for item in scripts if item.inferred_category == "Track A active: residual BC"]
    track_b = [item for item in scripts if item.inferred_category == "Track B active: direct residual RRL"]
    shared = [item for item in scripts if item.inferred_category == "Shared evaluation / diagnostic tool"]
    legacy = [
        item
        for item in scripts
        if item.inferred_category
        in {
            "Legacy / deprecated / compatibility utility",
            "Diagnostic/control branch: augmented residual BC",
            "Research sweep / experimental inventory",
            "Unclassified / review required",
            "Track A candidate: residual BC",
            "Track B candidate: residual RRL",
            "Shared diagnostic candidate",
            "Codebase organization automation",
        }
    ]

    generated_at = inventory["metadata"]["generated_at"]
    repo_root = inventory["metadata"]["repo_root"]
    thesis_root = inventory["metadata"]["thesis_root"]
    git_lines = inventory["git_status"]
    git_status_text = "\n".join(f"- `{line}`" for line in git_lines) if git_lines else "- Clean working tree."

    artifact_rows = [
        [
            item["path"],
            str(item["immediate_files"]),
            str(item["child_dirs"]),
            ", ".join(f"{key}:{value}" for key, value in item["suffix_counts"].items()) or "-",
        ]
        for item in inventory["artifacts"]["directories"]
    ]
    if not artifact_rows:
        artifact_rows = [["artifacts", "0", "0", "-"]]

    geometry_rows: list[list[str]] = []
    for geometry, data in inventory["configs_and_scenes"]["geometry_map"].items():
        geometry_rows.append(
            [
                geometry,
                ", ".join(data["configs"]) or "-",
                ", ".join(data["scene_xml"]) or "-",
            ]
        )

    package_rows = [
        [package, str(len(files)), ", ".join(files[:8]) + (" ..." if len(files) > 8 else "")]
        for package, files in inventory["source_modules"]["packages"].items()
    ]

    all_script_rows = render_script_rows(scripts)
    shell_rows = [[path] for path in inventory["shell_scripts"]] or [["-"]]
    project_file_rows = [[path] for path in inventory["docs"]["project_root_files"]] or [["-"]]

    lines = [
        "# Codebase Map v1",
        "",
        f"Generated: `{generated_at}`",
        f"Repository root: `{repo_root}`",
        f"Thesis notes root: `{thesis_root}`",
        "",
        "Purpose: organize the mixed old/new project state so Track A residual BC and Track B direct residual RRL can be developed without ambiguity. This map is static documentation and does not change algorithm, reward, observation, dataset, or evaluation behavior.",
        "",
        "## Source Of Truth",
        "",
        "- Primary plan: `Notes/thesis/thesis_plan_v8.md`.",
        "- Thesis-level result source: `colloquia/TU_Delft_presentation/presentation.pdf`.",
        "- Current direction: two-track comparison between physically grounded residual BC labels and direct rollout-level residual RL rewards.",
        "- Module 0 gate: finish codebase organization before simulation sanity, baseline reproduction, reward redesign, or geometry extension.",
        "",
        "## Known Documentation Conflicts",
        "",
    ]
    lines.extend(f"- {item}" for item in inventory["documentation_conflicts"])
    lines.extend(
        [
            "- Dirty files are recorded as facts only. The generator does not modify or stage existing dirty files.",
            "",
            "## Scanned Scope And Static Inputs",
            "",
            "- Python entry points: `scripts/**/*.py`.",
            "- Shell entry points: `*.sh` outside `.git`, `.venv`, and cache directories.",
            "- Project modules: `src/stiffness_copilot_mujoco/**`.",
            "- Configs and scenes: `configs/**/*.yaml|yml|json|toml` and `models/scenes/**`.",
            "- Documentation: `README.md`, `scripts/README.md`, `docs/**/*.md`, and `Notes/thesis/**/*.md`.",
            "- Packaging metadata: `pyproject.toml`, plus `setup.py` or `setup.cfg` if present.",
            "- Artifacts: directory structure and file-count summaries only; large data files are not parsed.",
            "",
            "Project static files:",
            "",
            markdown_table(["File"], project_file_rows),
            "",
            "Shell scripts:",
            "",
            markdown_table(["Script"], shell_rows),
            "",
            "## Top-Level Codebase Map",
            "",
            "- `stiffness_copilot_mujoco/`: core MuJoCo thesis codebase for this map.",
            "- `src/stiffness_copilot_mujoco/learning/`: dataset, stiffness-label, residual BC, augmented BC, supervised baseline, and residual RRL policy helpers.",
            "- `src/stiffness_copilot_mujoco/evaluation/`: paired evaluation and aggregate metric writers for fixed, learned, residual BC, augmented BC, and residual RRL policies.",
            "- `src/stiffness_copilot_mujoco/rollouts/`: rollout-level policy execution wrappers.",
            "- `src/stiffness_copilot_mujoco/rl/`: Gym-like residual insertion environment for direct residual RRL.",
            "- `src/stiffness_copilot_mujoco/controllers/`, `sim/`, `contact/`, `metrics/`: shared simulator, controller, contact-state, and metric foundation.",
            "- Adjacent context: `thesis_project/` and `lbx-rl-tasks-template/` are not part of the core Module 0 map unless a later thesis task explicitly pulls them in.",
            "",
            markdown_table(["Package", "Files", "Representative files"], package_rows),
            "",
            "## Track A Active Entry Points",
            "",
            "Track A learns residual stiffness from physically grounded complementary-stiffness labels.",
            "",
            markdown_table(["Script", "Category", "Confidence", "Evidence", "Description"], render_script_rows(track_a)),
            "",
            "Candidate starting commands:",
            "",
            "These commands identify useful entry points, but each still needs one manual smoke test in the next baseline or simulation-sanity thread before being treated as a validated recipe.",
        ]
    )
    for info in sort_scripts_for_display(track_a):
        if Path(info.path).name == "collect_residual_bc_dataset.py":
            lines.append(f"- Collect labels/dataset: `{command_for_script(info.path, '--scene circle --episodes 200 --seed 0')}`")
        elif Path(info.path).name == "train_residual_bc.py":
            lines.append(f"- Train residual BC: `{command_for_script(info.path, 'artifacts/datasets/residual_bc/circle_medium_200ep_seed0_residual_bc.npz --output artifacts/models/residual_bc/circle_medium_200ep_policy.npz')}`")
        elif Path(info.path).name == "evaluate_residual_bc.py":
            lines.append(f"- Evaluate base vs BC: `{command_for_script(info.path, 'artifacts/models/residual_bc/circle_medium_200ep_policy.npz --episodes 50 --seed 0')}`")
        elif Path(info.path).name == "evaluate_residual_bc_pareto.py":
            lines.append(f"- Evaluate force-success Pareto: `{command_for_script(info.path, 'artifacts/models/residual_bc/circle_medium_200ep_policy.npz --episodes 50 --seed 0')}`")
        elif Path(info.path).name == "relabel_residual_bc_dataset.py":
            lines.append(f"- Relabel controlled ablation: `{command_for_script(info.path, 'artifacts/datasets/residual_bc/circle_medium_200ep_seed0_residual_bc.npz')}`")

    lines.extend(
        [
            "",
            "## Track B Active Entry Points",
            "",
            "Track B learns residual stiffness by direct rollout-level residual RL.",
            "",
            markdown_table(["Script", "Category", "Confidence", "Evidence", "Description"], render_script_rows(track_b)),
            "",
            "Candidate starting commands:",
            "",
            "These commands identify useful entry points, but each still needs one manual smoke test in the next baseline or simulation-sanity thread before being treated as a validated recipe. The RRL evaluation command intentionally contains a placeholder policy path; the actual saved RRL artifact path and format must be confirmed later.",
        ]
    )
    for info in sort_scripts_for_display(track_b):
        if Path(info.path).name == "train_residual_rrl.py":
            lines.append(f"- Train direct residual RRL/PPO: `{command_for_script(info.path, '--scene circle --bc-policy <policy.npz> --timesteps 200000 --seed 0')}`")
        elif Path(info.path).name == "evaluate_residual_rrl.py":
            lines.append(f"- Evaluate low/high/base/BC/RRL: `{command_for_script(info.path, 'artifacts/models/residual_rrl/<policy>.pt --bc-policy artifacts/models/residual_bc/circle_medium_200ep_policy.npz --episodes 50 --seed 0')}`")

    lines.extend(
        [
            "",
            "## Shared Evaluation And Diagnostic Tools",
            "",
            markdown_table(["Script", "Category", "Confidence", "Evidence", "Description"], render_script_rows(shared)),
            "",
            "Use these tools to diagnose base-controller behavior, contact extraction, residual timing, feature separability, and bad-case traces before changing observations, rewards, datasets, algorithms, or geometries.",
            "",
            "## Legacy Deprecated Experimental Inventory",
            "",
            markdown_table(["Script", "Category", "Confidence", "Evidence", "Description"], render_script_rows(legacy)),
            "",
            "Low-confidence rows are review targets. They are intentionally not forced into active/legacy buckets without stronger evidence.",
            "",
            "## Manual Review Notes / Caveats",
            "",
            "- `Legacy / deprecated / compatibility utility` does not mean safe to delete.",
            "- Fixed-stiffness and learned-stiffness baseline scripts may still be useful for comparison, diagnostics, smoke checks, or historical interpretation even when they are outside Track A and Track B.",
            "- Treat this map as an organization aid. Removal, renaming, or migration decisions require a separate review of references, saved artifacts, and thesis evidence dependencies.",
            "",
            "## Full Script Inventory",
            "",
            markdown_table(["Script", "Category", "Confidence", "Evidence", "Description"], all_script_rows),
            "",
            "## Config And Scene Map",
            "",
            markdown_table(["Geometry", "Config files", "Scene XML files"], geometry_rows),
            "",
            "Config summary:",
            f"- Config files scanned: `{inventory['configs_and_scenes']['configs']['file_count']}`.",
            f"- Scene XML/config files scanned: `{inventory['configs_and_scenes']['scenes']['file_count']}`.",
            "- Geometry progression remains circle -> polygon -> star. Do not extend polygon/star evidence until circle evaluation is stable and interpretable.",
            "",
            "## Artifact Naming Convention",
            "",
            "These names are the future standard for new experiments, not a claim that all historical artifacts already follow them. Historical smoke tests, old evaluation folders, and legacy model outputs may use older names and should be treated as historical context unless explicitly reused.",
            "",
            "- Datasets: `artifacts/datasets/{track}/{geometry}_{setting_id}_{episodes}ep_seed{seed}_{kind}.npz`.",
            "- Models: `artifacts/models/{track}/{geometry}_{setting_id}_{episodes}ep_seed{seed}_policy.npz` for BC-style policies, with an equivalent setting-tagged saved-policy bundle for RRL.",
            "- Evaluations: `artifacts/evaluations/{track}/{geometry}_{setting_id}_{episodes}ep_seed{seed}_{eval_kind}/`.",
            "- Bad-case traces should live inside the matching evaluation run directory and use paired episode ids where possible.",
            "- The generator only summarizes artifact structure and counts; it does not parse large `.npz`, `.csv`, video, or trace files.",
            "",
            "Artifact structure summary:",
            "",
            markdown_table(["Directory", "Immediate files", "Child dirs", "Suffix counts"], artifact_rows),
            "",
            "Large artifact suffixes intentionally not parsed:",
            "",
            ", ".join(f"`{key}`:{value}" for key, value in inventory["artifacts"]["large_artifact_suffixes_not_parsed"].items()) or "- None detected.",
            "",
            "## Report Naming Convention",
            "",
            "- Codebase map: `Notes/thesis/codebase_map_v1.md`.",
            "- Machine-readable inventory: `Notes/thesis/codebase_inventory_v1.json`.",
            "- Simulation sanity: `Notes/thesis/simulation_sanity_report.md`.",
            "- Other thesis reports: `Notes/thesis/{topic}_report.md`.",
            "- Historical plans remain in `Notes/thesis/archive/` when superseded.",
            "",
            "## Current Git Status",
            "",
            git_status_text,
            "",
            "## Immediate Next Gate",
            "",
            "- Complete simulation sanity and force metric decision before new algorithm comparisons.",
            "- Decide whether current MuJoCo contact behavior is stable enough for comparing residual BC and direct residual RRL.",
            "- Decide how to report raw max force, filtered/p95/p99 force, mean max force, and catastrophic counts.",
            "- Continue only after circle evaluation is stable and interpretable under a shared paired evaluation protocol.",
        ]
    )
    return "\n".join(lines) + "\n"


def validate_inventory(inventory: dict[str, Any], markdown: str, repo_root: Path) -> None:
    script_paths = [item["path"] for item in inventory["scripts"]]
    counts = Counter(script_paths)
    duplicate = [path for path, count in counts.items() if count != 1]
    if duplicate:
        raise RuntimeError(f"scripts/**/*.py inventory paths are not unique: {duplicate}")

    discovered = [relpath(path, repo_root) for path in iter_files(repo_root / "scripts", ("*.py",))]
    missing = sorted(set(discovered) - set(script_paths))
    extra = sorted(set(script_paths) - set(discovered))
    if missing or extra:
        raise RuntimeError(f"script inventory mismatch missing={missing} extra={extra}")

    active_missing = [
        f"scripts/{name}"
        for name in ACTIVE_ENTRYPOINTS
        if not (repo_root / "scripts" / name).exists()
    ]
    if active_missing:
        raise RuntimeError(f"active entry-point paths missing: {active_missing}")

    missing_sections = [section for section in REQUIRED_MARKDOWN_SECTIONS if section not in markdown]
    if missing_sections:
        raise RuntimeError(f"required Markdown sections missing: {missing_sections}")

    inventory["validation"] = {
        "scripts_appear_exactly_once": True,
        "script_count": len(script_paths),
        "active_entrypoints_exist": True,
        "required_markdown_sections_exist": True,
        "training_or_evaluation_commands_executed": False,
    }


def build_inventory(repo_root: Path, workspace_root: Path, thesis_root: Path, artifact_depth: int) -> dict[str, Any]:
    scripts = inventory_scripts(repo_root)
    shell_scripts = find_shell_scripts(repo_root)
    inventory = {
        "metadata": {
            "schema_version": "codebase_inventory_v1",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "repo_root": str(repo_root.resolve()),
            "workspace_root": str(workspace_root.resolve()),
            "thesis_root": str(thesis_root.resolve()),
            "dry_safe": True,
            "project_modules_imported": False,
            "training_or_evaluation_commands_executed": False,
        },
        "scripts": [info.__dict__ for info in scripts],
        "shell_scripts": shell_scripts,
        "source_modules": summarize_source_modules(repo_root),
        "configs_and_scenes": summarize_configs_and_scenes(repo_root),
        "artifacts": summarize_artifacts(repo_root, max_depth=artifact_depth),
        "docs": summarize_docs(repo_root, workspace_root, thesis_root),
        "documentation_conflicts": detect_documentation_conflicts(repo_root),
        "git_status": git_status(repo_root),
    }
    return inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a dry-safe thesis codebase map and optional JSON inventory.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Path to stiffness_copilot_mujoco.")
    parser.add_argument("--workspace-root", type=Path, default=None, help="Path to the MasterThesis workspace.")
    parser.add_argument("--thesis-root", type=Path, default=None, help="Path to Notes/thesis.")
    parser.add_argument("--output", type=Path, default=None, help="Markdown output path.")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional JSON inventory output path.")
    parser.add_argument("--artifact-depth", type=int, default=3, help="Maximum artifact directory depth to summarize.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    workspace_root = (args.workspace_root or repo_root.parent).resolve()
    thesis_root = (args.thesis_root or workspace_root / "Notes" / "thesis").resolve()
    output = (args.output or thesis_root / "codebase_map_v1.md").resolve()
    json_output = args.json_output.resolve() if args.json_output else None

    if not (repo_root / "pyproject.toml").exists():
        raise SystemExit(f"repo root does not look like stiffness_copilot_mujoco: {repo_root}")

    inventory = build_inventory(repo_root, workspace_root, thesis_root, args.artifact_depth)
    markdown = render_markdown(inventory)
    validate_inventory(inventory, markdown, repo_root)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")

    if json_output:
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"wrote {output}")
    if json_output:
        print(f"wrote {json_output}")
    print(f"scripts inventoried: {inventory['validation']['script_count']}")


if __name__ == "__main__":
    main()
