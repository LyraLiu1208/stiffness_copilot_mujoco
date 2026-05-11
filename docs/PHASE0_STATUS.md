# Phase 0 Status

Date: 2026-05-11

## MacBook Air

Validated with:

```bash
PYTHON_BIN=/opt/anaconda3/bin/python3 bash scripts/check_phase0.sh
```

Results:

- minimal MuJoCo scene loads and steps.
- MuJoCo version: `3.4.0`.
- MuJoCo Menagerie sparse checkout is available locally at `third_party/mujoco_menagerie`.
- `franka_emika_panda/scene.xml` loads and steps.
- `franka_fr3/scene.xml` loads and steps.
- Panda responds to a small arm joint-position command.
- FR3 responds to a small arm joint-position command.
- tests pass with `/opt/anaconda3/bin/python3 -m pytest tests`.

Important local Python detail:

- `/opt/anaconda3/bin/python3` has `mujoco`, `numpy`, and `pytest`.
- `/opt/homebrew/bin/python3` currently does not have `mujoco` or `pytest`.

## Linux Machine

SSH host:

```text
thesis-linux
```

Validated working copy:

```text
/home/calculator/stiffness_copilot_mujoco
```

Git remote on Mac:

```text
linux = thesis-linux:/home/calculator/git/stiffness_copilot_mujoco.git
```

Initial read-only check result:

- host reachable as `calculator-PC`.
- `/home/calculator/miniconda3-clean3` exists.
- `/home/calculator/miniconda3-clean3/bin/python` is Python `3.11.4`.

Configured Linux environment:

- `.venv` created from `/home/calculator/miniconda3-clean3/bin/python`.
- package installed with `pip install -e .[dev]`.
- Menagerie sparse checkout fetched with `scripts/fetch_menagerie.sh`.
- tests pass with `.venv/bin/python -m pytest tests`.
- `PYTHON_BIN=.venv/bin/python bash scripts/check_phase0.sh` passes.

Validated Linux smoke tests:

- minimal MuJoCo scene loads and steps.
- `franka_emika_panda/scene.xml` loads and steps.
- `franka_fr3/scene.xml` loads and steps.

Mac-only viewer check:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot panda
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot fr3
```

Use `mjpython` with `--duration 5` for an auto-closing viewer session on macOS:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.viewer_smoke --robot panda --duration 5
```

Version note:

- Mac currently uses MuJoCo `3.4.0`.
- Project dependency is pinned to MuJoCo `3.4.0` for cross-machine reproducibility.

## Menagerie

The repository does not commit Menagerie files. Fetch on each machine with:

```bash
bash scripts/fetch_menagerie.sh
```

Current sparse checkout target:

- `franka_emika_panda`
- `franka_fr3`

Current local Menagerie revision:

```text
a09bd16
```
