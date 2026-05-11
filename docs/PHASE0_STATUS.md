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
- tests pass with `/opt/anaconda3/bin/python3 -m pytest tests`.

Important local Python detail:

- `/opt/anaconda3/bin/python3` has `mujoco`, `numpy`, and `pytest`.
- `/opt/homebrew/bin/python3` currently does not have `mujoco` or `pytest`.

## Linux Machine

SSH host:

```text
thesis-linux
```

Read-only check result:

- host reachable as `calculator-PC`.
- `/home/calculator/miniconda3-clean3` exists.
- `/home/calculator/miniconda3-clean3/bin/python` is Python `3.11.4`.
- clean3 currently does not have `mujoco`.
- system `python3` currently does not have `mujoco`, `numpy`, or `gymnasium`.

Current Linux status:

- machine reachable.
- Phase 0 Python dependencies still need to be installed before running MuJoCo smoke tests.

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

