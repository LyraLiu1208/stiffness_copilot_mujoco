# Stiffness Copilot MuJoCo

MuJoCo-first codebase for a simplified stiffness-copilot thesis system.

Current scope:

- Phase 0: validate MuJoCo on Mac and Linux.
- Phase 1: build a small peg-in-hole Gymnasium-compatible environment.
- Phase 2: add an operational-space impedance controller.

This repository intentionally starts clean instead of extending the old Isaac/FORGE project.

## Phase 0 Smoke Test

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m stiffness_copilot_mujoco.smoke
```

Expected result:

- MuJoCo imports successfully.
- The minimal scene loads.
- Simulation steps advance without instability.

On the current MacBook, `/opt/anaconda3/bin/python3` already has `mujoco`, `numpy`, and `pytest`.
If the default `python3` points to Homebrew Python and cannot import `mujoco`, use:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.smoke
```

## Franka Model Smoke Test

Fetch the Franka/Panda model files from MuJoCo Menagerie:

```bash
bash scripts/fetch_menagerie.sh
```

Then run:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_smoke --robot panda
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_smoke --robot fr3
```

The repository keeps `third_party/mujoco_menagerie/` out of git; rerun `scripts/fetch_menagerie.sh` on Linux after cloning.

## Joint-Control Smoke Test

Run a small arm joint-position command:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.joint_control_smoke --robot panda
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.joint_control_smoke --robot fr3
```

## Viewer Smoke Test

Open the MuJoCo viewer on Mac:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot panda
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot fr3
```

For a short auto-closing viewer session on macOS, use `mjpython` because MuJoCo's passive viewer requires it:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.viewer_smoke --robot panda --duration 5
```

## Open Source References

- MuJoCo: https://github.com/google-deepmind/mujoco
- MuJoCo docs: https://mujoco.readthedocs.io/
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- mjctrl: https://github.com/kevinzakka/mjctrl
- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
