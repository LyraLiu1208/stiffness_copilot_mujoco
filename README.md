# Stiffness Copilot MuJoCo

MuJoCo-first codebase for a simplified stiffness-copilot thesis system.

Current scope:

- Phase 0: validate MuJoCo on Mac and Linux.
- Phase 1: build a small peg-in-hole Gymnasium-compatible environment.
- Phase 2: add an operational-space impedance controller.

This repository intentionally starts clean instead of extending the old Isaac/FORGE project.

## Setup

Fetch the Franka/Panda model files from MuJoCo Menagerie:

```bash
bash scripts/fetch_menagerie.sh
```

The repository keeps `third_party/mujoco_menagerie/` out of git; rerun the fetch script after cloning on a new machine.

## Useful Mac Commands

On the current MacBook, `/opt/anaconda3/bin/python3` has the pinned MuJoCo dependency.

Open the Panda viewer:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot panda
```

Open the FR3 viewer:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.viewer_smoke --robot fr3
```

Run a small Panda arm joint command:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.joint_control_smoke --robot panda
```

Run all Phase 0 non-GUI checks:

```bash
PYTHON_BIN=/opt/anaconda3/bin/python3 bash scripts/check_phase0.sh
```

For a short auto-closing viewer session on macOS, use `mjpython` because MuJoCo's passive viewer requires it:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.viewer_smoke --robot panda --duration 5
```

## Available Utility Modules

Minimal scene load/step:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.smoke
```

Franka load/step:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_smoke --robot panda
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_smoke --robot fr3
```

## Open Source References

- MuJoCo: https://github.com/google-deepmind/mujoco
- MuJoCo docs: https://mujoco.readthedocs.io/
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- mjctrl: https://github.com/kevinzakka/mjctrl
- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
