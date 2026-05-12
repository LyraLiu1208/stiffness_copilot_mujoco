# Stiffness Copilot MuJoCo

MuJoCo-first codebase for a simplified stiffness-copilot thesis system.

Current scope:

- Phase 0: validate MuJoCo on Mac and Linux.
- Phase 1: build a small peg-in-hole Gymnasium-compatible environment.
- Phase 2: add an operational-space impedance controller.

This repository intentionally starts clean instead of extending the old Isaac/FORGE project.

## Franka Viewer

Scene parameters live in:

```text
configs/scenes/panda_peg_in_hole.yaml
```

After changing scene parameters, the viewer regenerates the XML automatically.

Fetch the Franka/Panda model files from MuJoCo Menagerie if `third_party/mujoco_menagerie` is missing:

```bash
git clone --depth=1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set --skip-checks franka_emika_panda franka_fr3 README.md LICENSE
```

Open the configured scene:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --config configs/scenes/panda_peg_in_hole.yaml
```

The config controls the robot and output XML:

```yaml
scene:
  robot: panda
  output: models/scenes/panda_peg_in_hole.xml
```

If `--config` is omitted, the same default config is used.

The initial peg-in-hole scene uses a cylindrical peg and a primitive approximate round hole made from 16 box wall segments.
By default, the peg is welded to the Panda hand as a simple tool:

```yaml
peg:
  attachment: hand
```

Run the current Jacobian-based approach prototype:

```bash
/opt/anaconda3/bin/python3 scripts/run_approach_demo.py
```

This is a kinematic operational-space position prototype for checking `peg_tip` Jacobian/control plumbing. It is not the final impedance controller.

For a short auto-closing viewer session on macOS, use `mjpython` because MuJoCo's passive viewer requires it:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.franka_viewer --config configs/scenes/panda_peg_in_hole.yaml --duration 5
```

## Open Source References

- MuJoCo: https://github.com/google-deepmind/mujoco
- MuJoCo docs: https://mujoco.readthedocs.io/
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- mjctrl: https://github.com/kevinzakka/mjctrl
- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
