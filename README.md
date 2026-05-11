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

After changing scene parameters, regenerate the XML:

```bash
/opt/anaconda3/bin/python3 scripts/render_scene_xml.py
```

Fetch the Franka/Panda model files from MuJoCo Menagerie if `third_party/mujoco_menagerie` is missing:

```bash
git clone --depth=1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set --skip-checks franka_emika_panda franka_fr3 README.md LICENSE
```

Open the Panda viewer:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --robot panda
```

Open the Panda peg-in-hole scene:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --scene models/scenes/panda_peg_in_hole.xml
```

Regenerate from YAML and open the scene in one command:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --config configs/scenes/panda_peg_in_hole.yaml --scene models/scenes/panda_peg_in_hole.xml
```

The initial peg-in-hole scene uses a cylindrical peg and a primitive approximate round hole made from 16 box wall segments.

Open the FR3 viewer:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --robot fr3
```

For a short auto-closing viewer session on macOS, use `mjpython` because MuJoCo's passive viewer requires it:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.franka_viewer --robot panda --duration 5
```

## Open Source References

- MuJoCo: https://github.com/google-deepmind/mujoco
- MuJoCo docs: https://mujoco.readthedocs.io/
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- mjctrl: https://github.com/kevinzakka/mjctrl
- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
