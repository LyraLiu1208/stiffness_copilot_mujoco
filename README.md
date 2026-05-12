# Stiffness Copilot MuJoCo

MuJoCo-first codebase for a simplified stiffness-copilot thesis system.

Current scope:

- Phase 0: validate MuJoCo on Mac and Linux.
- Phase 1: build a small peg-in-hole Gymnasium-compatible environment.
- Phase 2 / 2.5: add a task-space pose controller.
- Phase 4: add a parallel fixed task-space impedance prototype.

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
  initial_keyframe: home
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

This is a 6D differential IK pose prototype for checking `peg_tip` translational Jacobian,
rotational Jacobian, orientation error, and pose-level control. It is not the final impedance controller.

Validate the kinematic pose controller in free space:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_pose_controller_free_space.py
```

Run the staged scripted insertion baseline:

```bash
/opt/anaconda3/bin/python3 scripts/run_scripted_insertion.py
```

The scripted baseline uses four phases:

```text
approach -> align -> descend -> insert
```

Each phase prints lateral error, insertion depth, peg-axis alignment, orientation error, and
peg contact metrics. The insert phase uses a slower task-space Jacobian update limit than
free-space motion. The default controller remains task-space centered:

```text
task-space pose target -> differential IK update -> Panda position actuator command
```

The scripted insertion command exits normally after printing diagnostic outcome flags. Use
`--strict` when you want nonzero exit status for failed success criteria.

On macOS, open the same FSM in the MuJoCo viewer with:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/run_scripted_insertion.py --viewer
```

View one sampled Phase 3 scenario episode with the same scenario config used by the data collector:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_scripted_episode.py --scenario nominal_initial_noise --seed 0
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_scripted_episode.py --scenario moderate_initial_noise --seed 100000
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_scripted_episode.py --scenario wide_initial_noise --seed 200000
```

Frame conventions are documented in:

```text
docs/FRAME_CONVENTIONS.md
```

The Phase 3 MDP / dataset contract is documented in:

```text
docs/MDP_SPEC.md
docs/DATA_SCHEMA.md
```

The Phase 3 review dataset and handoff status are summarized in:

```text
docs/PHASE3_STATUS.md
```

Collect a small scripted dataset across the fixed scenario distribution:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_scripted_data.py --episodes-per-scenario 5 --seed 0
```

This writes NPZ trajectories and `summary.jsonl` under:

```text
artifacts/scripted_runs/<run_id>/
```

Summarize contact regime statistics for a collected run:

```bash
/opt/anaconda3/bin/python3 scripts/analyze_scripted_run.py artifacts/scripted_runs/<run_id>
```

Validate the saved dataset schema:

```bash
/opt/anaconda3/bin/python3 scripts/check_dataset_schema.py artifacts/scripted_runs/<run_id>
```

Plot representative depth/lateral/force curves:

```bash
/opt/anaconda3/bin/python3 scripts/plot_scripted_run.py artifacts/scripted_runs/<run_id>
```

Run the final one-command Phase 3 check:

```bash
bash scripts/check_phase3.sh
```

Run the fixed task-space impedance prototype in the separate torque-actuator scene:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_free_space.py
```

Run one scripted FSM episode with the fixed impedance controller:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_episode.py --scenario nominal_initial_noise --seed 0
```

Phase 4 status and actuator details are documented in:

```text
docs/PHASE4_STATUS.md
```

Run the one-command controller check:

```bash
bash scripts/check_controllers.sh
```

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
