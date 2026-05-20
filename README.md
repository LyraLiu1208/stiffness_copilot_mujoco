# Stiffness Copilot MuJoCo

MuJoCo-first simplified Stiffness Copilot codebase for Panda peg-in-hole. The current active path is torque-level task-space impedance control and stiffness-label data preparation. Old Phase 2/3 scripted-position-control tooling has been removed from the active workspace; those results remain in git history.

## Scope

- Single Franka Panda with hand-attached peg.
- MuJoCo simulation only.
- Peg-in-hole only.
- No end-to-end PPO.
- No direct torque policy.
- Future policy output is stiffness / impedance, not joint torque.
- Current final stiffness target is translational `K_3x3` SPD; diagonal `[kx, ky, kz]` may be used only as a temporary v0 label.

## Setup

Fetch MuJoCo Menagerie Panda files if missing:

```bash
git clone --depth=1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set --skip-checks franka_emika_panda franka_fr3 README.md LICENSE
```

Open the current torque scene:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 -m stiffness_copilot_mujoco.franka_viewer --config configs/scenes/panda_peg_in_hole_torque.yaml
```

On macOS, use `mjpython` for the passive viewer:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython -m stiffness_copilot_mujoco.franka_viewer --config configs/scenes/panda_peg_in_hole_torque.yaml --duration 5
```

## Active Commands

Free-space fixed-impedance smoke test:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_free_space.py
```

Deterministic contact validation:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_contact_validation.py
```

Lateral offset sweep:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_contact_validation.py \
  --run-id phase4_offset_sweep \
  --offset-sweep 0.000 0.004 0.008 0.010 0.012 0.014 0.016
```

Analyze and plot a saved validation run:

```bash
/opt/anaconda3/bin/python3 scripts/analyze_phase4_validation.py artifacts/phase4_validation/<run_id>
/opt/anaconda3/bin/python3 scripts/plot_phase4_validation.py artifacts/phase4_validation/<run_id>
```

Fixed-impedance gain sensitivity validation:

```bash
/opt/anaconda3/bin/python3 scripts/run_phase4_gain_sweep.py \
  --run-prefix phase4_gain_sweep \
  --offset-sweep 0.012 0.014 0.016
```

One-command Phase 4 smoke check:

```bash
bash scripts/check_phase4_contact_validation.sh
```

Collect a 100-episode learning dataset:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_learning_dataset.py \
  --output artifacts/datasets/learning/learning_100ep.npz \
  --episodes 100
```

Validate and train the minimal supervised baseline:

```bash
/opt/anaconda3/bin/python3 scripts/check_learning_dataset.py artifacts/datasets/learning/learning_100ep.npz
/opt/anaconda3/bin/python3 scripts/inspect_learning_dataset.py artifacts/datasets/learning/learning_100ep.npz
/opt/anaconda3/bin/python3 scripts/train_supervised_baseline.py \
  artifacts/datasets/learning/learning_100ep.npz \
  --output artifacts/models/supervised_baseline/supervised_baseline_100ep.npz
```

Quick learning-pipeline smoke check:

```bash
bash scripts/check_learning_pipeline.sh
```

Full current-pipeline smoke check:

```bash
bash scripts/check_current_pipeline.sh
```

## Active Files

- `configs/scenes/panda_peg_in_hole_torque.yaml`: active Panda peg-in-hole torque scene.
- `configs/controllers/fixed_impedance.yaml`: fixed impedance gain profiles.
- `src/stiffness_copilot_mujoco/controllers/impedance.py`: torque-level OSC / Cartesian impedance controller.
- `src/stiffness_copilot_mujoco/trajectory_schema.py`: shared observation/reference/info field definitions.
- `src/stiffness_copilot_mujoco/rollout_observation.py`: rollout observation collection.
- `src/stiffness_copilot_mujoco/contact/state.py`: world-frame contact extraction.
- `src/stiffness_copilot_mujoco/learning/dataset_schema.py`: active learning dataset schema.
- `src/stiffness_copilot_mujoco/learning/dataset_collection.py`: non-vision Stiffness Copilot dataset collection.
- `src/stiffness_copilot_mujoco/learning/stiffness_labels.py`: SPD stiffness label construction.
- `src/stiffness_copilot_mujoco/learning/supervised_baseline.py`: state-conditioned stiffness baseline.

## Documentation

- `docs/FRAME_CONVENTIONS.md`
- `docs/PHASE4_STATUS.md`
- `docs/PHASE4_VALIDATION_SCHEMA.md`
- `docs/LEARNING_DATASET.md`
- `docs/NON_VISION_STIFFNESS_COPILOT_PLAN.md`

## Open Source References

- MuJoCo: https://github.com/google-deepmind/mujoco
- MuJoCo docs: https://mujoco.readthedocs.io/
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie
- mjctrl: https://github.com/kevinzakka/mjctrl
