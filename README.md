# Stiffness Copilot MuJoCo

MuJoCo-first Stiffness Copilot codebase for Panda peg-in-hole. The active Track A
path is residual behavior cloning over a strong task-space impedance controller.
Residual RL code is retained for the separate Track B path.

## Scope

- Single Franka Panda with hand-attached peg.
- MuJoCo simulation only.
- Peg-in-hole only.
- No direct torque policy.
- Future policy output is stiffness / impedance, not joint torque.
- Current final stiffness target is translational `K_3x3` SPD; diagonal `[kx, ky, kz]` may be used only as a temporary v0 label.

## Robustness Settings

Each geometry has one explicit default robustness setting. The old global
`easy` / `medium` / `hard` / `frontier` ladder is no longer part of the active
API.

- `circle_calibrated_v1`: XY radius `0.0030 m`, yaw `1.5 deg`, trajectory
  noise `0.0010 m`, clearance delta `[-0.0008, 0.0003] m`, friction scale
  `[0.45, 1.70]`, and peg tilt `1.5 deg`.
- `polygon_uncalibrated_v1` and `star_uncalibrated_v1`: controller-search
  scenarios. `track_a_c600` is the current best observed controller; the first
  scene-aware search pass uses the circle-pipeline disturbance model and only
  changes geometry by scene.

New datasets and evaluations record `setting_id` and the complete
`robustness_preset`. Historical artifacts keep their original names and
metadata.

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

## Track A Quick Start

The current image-only Track A mainline is split into four stages so that
collection stays reusable when label or screening logic changes:

1. raw collection
2. standalone label build
3. frozen DINOv3 training
4. paired screening raw export + analysis

Current active scene set:

- `circle`
- `polygon_circle_logic_v1`
- `star_circle_logic_v1`

Current artifact layout:

```text
artifacts/v2_complete/<scene>/
  raw_collection.npz
  eligible_residual_bc.npz
  episodes.csv
  collection_metadata.json
  label_metadata.json
  frozen_train_val_split.json
  paired_screening_raw/
```

For the current command templates and the exact `dataset_path` provenance rule,
see [`notes/thesis/track_a_current_pipeline_status.md`](notes/thesis/track_a_current_pipeline_status.md).

Minimal stage commands:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/collect_randomized_open_loop_residual_bc_dataset.py \
  --scenario circle \
  --episodes 80 \
  --seed 2000 \
  --output-root artifacts/v2_complete \
  --renderer-mode native \
  --build-labels

PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/build_eligible_residual_bc_dataset.py \
  artifacts/v2_complete/circle/raw_collection.npz \
  --output artifacts/v2_complete/circle/eligible_residual_bc.npz

PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/train_frozen_dinov3_residual_bc.py \
  --dataset <exact_dataset_path_from_frozen_train_val_split.json> \
  --split-file artifacts/v2_complete/circle/frozen_train_val_split.json \
  --controller-id track_a_c600 \
  --controllers-yaml configs/track_a_controllers.yaml \
  --output artifacts/v2_complete/circle/model/circle_policy.npz \
  --train-seed 0

PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/run_track_a_paired_screening_raw.py \
  --episode-specs artifacts/v2_complete/circle/episode_specs.jsonl \
  --collection-episodes-csv artifacts/v2_complete/circle/episodes.csv \
  --policy artifacts/v2_complete/circle/model/circle_policy.npz \
  --controllers-yaml configs/track_a_controllers.yaml \
  --scenarios-yaml configs/track_a_scenarios.yaml \
  --scenario circle \
  --output-root artifacts/v2_complete/circle/paired_screening_raw \
  --episodes 20 \
  --paired-seed 9400 \
  --renderer-mode native
```

Use the same commands for the other two scenes by changing only `--scenario`
and the scene-specific paths under `artifacts/v2_complete/<scene>/`.

Paired screening analysis:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/analyze_paired_screening.py \
  --raw-root artifacts/v2_complete/circle/paired_screening_raw/<run_id>
```

Legacy coupled pipeline and the older residual BC / residual RL commands are
kept only for provenance under `scripts/archive/`. Do not use them as the
current Track A mainline.

Scene-aware controller search:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/sweep_track_a_fixed_controllers_by_scene.py \
  --scenario polygon \
  --scenarios-yaml configs/track_a_scenarios.yaml \
  --controllers-yaml configs/track_a_controllers.yaml \
  --controller-ids track_a_c600 track_a_c700 \
  --episodes 2 \
  --seed 10101 \
  --output-root artifacts/track_a_fixed_controller_search
```

Controller sweep and controller-consistent pipeline:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/sweep_track_a_fixed_controllers.py \
  --controllers-yaml configs/track_a_controllers.yaml \
  --episode-specs <controller-consistent-collection>/episode_specs.jsonl \
  --collection-episodes-csv <controller-consistent-collection>/episodes.csv \
  --episodes 20 --confirmation-episodes 50 --renderer-mode native --seed 9400 \
  --output-root artifacts/evaluations/track_a_controller_sweep

PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/run_track_a_controller_consistent_pipeline.py \
  --controller-id track_a_c600 \
  --controllers-yaml configs/track_a_controllers.yaml \
  --output-root artifacts/track_a_controller_consistent
```

Legacy residual BC / residual RL commands are archived under `scripts/archive/` and are not part of the current Track A vision mainline.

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
