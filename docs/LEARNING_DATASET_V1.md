# Learning Dataset v1

This is the minimal offline supervised dataset format for the simplified Stiffness Copilot pipeline. It is intentionally small and does not include privileged contact labels, phase labels, jamming labels, slip labels, or SPD stiffness modeling.

## File Format

Datasets are compressed NPZ files:

```text
artifacts/datasets/learning_v1/<name>.npz
```

Required arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `state` | `[N, 54]` | Panda arm state plus peg/hole task state |
| `action` | `[N, 26]` | pose reference command plus commanded arm torque |
| `contact_state` | `[N, 11]` | frame-consistent world-frame contact state |
| `reward_proxy` | `[N]` | simple progress-minus-force scalar |
| `timestamp` | `[N]` | MuJoCo time |
| `episode_id` | `[N]` | integer episode id |
| `stiffness_target` | `[N, 3]` | current translational stiffness target `[kx, ky, kz]` |
| `metadata` | scalar string | JSON metadata |

## Contact State

`contact_state` contains:

```text
in_contact
normal_force
tangential_force
contact_point_world[3]
contact_normal_world[3]
penetration_depth
contact_velocity
```

The extraction function is:

```python
extract_contact_state(sim) -> ContactState
```

implemented in:

```text
src/stiffness_copilot_mujoco/contact/state.py
```

## Commands

Collect the default 100-episode dataset:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_learning_dataset_v1.py \
  --output artifacts/datasets/learning_v1/learning_v1_100ep.npz \
  --episodes 100
```

Validate the dataset:

```bash
/opt/anaconda3/bin/python3 scripts/check_learning_dataset_v1.py artifacts/datasets/learning_v1/learning_v1_100ep.npz
```

Inspect dataset statistics:

```bash
/opt/anaconda3/bin/python3 scripts/inspect_learning_dataset_v1.py artifacts/datasets/learning_v1/learning_v1_100ep.npz
```

Train the minimal supervised baseline:

```bash
/opt/anaconda3/bin/python3 scripts/train_supervised_baseline.py \
  artifacts/datasets/learning_v1/learning_v1_100ep.npz \
  --output artifacts/models/supervised_baseline/supervised_baseline_v1_100ep.npz
```

Run a quick end-to-end pipeline check:

```bash
bash scripts/check_learning_pipeline.sh
```

Run the full active pipeline check:

```bash
bash scripts/check_current_pipeline.sh
```

## Current Scope

The baseline target is diagonal translational stiffness `[kx, ky, kz]`. This is a temporary v0 target. The planned later target is translational `K_3x3` SPD with an SPD-safe parameterization.

The current supervised task predicts the fixed gain profile used during rollout from `state/action/contact_state/reward_proxy`. This is a pipeline sanity task, not the final policy objective.

Training uses an episode-level train/validation split so adjacent timesteps from the same rollout do not leak across the split.
