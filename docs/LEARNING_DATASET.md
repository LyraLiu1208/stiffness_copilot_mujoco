# Learning Dataset

This is the active non-vision Stiffness Copilot dataset format. It records privileged peg-hole task state, world-frame peg-hole contact force, and full normalized SPD stiffness labels.

## File Format

Datasets are compressed NPZ files:

```text
artifacts/datasets/learning/<name>.npz
```

Required arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `state` | `[N, 54]` | Existing Panda arm state plus peg/hole rollout observation |
| `action` | `[N, 26]` | Pose reference command plus commanded arm torque |
| `contact_state` | `[N, 11]` | Frame-consistent world-frame contact summary |
| `reward_proxy` | `[N]` | Simple progress-minus-force scalar |
| `timestamp` | `[N]` | MuJoCo time |
| `episode_id` | `[N]` | Integer episode id |
| `task_state` | `[N, 8]` | Privileged peg-hole relative state used for non-vision policy and label neighborhoods |
| `hole_clearance_delta` | `[N]` | Per-sample radial hole-size delta applied to both star inner and outer radii |
| `contact_force_world` | `[N, 3]` | Net peg-hole contact force in world frame |
| `stiffness_matrix_target` | `[N, 3, 3]` | Normalized translational SPD robot stiffness target |
| `stiffness_cholesky_target` | `[N, 6]` | Cholesky/log-diagonal parameterization of the stiffness target |
| `metadata` | scalar string | JSON metadata |

## Task State

`task_state` is:

```text
peg_tip_x_relative_to_hole
peg_tip_y_relative_to_hole
peg_tip_z_relative_to_hole
peg_axis_tilt_error_x
peg_axis_tilt_error_y
peg_yaw_world
insertion_depth
hole_clearance_delta
```

The active hole frame is currently aligned with the world frame, so relative position is represented in world axes.

## Commands

Collect a smoke-test dataset:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_learning_dataset.py \
  --output /tmp/learning_smoke.npz \
  --episodes 1 \
  --sample-stride 5 \
  --approach-steps 5 \
  --descend-steps 5 \
  --insert-steps 5 \
  --hold-steps 5 \
  --label-neighbors 4
```

Collect a normal dataset:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_learning_dataset.py \
  --output artifacts/datasets/learning/learning_100ep.npz \
  --episodes 100
```

By default, dataset collection uses a contact-rich randomized insertion offset:

```text
offset_radius ~ Uniform(0.001, 0.006) m
yaw_error ~ Uniform(-3, 3) deg
search_radius ~ Uniform(0, 0.0015) m
hole_clearance_delta ~ Uniform(0, 0) m unless overridden
```

This keeps the Stiffness Copilot label method unchanged while making the simulated demonstrations more informative for peg-in-hole contact.

Validate a dataset:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/check_learning_dataset.py \
  artifacts/datasets/learning/learning_100ep.npz
```

## Current Limitations

- Labels are generated in the world/task frame, not the wrist-camera frame.
- The policy is expected to be state-conditioned first.
- Vision, DINO/DINOv3, and camera-frame labels remain later extensions.
