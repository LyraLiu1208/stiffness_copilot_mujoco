# Non-Vision Stiffness Copilot Plan

> Historical design note. The active Track A implementation has since moved
> from direct full-SPD prediction to a shared-lateral residual policy. For the
> current paper-alignment status and the item-by-item correction order, see
> `Notes/thesis/stiffness_copilot_method_alignment_audit.md`.

This project follows the Stiffness Copilot method, but the first implementation target is a non-vision peg-in-hole system. The goal is to reproduce the stiffness inference, complementary robot stiffness construction, supervised stiffness policy, and deployment loop before adding wrist-camera perception.

## Scope

- Task: Panda peg-in-hole in MuJoCo.
- Geometry: hexagonal hole fixture to provide richer contact directions than a near-circular wall.
- Setting: simulation only.
- Observation for the first learned policy: privileged peg-hole task state, not RGB image.
- Policy output: normalized translational `K_3x3` SPD stiffness.
- Controller: torque-level operational-space impedance control.
- Out of scope for the first pass: sim-to-real transfer, DINO/DINOv3, wrist-camera domain randomization, and end-to-end torque/RL policies.

## Why Non-Vision First

The core of Stiffness Copilot is not the image encoder. The core is:

```text
task state s + contact force f
  -> infer environment stiffness Ke(s)
  -> construct complementary robot stiffness Kr(s)
  -> learn a policy that predicts normalized Kr
  -> deploy Kr inside an impedance controller
```

The wrist camera is a later observation modality that learns to imitate the stiffness labels. Starting from privileged state isolates the stiffness-learning problem from visual perception and gives a faster path to debugging the impedance loop.

## Peg-In-Hole Task State

The local environment state `s` is used only for offline stiffness-label generation and for the first non-vision policy input. It should describe the peg relative to the hole, not the contact force itself.

Initial recommended state:

```text
s = [
  peg_tip_x_in_hole_frame,
  peg_tip_y_in_hole_frame,
  peg_tip_z_in_hole_frame,
  peg_axis_tilt_x,
  peg_axis_tilt_y,
  yaw_error,
  insertion_depth
]
```

If orientation extraction becomes noisy, the first implementation may start with:

```text
s = [
  lateral_x,
  lateral_y,
  z_relative,
  insertion_depth
]
```

## Label Generation

For each dataset sample, record:

```text
task_state_s
contact_force_world
camera_orientation_world_to_camera_or_identity
```

The non-vision path may use identity camera orientation because labels and policy inputs can stay in a task/world-aligned frame. A later vision path should rotate labels into the wrist-camera frame.

Offline label construction:

1. Normalize every dimension of `s` over the dataset.
2. For each sample, find `k` nearest neighbors in normalized state space.
3. Aggregate neighboring contact forces by force direction sectors on the unit sphere.
4. For each non-empty sector, form `f_i f_i^T + eps I` using a representative force direction and high-percentile magnitude.
5. Combine sector matrices with a log-Euclidean mean.
6. Interpret the result as environment stiffness `Ke(s)`.
7. Compute complementary robot stiffness by eigendecomposition:

```text
Ke = Qe Lambda_e Qe^T
kappa_j = 1 / (lambda_j + eps)
```

8. Normalize `kappa_j` over dataset percentiles to `[0, 1]`.
9. Reconstruct normalized robot stiffness:

```text
Ktilde_r = Qe diag(kappa_tilde) Qe^T
```

10. Store both `Ktilde_r` and a 6-parameter Cholesky target.

## Dataset

The active dataset format contains:

```text
task_state              [N, S]
contact_force_world     [N, 3]
stiffness_matrix_target [N, 3, 3]
stiffness_cholesky      [N, 6]
```

## Policy

First policy:

```text
task_state_s -> MLP -> 6 Cholesky parameters -> normalized K_3x3 SPD
```

The Cholesky factor is:

```text
L = [
  exp(a1), 0,       0
  l21,     exp(a2), 0
  l31,     l32,     exp(a3)
]
K = L L^T
```

Before deployment, the predicted matrix should be symmetrized and spectrally projected/clamped so its eigenvalues remain in `[0, 1]`.

## Deployment

At runtime:

```text
task_state_s
  -> policy
  -> normalized Ktilde
  -> eigenvalue scaling to [k_min, k_max] N/m
  -> SPD log-domain smoothing
  -> task-space impedance controller
```

The controller must support full translational `K_3x3`, not only diagonal `[kx, ky, kz]`.

## Later Vision Extension

After the non-vision stiffness loop works, add a MuJoCo wrist camera and train:

```text
RGB wrist image -> frozen vision backbone -> MLP -> 6 Cholesky parameters
```

At that point, labels should be expressed in the wrist-camera frame using the camera orientation recorded during data collection. A frozen DINO-family backbone is an implementation choice for this later phase, not a dependency for the first non-vision system.

## Milestones

1. Add dataset schema for task state, contact force, full SPD stiffness target, and Cholesky target. Done.
2. Implement peg-hole task-state extraction.
3. Implement environment stiffness inference from local contact-force neighborhoods.
4. Implement complementary robot stiffness label generation.
5. Train a state-conditioned supervised stiffness policy.
6. Extend the impedance controller to accept full translational `K_3x3`. Done.
7. Evaluate learned stiffness against fixed low/high baselines.
8. Add optional wrist-camera rendering and image-conditioned policy.
