# Phase 4 Status: Fixed Task-Space Impedance Prototype

Phase 4 starts a parallel torque-level control path for fixed task-space impedance. The controller is aligned with the `mjctrl` operational-space control structure while Phase 3 uses the same simplified scripted FSM and dataset schema with the newer kinematic pose controller.

This phase is not RL, not variable stiffness learning, and not a success-rate benchmark.

## Actuator Model

The Menagerie Panda scene used by Phase 3 exposes the seven arm actuators as affine `general` position servos. Their controls are joint position targets, so they are not appropriate for a direct task-space wrench to joint-torque controller.

Phase 4 therefore adds a separate torque scene config:

```text
configs/scenes/panda_peg_in_hole_torque.yaml
```

The scene renderer converts only the seven Panda arm actuators to MuJoCo `motor` actuators with torque control ranges. The gripper actuator remains unchanged. The original Phase 3 position-actuator scene is left intact:

```text
configs/scenes/panda_peg_in_hole.yaml
```

## Controller

The fixed impedance prototype is adapted from `kevinzakka/mjctrl` `opspace.py`:

```text
desired peg_tip pose
-> fixed task-space stiffness/damping
-> task-space inertia Mx = (J M^-1 J^T)^-1
-> task torque J^T Mx (Kp * twist_error - Kd * xdot)
-> nullspace posture torque
-> qfrc_bias compensation
-> MuJoCo torque motor ctrl
```

Implementation:

```text
src/stiffness_copilot_mujoco/opspace_impedance.py
```

This is a torque-level OSC / Cartesian impedance prototype. It is intentionally separate from the kinematic pose controller used for scripted data generation.

The kinematic pose controller lives in:

```text
src/stiffness_copilot_mujoco/opspace_position.py
```

Its parameters live in:

```text
configs/controllers/kinematic_pose.yaml
```

The staged Phase 2/3 FSM uses this controller by default:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_scripted_insertion.py
```

Use the one-command controller check before building new controller work on top:

```bash
bash scripts/check_controllers.sh
```

Open-source attribution is recorded in:

```text
THIRD_PARTY_NOTICES.md
```

## Smoke Tests

Free-space tracking:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_free_space.py
```

Single scripted FSM episode with fixed impedance:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_episode.py \
  --scenario nominal_initial_noise \
  --seed 0
```

The FSM is the same high-level sequence:

```text
approach -> align -> descend -> insert
```

The metrics printed are aligned with Phase 3 diagnostics: insertion depth, lateral error, axis alignment, orientation error, contact flags, normal force proxy, and commanded torque.

## Current Validation Notes

Free-space tracking should be stable in the torque scene. One nominal episode may complete insertion without contact for seed 0 because the sampled reference is nearly centered. A wide-noise episode can remain in align if the sampled lateral offset exceeds the current alignment threshold.

These are acceptable Phase 4 prototype outcomes. The next step is not to tune for success, but to characterize when fixed impedance enters contact-rich regimes and whether contact forces remain interpretable and stable.
