# Phase 4 Status: Fixed Task-Space Impedance Validation

Phase 4 is the current active controller foundation for the simplified Stiffness Copilot system. It uses a torque-level task-space impedance / OSC controller in a MuJoCo Panda peg-in-hole scene.

This phase is not RL, not variable stiffness learning, and not a success-rate benchmark.

## Active Controller Path

```text
desired peg_tip pose
-> fixed task-space stiffness/damping
-> task-space inertia Mx = (J M^-1 J^T)^-1
-> task torque J^T Mx (Kp * twist_error - Kd * xdot)
-> nullspace posture torque
-> qfrc_bias compensation
-> MuJoCo torque motor ctrl
```

Active files:

```text
configs/scenes/panda_peg_in_hole_torque.yaml
configs/controllers/fixed_impedance.yaml
src/stiffness_copilot_mujoco/opspace_impedance.py
src/stiffness_copilot_mujoco/phase4_schema.py
src/stiffness_copilot_mujoco/trajectory_schema.py
src/stiffness_copilot_mujoco/rollout_observation.py
```

The controller structure is adapted from `kevinzakka/mjctrl` `opspace.py`. Attribution is recorded in `THIRD_PARTY_NOTICES.md`.

## Gain Profiles

The nominal profile matches the original fixed Phase 4 gains:

```text
position_stiffness = [100, 100, 100]
orientation_stiffness = [50, 50, 50]
damping_ratio = 1.0
```

The `soft`, `nominal`, and `stiff` profiles are validation gains. They test contact sensitivity; they are not tuned for insertion success.

## Commands

Free-space tracking:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_free_space.py
```

Deterministic contact validation:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_contact_validation.py
```

Analyze and plot:

```bash
/opt/anaconda3/bin/python3 scripts/analyze_phase4_validation.py artifacts/phase4_validation/<run_id>
/opt/anaconda3/bin/python3 scripts/plot_phase4_validation.py artifacts/phase4_validation/<run_id>
```

Gain sensitivity:

```bash
/opt/anaconda3/bin/python3 scripts/run_phase4_gain_sweep.py \
  --run-prefix phase4_gain_sweep_v1 \
  --offset-sweep 0.012 0.014 0.016
```

Smoke check:

```bash
bash scripts/check_phase4_contact_validation.sh
```

## Validation Results

Offset sweep:

```text
artifacts/phase4_validation/phase4_offset_sweep_v1
```

| Offset | Contact | Jam proxy | Final depth | Final lateral | Max normal force | Max torque |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 0 mm | no | no | 0.030000 | 0.000002 | 0.000 | 47.670 |
| 4 mm | no | no | 0.030000 | 0.003998 | 0.000 | 46.042 |
| 8 mm | no | no | 0.030000 | 0.007998 | 0.000 | 44.414 |
| 10 mm | no | no | 0.030000 | 0.009998 | 0.000 | 43.600 |
| 12 mm | no | no | 0.030000 | 0.011998 | 0.000 | 42.785 |
| 14 mm | yes | no | 0.029847 | 0.012675 | 15.210 | 41.971 |
| 16 mm | yes | yes | -0.014184 | 0.016651 | 66.575 | 41.157 |

Gain sweep:

```text
artifacts/phase4_validation/phase4_gain_sweep_v1_soft
artifacts/phase4_validation/phase4_gain_sweep_v1_nominal
artifacts/phase4_validation/phase4_gain_sweep_v1_stiff
```

| Profile | Offset | Contact | Jam proxy | Final depth | Max normal force | Max torque |
| --- | ---: | :---: | :---: | ---: | ---: | ---: |
| soft | 12 mm | no | no | 0.030000 | 0.000 | 36.288 |
| soft | 14 mm | yes | no | 0.029833 | 6.590 | 35.881 |
| soft | 16 mm | yes | yes | -0.014224 | 53.323 | 35.474 |
| nominal | 12 mm | no | no | 0.030000 | 0.000 | 42.785 |
| nominal | 14 mm | yes | no | 0.029847 | 15.210 | 41.971 |
| nominal | 16 mm | yes | yes | -0.014184 | 66.575 | 41.157 |
| stiff | 12 mm | no | no | 0.030000 | 0.000 | 55.779 |
| stiff | 14 mm | yes | yes | -0.013920 | 76.954 | 54.151 |
| stiff | 16 mm | yes | yes | -0.014129 | 78.916 | 52.523 |

Interpretation:

- Fixed impedance gives a readable contact boundary: 14 mm enters contact and can still progress for soft/nominal, while 16 mm jams.
- Higher stiffness increases force and makes jamming more likely.
- No tested profile produced torque saturation.
- This supports the Phase 5 direction: learn stiffness, not torque.

## Phase 5 Handoff

Phase 5 should build a privileged-contact stiffness-label dataset on top of the active Phase 4 tooling.

The current minimum learning pipeline is implemented as Learning Dataset v1:

```text
docs/LEARNING_DATASET_V1.md
scripts/collect_learning_dataset_v1.py
scripts/check_learning_dataset_v1.py
scripts/train_supervised_baseline.py
```

It provides a real rollout dataset and a small offline supervised baseline without privileged labels, phase classification, jamming/slip labels, or SPD modeling.

Planned label progression:

```text
Phase 5A v0: diagonal translational stiffness [kx, ky, kz]
Phase 5B: translational K_3x3 SPD via SPD-safe parameterization
```

The final target is `K_3x3` SPD, not an unconstrained flattened 9-vector.
