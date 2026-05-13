# Phase 4 Fixed-Impedance Validation Schema

Phase 4 validation traces characterize the fixed task-space impedance controller in the torque-actuator Panda scene. They are controller-validation data and the immediate precursor to the Phase 5 stiffness-label dataset.

Each run is written to:

```text
artifacts/phase4_validation/<run_id>/
  run_config.json
  summary.jsonl
  centered.npz
  small_lateral_offset.npz
  moderate_lateral_offset.npz
  large_lateral_offset.npz
```

## Arrays

Each case NPZ contains:

```text
obs        float64 [T, 42]
u_ref      float64 [T, 19]
impedance  float64 [T, 58]
info       float64 [T, 9]
phase      int32   [T]
time       float64 [T]
```

`obs`, `u_ref`, and `info` use the shared trajectory field definitions in `src/stiffness_copilot_mujoco/trajectory_schema.py`. `phase` uses local validation phases:

```text
0 approach_hold
1 descend
2 insert
3 final_hold
4 done
```

## Impedance Fields

| Field | Width | Unit | Meaning |
| --- | ---: | --- | --- |
| desired_position | 3 | m | commanded `peg_tip` position in world frame |
| desired_rotation_matrix | 9 | unitless | commanded `peg_tip` rotation matrix, row-major |
| position_error | 3 | m | desired minus current `peg_tip` position |
| orientation_error | 3 | rad | task-space orientation error vector |
| task_linear_velocity | 3 | m/s | `peg_tip` translational velocity from task Jacobian |
| task_angular_velocity | 3 | rad/s | `peg_tip` angular velocity from task Jacobian |
| stiffness_diag | 6 | N/m, Nm/rad | fixed task-space stiffness diagonal |
| damping_diag | 6 | Ns/m, Nms/rad | fixed task-space damping diagonal |
| task_wrench | 6 | N, Nm | operational-space wrench before `J^T` mapping |
| raw_joint_torque | 7 | Nm | unclipped arm torque requested by OSC |
| commanded_joint_torque | 7 | Nm | arm torque after motor `ctrlrange` clipping |
| max_abs_commanded_torque | 1 | Nm | maximum absolute clipped arm torque this step |
| torque_saturation_flag | 1 | bool | `1` if raw torque exceeded a motor `ctrlrange` |

## Summary Fields

`summary.jsonl` contains one JSON object per deterministic validation case:

```text
case_name
gain_profile
position_stiffness
orientation_stiffness
damping_ratio
xy_offset
yaw_offset
steps
termination_reason
final_depth
final_lateral_error
final_axis_alignment
final_orientation_error
contact_detected
hole_contact_detected
contact_onset_step
max_normal_force
max_abs_commanded_torque
torque_saturation_count
jam_detected
jam_onset_step
radial_clearance
final_phase
```

The `termination_reason` is diagnostic only. Phase 4 is not optimized for success rate.

## Commands

Run the default deterministic validation suite:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_contact_validation.py
```

Run a systematic lateral offset sweep:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/run_fixed_impedance_contact_validation.py \
  --run-id phase4_offset_sweep_v1 \
  --offset-sweep 0.000 0.004 0.008 0.010 0.012 0.014 0.016
```

Validate the saved trace schema:

```bash
/opt/anaconda3/bin/python3 scripts/check_phase4_validation_schema.py artifacts/phase4_validation/<run_id>
```

Analyze and plot a saved run:

```bash
/opt/anaconda3/bin/python3 scripts/analyze_phase4_validation.py artifacts/phase4_validation/<run_id>
/opt/anaconda3/bin/python3 scripts/plot_phase4_validation.py artifacts/phase4_validation/<run_id>
```

Run fixed-gain sensitivity validation:

```bash
/opt/anaconda3/bin/python3 scripts/run_phase4_gain_sweep.py \
  --run-prefix phase4_gain_sweep_v1 \
  --offset-sweep 0.012 0.014 0.016
```

Run the smoke check:

```bash
bash scripts/check_phase4_contact_validation.sh
```
