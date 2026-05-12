# Phase 3 Dataset Schema

Phase 3 logs scripted task-space behavior trajectories. The logged command `u_ref` is a behavior reference, not a future RL action.

## Arrays

Every `episode_XXXX.npz` contains:

```text
obs    float64 [T, 42]
u_ref  float64 [T, 19]
info   float64 [T, 9]
phase  int32   [T]
time   float64 [T]
```

All arrays share the same timestep length `T`.

## Observation Fields

| Field | Width | Unit | Meaning |
| --- | ---: | --- | --- |
| ee_position | 3 | m | `peg_tip` site position in world frame |
| ee_rotation_matrix | 9 | unitless | `peg_tip` rotation matrix, row-major |
| ee_linear_velocity | 3 | m/s | `peg_tip` translational velocity |
| ee_angular_velocity | 3 | rad/s | `peg_tip` angular velocity |
| peg_position | 3 | m | peg body position |
| peg_rotation_matrix | 9 | unitless | peg body rotation matrix, row-major |
| hole_position | 3 | m | `hole_center` site position |
| relative_peg_hole_position | 3 | m | `peg_tip - hole_center` |
| insertion_depth | 1 | m | positive depth along hole axis |
| lateral_error | 1 | m | radial error around hole axis |
| axis_alignment | 1 | unitless | dot product between peg axis and hole axis |
| orientation_error | 1 | rad | norm of orientation error vector |
| contact_state | 1 | id | `0` no peg contact, `1` peg non-hole contact, `2` peg-hole contact |
| normal_force_proxy | 1 | N | summed MuJoCo normal contact force magnitudes |

## Reference Command Fields

| Field | Width | Unit | Meaning |
| --- | ---: | --- | --- |
| target_position | 3 | m | scripted FSM target `peg_tip` position |
| target_rotation_matrix | 9 | unitless | scripted target rotation matrix, row-major |
| delta_position | 3 | m | `target_position - ee_position` |
| delta_orientation_error | 3 | rad | task-space orientation error vector |
| phase_id | 1 | id | FSM phase id |

## Info Fields

| Field | Width | Unit | Meaning |
| --- | ---: | --- | --- |
| insertion_depth | 1 | m | same as observation |
| lateral_error | 1 | m | same as observation |
| axis_alignment | 1 | unitless | same as observation |
| orientation_error | 1 | rad | same as observation |
| peg_contact_count | 1 | count | active peg contacts |
| peg_hole_contact_count | 1 | count | active peg-hole contacts |
| normal_force_proxy | 1 | N | summed MuJoCo normal contact force magnitudes |
| min_contact_distance | 1 | m | minimum peg contact distance, `NaN` if no peg contact |
| contact_state | 1 | id | compact contact state |

## Summary Fields

`summary.jsonl` includes scenario identity, seed, success/failure label, final metrics, contact onset, jamming proxy fields, radial clearance, final phase, and sampled parameters.

The schema is enforced by:

```bash
/opt/anaconda3/bin/python3 scripts/check_dataset_schema.py artifacts/scripted_runs/<run_id>
```
