# Phase 3 MDP and Dataset Contract

Phase 3 defines a simulation-only, contact-rich peg-in-hole data generator. It does not define a stiffness policy, does not train RL, and does not implement impedance learning.

## MDP Scope

The system is a MuJoCo peg-in-hole MDP with a deterministic scripted behavior policy:

```text
scenario sample -> scripted FSM -> task-space kinematic pose control -> MuJoCo physics
```

The scripted FSM is the behavior policy used to generate trajectories. Contact-rich failures are valid data.

Scenarios are stochastic initial-condition distributions. They are not curated benchmark conditions and must not be tuned to produce target success rates, contact frequencies, or failure distributions.

## Observation

Each timestep records a flat observation vector with this field order:

```text
ee_position(3)
ee_rotation_matrix(9)
ee_linear_velocity(3)
ee_angular_velocity(3)
peg_position(3)
peg_rotation_matrix(9)
hole_position(3)
relative_peg_hole_position(3)
insertion_depth(1)
lateral_error(1)
axis_alignment(1)
orientation_error(1)
contact_state(1)
normal_force_proxy(1)
```

The controlled end-effector site is `peg_tip`. Contact state is compact:

```text
0 = no peg contact
1 = peg contact with non-hole geometry
2 = peg-hole contact
```

Raw contact counts and distances stay in `info`.

The exact array schema, dimensions, and units are frozen in:

```text
docs/DATA_SCHEMA.md
```

## Regime Check

Phase 3 datasets should be checked for regime existence, not optimized for success rate. The required diagnostic questions are:

```text
Do episodes enter insert?
Does contact onset occur in insert rather than approach/align?
Do any trajectories reach deep contact?
```

Zero success rate is acceptable if the dataset still contains deep contact trajectories and labeled failures. Do not tune scenario geometry or controller gains to balance success and failure counts.

## Reference Command

Phase 3 logs the scripted motion reference:

```text
u_ref = desired task-space pose or pose delta from FSM
```

This is a reference command / behavior descriptor, not the future RL action. Phase 3 does not define stiffness actions. Phase 4/5 may use these trajectories and contact signals to define or supervise stiffness / impedance.

Each timestep stores:

```text
target_position(3)
target_rotation_matrix(9)
delta_position(3)
delta_orientation_error(3)
phase_id(1)
```

## Episode

An episode is:

```text
sample scenario with seed
reset MuJoCo scene
run deterministic FSM
record observation, u_ref, info at every step
terminate at success, failure, or max steps
```

Success requires:

```text
insertion_depth >= threshold
lateral_error <= threshold
axis_alignment >= threshold
orientation_error <= threshold
```

Failure modes:

```text
success
free_space_drift
contact_jamming
lateral_offset_failure
incomplete_insertion
timeout
```

Failure label priority is:

```text
success -> contact_jamming -> lateral_offset_failure -> free_space_drift -> incomplete_insertion -> timeout
```

`contact_jamming` is a proxy label, not a directly observed physical truth. It requires peg-hole contact, high normal force, and insufficient insertion-depth progress over a fixed timestep window.

## Scenario Sampling

Scenarios are stochastic initial-condition distributions. They may sample:

```text
hole XY perturbation
reference XY perturbation
small per-episode peg/hole friction scale
```

They must not alter clearance or controller gains to shape success rate, contact frequency, or failure distribution.

## Dataset Files

`collect_scripted_data.py` writes:

```text
artifacts/scripted_runs/<run_id>/
  run_config.yaml
  summary.jsonl
  episode_000.npz
  episode_001.npz
```

Each NPZ contains:

```text
obs
u_ref
info
phase
time
```

Validate a run with:

```bash
/opt/anaconda3/bin/python3 scripts/check_dataset_schema.py artifacts/scripted_runs/<run_id>
```

Plot representative trajectories with:

```bash
/opt/anaconda3/bin/python3 scripts/plot_scripted_run.py artifacts/scripted_runs/<run_id>
```
