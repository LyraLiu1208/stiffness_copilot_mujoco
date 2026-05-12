# Phase 3 Status: Scripted Data Collection MDP

Phase 3 is a simulation-only, contact-rich peg-in-hole data generator. It uses a deterministic scripted FSM and task-space kinematic pose controller to generate structured trajectories for later analysis. It does not implement RL, impedance learning, stiffness actions, or sim-to-real.

## Frozen Scope

The Phase 3 system is:

```text
scenario sample
-> scripted FSM behavior policy
-> task-space kinematic pose controller
-> MuJoCo contact dynamics
-> structured NPZ + JSONL logging
```

The logged `u_ref` is the scripted task-space reference command. It is not a future policy action.

Scenarios are stochastic initial-condition distributions. They are not curated benchmark conditions and should not be tuned to target a desired success rate, contact rate, or failure distribution.

## Completed Components

- Panda peg-in-hole MuJoCo scene with hand-attached peg.
- Scripted FSM: `approach -> align -> descend -> insert`.
- Task-space 6D differential IK pose controller.
- Scenario sampling from `configs/scenarios/scripted_data.yaml`.
- Episode API with structured `obs`, `u_ref`, `info`, `phase`, and `time` arrays.
- Frozen dataset schema in `docs/DATA_SCHEMA.md`.
- Summary logging with success/failure labels and contact metrics.
- Failure labels: `success`, `free_space_drift`, `contact_jamming`, `lateral_offset_failure`, `incomplete_insertion`, `timeout`.
- Dataset schema validation, regime analysis, plotting, and scenario-aware viewer.

## Review Dataset

The review run was generated with:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/collect_scripted_data.py \
  --episodes-per-scenario 5 \
  --seed 0 \
  --run-id phase3_pose_controller_review_seed0
```

Validation and analysis:

```bash
/opt/anaconda3/bin/python3 scripts/check_dataset_schema.py artifacts/scripted_runs/phase3_pose_controller_review_seed0
/opt/anaconda3/bin/python3 scripts/analyze_scripted_run.py artifacts/scripted_runs/phase3_pose_controller_review_seed0
/opt/anaconda3/bin/python3 scripts/plot_scripted_run.py artifacts/scripted_runs/phase3_pose_controller_review_seed0
```

Observed regime summary:

```text
episodes: 15
entered_insert: 11
contact_in_insert: 11
deep_contact: 11
early_contact: 0
```

Per-scenario summary:

| Scenario | Episodes | Success | Failure Modes | Entered Insert | Contact in Insert | Deep Contact |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| nominal_initial_noise | 5 | 0 | lateral_offset_failure: 2, contact_jamming: 3 | 5 | 5 | 5 |
| moderate_initial_noise | 5 | 0 | contact_jamming: 2, incomplete_insertion: 1, lateral_offset_failure: 2 | 4 | 4 | 4 |
| wide_initial_noise | 5 | 0 | incomplete_insertion: 3, lateral_offset_failure: 1, contact_jamming: 1 | 2 | 2 | 2 |

The generated artifacts are intentionally ignored by git:

```text
artifacts/scripted_runs/phase3_pose_controller_review_seed0/
```

## Interpretation

The review run is not a success-rate benchmark. It shows that the current fixed scripted controller reaches contact-rich regimes but does not reliably correct lateral contact errors.

Typical outcomes:

- `lateral_offset_failure`: the peg reaches meaningful insertion depth, but lateral error remains above radial clearance or success threshold.
- `contact_jamming`: proxy label for peg-hole contact with high normal force and insufficient depth progress over a fixed window.
- `incomplete_insertion`: the episode does not reach the target insertion depth, often because wider initial-condition noise prevents timely progress through the FSM.

The zero-success review result is acceptable for Phase 3 because the dataset contains insert-phase contact and deep-contact trajectories. Phase 3 is meant to expose the limitations of fixed scripted task-space control, not solve insertion.

## Non-Claims

Phase 3 does not claim:

- torque-level operational-space impedance control;
- variable stiffness control;
- learned policy behavior;
- robust insertion success;
- sim-to-real readiness;
- real robot validation.

## Next Phase

The recommended next development phase is a fixed task-space impedance controller before any learning. The immediate goal should be:

```text
desired task-space pose + fixed stiffness/damping
-> torque-level operational-space control
-> contact behavior comparison against Phase 3 baseline
```

Only after fixed impedance is stable should variable stiffness or RL-style stiffness learning be introduced.
