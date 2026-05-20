# Phase 4 Status: Fixed-Stiffness Baselines

Phase 4 is now the fixed task-space impedance foundation for the simplified Stiffness Copilot system. It is not RL, not learned stiffness, and not a success-rate benchmark.

The active controller is a torque-level Panda `peg_tip` operational-space impedance controller:

```text
desired peg_tip pose
-> fixed or externally supplied task-space stiffness/damping
-> task-space inertia Mx = (J M^-1 J^T)^-1
-> task wrench
-> joint torque J^T F
-> nullspace posture torque
-> qfrc_bias compensation
-> MuJoCo torque motor ctrl
```

The translational impedance path accepts either the configured diagonal
`[kx, ky, kz]` profile or a full SPD translational `K_3x3` matrix. Full matrix
support is used by the non-vision Stiffness Copilot path; the fixed baselines
continue to use diagonal gains from `configs/controllers/fixed_impedance.yaml`.

The controller structure is adapted from `kevinzakka/mjctrl` `opspace.py`; attribution is recorded in `THIRD_PARTY_NOTICES.md`.

## Active Structure

```text
configs/scenes/panda_peg_in_hole_torque.yaml
configs/controllers/fixed_impedance.yaml

src/stiffness_copilot_mujoco/sim/
src/stiffness_copilot_mujoco/controllers/
src/stiffness_copilot_mujoco/contact/
src/stiffness_copilot_mujoco/metrics/
src/stiffness_copilot_mujoco/rollouts/
src/stiffness_copilot_mujoco/evaluation/
src/stiffness_copilot_mujoco/learning/
src/stiffness_copilot_mujoco/visualization/
```

`scripts/` is now a thin CLI layer. Long-term rollout, evaluation, controller, contact, and learning logic lives under `src/`.

## Fixed Baselines

The formal evaluation baselines are:

```text
low stiffness baseline  -> soft profile
high stiffness baseline -> stiff profile
```

They are evaluation references, not learning targets. Future learned stiffness methods should be compared against these two baselines under the same paired randomized protocol.

## Commands

Evaluate paired low/high baselines:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/evaluate_fixed_stiffness_baselines.py \
  --episodes 50 \
  --seed 0
```

Plot each baseline separately:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/plot_fixed_stiffness_baselines.py \
  artifacts/evaluations/fixed_stiffness_baselines/fixed_stiffness_baselines_seed0
```

View a live low/high rollout:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_fixed_stiffness_baseline.py --baseline low --seed 0
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_fixed_stiffness_baseline.py --baseline high --seed 0
```

Run the active pipeline check:

```bash
bash scripts/check_current_pipeline.sh
```

## Artifacts

Evaluation results are written to:

```text
artifacts/evaluations/fixed_stiffness_baselines/<run_id>/
  run_config.json
  summary.jsonl
  aggregate.json
  plots/
```

Learning datasets and models use long-term paths:

```text
artifacts/datasets/learning/<run_id>.npz
artifacts/models/supervised_baseline/<run_id>.npz
```

## Baseline Run: seed 0

Formal baseline run:

```text
artifacts/evaluations/fixed_stiffness_baselines/fixed_stiffness_baselines_seed0
```

Protocol:

```text
episodes = 50
seed = 0
xy offset radius ~ Uniform(0.0, 0.018)
xy offset angle ~ Uniform(-pi, pi)
low/high use the same sampled offsets
```

Aggregate result:

| Baseline | Profile | Episodes | Contact | Completion-like | Mean depth | Mean lateral | Mean max normal | Max normal | Mean max torque | Torque saturation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| low | soft | 50 | 22 | 30 | 0.012949 | 0.010712 | 38.949 | 112.436 | 39.138 | 0 |
| high | stiff | 50 | 16 | 36 | 0.019221 | 0.009548 | 40.050 | 197.811 | 67.177 | 0 |

Interpretation:

- Both baselines are stable under the current paired randomized protocol; neither produced torque saturation.
- The high-stiffness baseline reaches larger mean final depth and more completion-like outcomes in this run.
- The high-stiffness baseline also produces the largest observed normal-force spike, so it is not simply "better"; it is a stiffer reference with higher contact-force risk.
- The low-stiffness baseline contacts more often and has lower maximum contact force, but more episodes end shallow or laterally offset.
- These two baselines are now the fixed references for later learned-stiffness evaluation.

## Handoff

The active task now uses a hexagonal hole fixture for richer peg-wall contact directions. The learning pipeline targets translational `K_3x3` SPD via a Cholesky/log-diagonal parameterization.
