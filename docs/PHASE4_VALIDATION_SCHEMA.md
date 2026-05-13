# Fixed-Stiffness Baseline Evaluation Schema

Fixed-stiffness evaluation compares the two formal baselines:

```text
low  -> soft profile
high -> stiff profile
```

Runs are paired: each sampled `xy_offset` is evaluated once with `low` and once with `high`.

## Output

```text
artifacts/evaluations/fixed_stiffness_baselines/<run_id>/
  run_config.json
  summary.jsonl
  aggregate.json
  plots/
```

## Sampling

Default protocol:

```text
episodes = 50
seed = 0
xy offset radius ~ Uniform(0.0, 0.018)
xy offset angle ~ Uniform(-pi, pi)
```

The same sampled cases are used for both baselines.

## Summary Fields

`summary.jsonl` contains one row per baseline episode:

```text
baseline
profile
seed
episode_id
xy_offset
steps
final_depth
final_lateral_error
final_axis_alignment
final_orientation_error
contact_detected
hole_contact_detected
contact_onset_step
max_normal_force
mean_normal_force_contact
max_tangential_force
max_penetration_depth
max_abs_commanded_torque
torque_saturation_count
depth_progress_after_contact
completion_like
```

`completion_like` is a diagnostic proxy only. This evaluation is for contact behavior and fixed-stiffness comparison, not for claiming task success.

## Commands

Run the default evaluation:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/evaluate_fixed_stiffness_baselines.py
```

Run a quick smoke test:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/evaluate_fixed_stiffness_baselines.py --episodes 3 --seed 0
```

Live visualization:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_fixed_stiffness_baseline.py --baseline low --seed 0
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/view_fixed_stiffness_baseline.py --baseline high --seed 0
```

Generate per-baseline plots:

```bash
PYTHONPATH=src /opt/anaconda3/bin/python3 scripts/plot_fixed_stiffness_baselines.py \
  artifacts/evaluations/fixed_stiffness_baselines/<run_id>
```

The plotting command creates:

```text
plots/
  low/
    final_depth_hist.png
    final_lateral_error_hist.png
    max_normal_force_hist.png
    lateral_vs_depth.png
    normal_force_vs_depth.png
    torque_hist.png
  high/
    final_depth_hist.png
    final_lateral_error_hist.png
    max_normal_force_hist.png
    lateral_vs_depth.png
    normal_force_vs_depth.png
    torque_hist.png
```
