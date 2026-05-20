# Script Entry Points

This directory keeps the active residual BC workflow small and explicit.

## Active Residual BC Pipeline

- `view_base_controller.py`: run one base-controller episode, optionally with MuJoCo visualization.
- `evaluate_base_controller.py`: evaluate the fixed base controller.
- `collect_residual_bc_dataset.py`: collect residual BC datasets with robustness perturbations.
- `train_residual_bc.py`: train the residual SPD stiffness policy.
- `evaluate_residual_bc.py`: paired base-vs-residual evaluation.
- `evaluate_residual_bc_pareto.py`: force-success Pareto evaluation with robust tail metrics.
- `analyze_residual_timing.py`: residual timing and contact-onset analysis.

## Scene / Dataset Utilities

- `render_scene_xml.py`: render scene XML from scene configs.
- `check_contact_state.py`: inspect contact-state extraction.
- `check_learning_dataset.py`: validate legacy supervised datasets.
- `inspect_learning_dataset.py`: inspect legacy supervised datasets.
- `relabel_residual_bc_dataset.py`: regenerate residual labels from existing rollouts for controlled ablations.

## Legacy Baselines

These remain available for comparison but are not the active thesis path:

- `collect_learning_dataset.py`
- `train_supervised_baseline.py`
- `evaluate_learned_stiffness_baseline.py`
- `evaluate_fixed_stiffness_baselines.py`
- `plot_fixed_stiffness_baselines.py`
- `view_fixed_stiffness_baseline.py`

## Archived Research Sweeps

Completed ablation/sweep entry points live in `scripts/research_sweeps/`.
They are kept for reproducibility, but they are not part of the clean day-to-day
residual BC pipeline.
