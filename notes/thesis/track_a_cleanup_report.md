# Track A Cleanup Report

## Kept Mainline

- `artifacts/track_a_controller_consistent/track_a_c600/`
- `configs/track_a_controllers.yaml`
- `configs/track_a_scenarios.yaml`
- `notes/thesis/track_a_circle_c600_main_result.md`
- `notes/thesis/track_a_polygon_mainline_2d_residual.md`

## Archived Legacy Paths

- legacy Track A paired screening outputs
- legacy Track A controller sweep outputs
- legacy track_a_depth_semantics_working_v1 dataset tree
- legacy stand-alone `vision_residual_bc` policy artifacts
- deprecated Track A working config

## Remaining Track A Vision Scripts

- `scripts/collect_randomized_open_loop_residual_bc_dataset.py`
- `scripts/train_vision_residual_bc.py`
- `scripts/run_track_a_paired_screening_v2.py`
- `scripts/sweep_track_a_fixed_controllers.py`
- `scripts/sweep_track_a_fixed_controllers_by_scene.py`
- `scripts/run_track_a_controller_consistent_pipeline.py`

## Remaining Track A Vision Source Modules

- `src/stiffness_copilot_mujoco/controllers/track_a_controllers.py`
- `src/stiffness_copilot_mujoco/controllers/track_a_scenarios.py`
- `src/stiffness_copilot_mujoco/learning/open_loop_residual_dataset.py`
- `src/stiffness_copilot_mujoco/learning/vision_residual_stiffness.py`
- `src/stiffness_copilot_mujoco/learning/residual_stiffness.py`
- `src/stiffness_copilot_mujoco/rollouts/vision_residual_bc.py`
- `src/stiffness_copilot_mujoco/evaluation/track_a_episode_runner.py`

## Regression Checks

- `python3 -m py_compile` on the remaining Track A mainline scripts and modules
- `--help` checks for controller-consistent pipeline, paired screening, and controller sweep
- 2-episode smoke for controller-consistent collection -> training -> paired screening

## Known Limitations

- circle scenario is completed with `track_a_c600`
- polygon is completed with `track_a_c600` as the fixed controller baseline and a 2D lateral residual contract
- star is completed on `track_a_c600` with a 3-parameter constrained residual contract
- 20ep paired screening is the current main evidence for the circle scenario
- larger 50ep / 80ep confirmation can be done later
