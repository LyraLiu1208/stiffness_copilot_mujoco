# Script Entry Points

This directory documents the current Track A image-only mainline so a new
thread can jump straight to the active scripts and ignore the archived ones.

## Current Mainline

The active workflow is split into separate stages:

1. collection
2. standalone label build
3. frozen DINOv3 training
4. paired screening raw export
5. paired screening analysis

Active scripts:

- `collect_randomized_open_loop_residual_bc_dataset.py`: collect RGB raw rollout data and, when requested, write residual-first labels into the scene root.
- `build_eligible_residual_bc_dataset.py`: build the eligible dataset artifact from a collected raw scene.
- `train_frozen_dinov3_residual_bc.py`: train the frozen DINOv3 image-only residual policy from a prepared dataset and frozen split.
- `run_track_a_paired_screening_raw.py`: run paired screening and write raw per-episode traces only.
- `analyze_paired_screening.py`: post-process paired screening raw traces into force metrics and figures.
- `build_paired_screening_6d_figure_package.py`: build the reduced 6D paired-screening figure package, exporting only the curated `selected_panels/` set (`main_c` plus scene-wise supplementary `b/e`) together with their source-data tables.
- `analyze_sigma7_live_screening.py`: analyze the real Sigma7 teleop screening runs under `sigma7_screening_results/`, reuse the human-proxy force preprocessing/metric definitions, resolve repeated attempts to the latest valid run, support participant-specific live datasets such as `p01` and `p02`, and export the curated scene-level `Low-pass filtered max` comparison figure together with the paired metric tables and summary.

6D helper:

- `run_track_a_paired_screening_raw_6d.py`: resolve the current full-axis 6D mainline under `artifacts/v2_complete_v6_6d_full_axis_v1/` and forward to `run_track_a_paired_screening_raw.py` with the aligned policy / episode-spec / seed defaults.
- `run_track_a_paired_screening_raw_6d_sigma7_temporal.py`: run the same paired-screening raw protocol against Sigma7 temporal 6D policies (`sigma7_temporal_vision_residual_bc_policy_v1` / `image_only_temporal_feature_concat`) while keeping the current Track A scene roots, frozen episode specs, and paired seeds.

Provenance rule:

- `train_frozen_dinov3_residual_bc.py` expects `--dataset` to match the exact `dataset_path` stored in the scene's `frozen_train_val_split.json`.

Prefer the split workflow when screening logic may change later. That avoids
re-running collection unnecessarily.

## Legacy / Archive

The following scripts are legacy and should not be treated as the current
Track A mainline:

- `run_track_a_paired_screening_v2.py`
- `run_track_a_controller_consistent_pipeline.py`
- everything under `scripts/archive/`

Use them only for historical comparison or provenance.
