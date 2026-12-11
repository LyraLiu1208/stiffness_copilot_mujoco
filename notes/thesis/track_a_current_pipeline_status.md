# Track A Current Pipeline Status

This note is the quick-start for the current Track A vision mainline. If you only want the active pipeline, read this file and `scripts/README.md`. Historical and superseded work lives in `scripts/archive/` and in the older thesis notes.

## 1. Active repo decision
- training repo: `stiffness_copilot_mujoco`
- deployment repo: `stiffness_copilot_mujoco`
- label generation repo: `stiffness_copilot_mujoco`
- sigma7 repo role: collection/data-prep only unless a scene explicitly imports its artifacts into the Track A loader

## 2. Current mainline
- raw rollout collection
- eligible label build
- frozen DINOv3 training
- paired screening raw export
- paired screening analysis

The active scene set is:
- `circle`
- `polygon_circle_logic_v1`
- `star_circle_logic_v1`

The current artifact root is:
- `artifacts/v2_complete/<scene>/`

## 3. Collection role
- Generates native-rendered Track A datasets and residual-first diagnostic labels when `--build-labels` is enabled.
- The contact-gated residual-first projection currently used for the v2 pipeline is `residual_first_contact_gated_centered_v2`.
- Raw-only collection is the safe default for smoke/debug runs.
- `legacy_debug_only` is debug-only and must not be treated as formal training data.

## 4. Build role
- `build_eligible_residual_bc_dataset.py` is the standalone post-collection label construction entry point.
- It can rebuild labels without rerunning MuJoCo, which is the preferred way to adjust label details.
- The frozen split stores the exact `dataset_path` used for provenance checks.

## 5. Train role
- Frozen DINOv3 training consumes RGB image input only.
- The supervised target is `residual_group_target`.
- `physical_stiffness_matrix_target` is diagnostic reconstruction from residual-first labels, not the primary target.
- Training requires native MuJoCo-rendered data.
- The `--dataset` argument must match the `dataset_path` recorded in `frozen_train_val_split.json`.

## 6. Paired screening role
- Paired screening compares baseline controller vs residual policy on matched episode specs.
- The active raw-export script is `scripts/run_track_a_paired_screening_raw.py`.
- `scripts/run_track_a_paired_screening_v2.py` is legacy and lives in the archive.
- `scripts/analyze_paired_screening.py` is the post-processing step for raw traces.
- Policy metadata, scenario controller id, and screening scenario must match.

## 7. Renderer-mode boundary
- `native`: valid for formal Track A DINOv3 dataset generation, training, and paired screening.
- `legacy_debug_only`: valid only for collection / label / audit smoke.
- `legacy_debug_only` and any fallback-rendered dataset are rejected for frozen DINOv3 training.

## 8. Residual-first label semantics
- `label_projection = residual_first_contact_gated_centered_v2`
- `primary_supervision_target = residual_group_target`
- `primary_target_space = baseline_relative_residual`
- `residual_to_physical_semantics = negative_softens_positive_stiffens`
- `baseline_k = 600.0`
- `diagnostic_k_min = 300.0`
- `diagnostic_k_max = 900.0`
- `residual_bound = 0.35`
- `physical_stiffness_matrix_target_role = diagnostic_reconstruction_from_residual`

## 9. Dataset artifact layout
- `artifacts/v2_complete/<scene>/raw_collection.npz`
- `artifacts/v2_complete/<scene>/eligible_residual_bc.npz`
- `artifacts/v2_complete/<scene>/episodes.csv`
- `artifacts/v2_complete/<scene>/collection_metadata.json`
- `artifacts/v2_complete/<scene>/label_metadata.json`
- `artifacts/v2_complete/<scene>/inference_audit_summary.json`
- `artifacts/v2_complete/<scene>/frozen_train_val_split.json`
- `artifacts/v2_complete/<scene>/paired_screening_raw/`

## 10. Important provenance note
- The collection script writes a standardized scene root and a run directory.
- The frozen split may point `dataset_path` at the run-level eligible artifact.
- For training, use the exact `dataset_path` recorded in `frozen_train_val_split.json` rather than guessing the scene root.

## 11. Audit command
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=src python scripts/audit_track_a_integrated_sc_residual_first.py \
  --input-root artifacts/v2_complete \
  --output-root artifacts/analysis/track_a_integrated_sc_residual_first_audit_v1
```

## 12. Training command template
```bash
TRAIN_DATASET=$(python3 -c "import json; print(json.load(open('artifacts/v2_complete/circle/frozen_train_val_split.json'))['dataset_path'])")
PYTHONUNBUFFERED=1 PYTHONPATH=src python scripts/train_frozen_dinov3_residual_bc.py \
  --dataset "$TRAIN_DATASET" \
  --split-file artifacts/v2_complete/circle/frozen_train_val_split.json \
  --controller-id track_a_c600 \
  --output artifacts/v2_complete/circle/model/circle_policy.npz
```

## 13. Paired screening command template
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=src python scripts/run_track_a_paired_screening_raw.py \
  --episode-specs artifacts/v2_complete/circle/episode_specs.jsonl \
  --collection-episodes-csv artifacts/v2_complete/circle/episodes.csv \
  --policy artifacts/v2_complete/circle/model/circle_policy.npz \
  --scenario circle \
  --output-root artifacts/v2_complete/circle/paired_screening_raw \
  --episodes 20 \
  --renderer-mode native
```
- `policy.npz`, scenario, output dimension, and `reference_controller_id` must match the screening scenario/controller.

## 14. Known limitations
- `legacy_debug_only` remains available for smoke and audit only.
- Legacy compatibility fields remain in artifacts, but they are marked deprecated and are not part of the primary label path.
- Old controller-search and controller-consistent pipeline artifacts remain in the repo for provenance only.
