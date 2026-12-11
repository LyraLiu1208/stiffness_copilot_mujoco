# Track A Method Alignment Audit

## Current Protocol

Track A uses controller-consistent semantics:

- `controller_id` is the experiment unit.
- collection, training, and paired screening must agree on the same controller.
- paired screening does not accept a manual baseline; it reads `policy.reference_controller_id` and validates it against `configs/track_a_controllers.yaml`.
- main paired outputs are objective only:
  - `insertion_success`
  - `max_contact_force`
- smoothing is fixed on.

## Circle Main Result

- main circle controller: `track_a_c600`
- collection / training / paired screening are all controller-consistent on `track_a_c600`
- current circle result is the canonical Track A vision result
- polygon is now the completed mainline on `track_a_c600` with a 2D lateral residual contract
- star is now completed on `track_a_c600` with a 3-parameter constrained residual contract
- polygon/star keep the same controller-consistent objective-only contract, but their search runs are isolated under scene-scoped artifact roots until a high-success controller is confirmed

## Stiffness Semantics

The residual policy is a constrained parameterization over a full `3x3` SPD stiffness matrix:

- circle full stiffness representation: `full_spd_matrix`
- circle residual parameterization: `constrained_shared_lateral_scalar`
- circle affected terms: `K_xx`, `K_yy`
- polygon full stiffness representation: `full_spd_matrix`
- polygon residual parameterization: `constrained_independent_lateral_scalars`
- polygon open training parameters: `alpha_x`, `alpha_y`
- unaffected terms: `K_zz`, off-diagonal terms

## Registry / Pipeline

The controller registry lives in `configs/track_a_controllers.yaml`. The scenario registry lives in `configs/track_a_scenarios.yaml`. The controller search is responsible for finding a high-success fixed controller_id before running the full collection -> training -> paired pipeline for search-only scenes; polygon now uses the full pipeline directly on `track_a_c600`.
