# Track A Polygon Mainline With 2D Lateral Residuals

## Summary

- scenario: `polygon`
- main controller: `track_a_c600`
- pipeline: controller-consistent Track A vision
- collection controller: `track_a_c600`
- training reference controller: `track_a_c600`
- paired baseline controller: `track_a_c600`
- teleop mode: `position_orientation`
- residual output: constrained independent lateral scalars
- open training parameters: `alpha_x`, `alpha_y`
- smoothing: always on
- objective metrics: `insertion_success`, `max_contact_force`

Polygon is now the completed mainline controller-consistent Track A result. The polygon full pipeline keeps the circle-pipeline disturbance model, but uses the polygon scene geometry and a 2D lateral residual contract.

## Contract

- residual representation: `full_spd_matrix`
- residual parameterization: `constrained_independent_lateral_scalars`
- active groups: `[[0], [1]]`
- active group names: `["alpha_x", "alpha_y"]`
- residual bounds: `[0.35, 0.35]`

## Provenance

- main result path: `artifacts/track_a_controller_consistent/polygon/track_a_c600/`
- collection, training, paired evaluation, and pipeline report are all stored under the same controller_id tree.
