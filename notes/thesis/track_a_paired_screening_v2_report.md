# Track A Paired Screening v2 Report

## Protocol

- sequential replay only
- smoothing always on
- no selector
- no manual baseline argument
- objective outputs only:
  - `insertion_success`
  - `max_contact_force`
- baseline controller comes from `policy.reference_controller_id`
- controller registry: `configs/track_a_controllers.yaml`

## Artifact Layout

- `paired_v2_summary.json`
- `paired_v2_metadata.json`
- `paired_v2_episodes.csv`
- `paired_v2_report.md`

## Interpretation

The paired runner records objective per-episode outcomes only. Any higher-level interpretation should be done outside the main protocol.
