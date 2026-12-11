# Track A Polygon / Star Controller Search

## Proxy Note

All controller-search results below were generated before the current polygon mainline and before the orientation-aware teleop proxy settled. The polygon section is now historical; polygon has been promoted to the completed full pipeline on `track_a_c600` with a 2D lateral residual contract. The star section has now been promoted to the completed full pipeline on `track_a_c600` with a 3-parameter constrained residual contract, but the historical search results below remain provisional.

## Current Observation

`track_a_c600` was used as the initial observation controller for both scenes with the circle-pipeline disturbance model held fixed.

Observed results:

| scene | episodes | success_rate | mean_max_contact_force | median_max_contact_force | max_max_contact_force |
| --- | ---: | ---: | ---: | ---: | ---: |
| polygon | 80 | 0.7500 | 139.586621 | 144.904646 | 643.508076 |
| star | 80 | 0.5125 | 139.467141 | 99.077235 | 2252.676381 |

Conclusion:

- `track_a_c600` is not a high-success controller for `polygon`.
- `track_a_c600` is clearly not a high-success controller for `star`.
- Both scenes remain in controller search.

## Registry State

- `polygon`
  - `status: completed`
  - `main_controller_id: track_a_c600`
  - `best_observed_controller_id: track_a_c600`
  - `high_success_requirement_met: false`
- `star`
  - `status: completed`
  - `main_controller_id: track_a_c600`
  - `best_observed_controller_id: track_a_c600`
  - `high_success_requirement_met: false`

## Search Contract

- Primary requirement: `insertion_success_rate >= 0.95`
- Preferred target: success rate as close to `1.0` as possible
- No controller below `0.95` may be promoted to `main_controller_id`
- Search uses the circle-pipeline disturbance model for every controller
- Only fixed-controller search is in scope here; no training or paired screening

## Initial Candidate Sets

### Polygon

- `track_a_c500`
- `track_a_c600`
- `track_a_c700`
- `track_a_c800`
- `track_a_c900`
- `track_a_c1000`

### Star

- `track_a_c600`
- `track_a_c700`
- `track_a_c800`
- `track_a_c900`
- `track_a_c1000`
- `track_a_c1200`

## Output Paths

Scene-scoped search outputs will be written under:

- `artifacts/track_a_fixed_controller_search/polygon/`
- `artifacts/track_a_fixed_controller_search/star/`

Each scene run writes:

- `controller_sweep_summary.json`
- `controller_sweep_episodes.csv`
- `controller_sweep_report.md`
- `recommended_controller.json`

## Confirmation Rule

If a controller reaches `success_rate >= 0.95`, the sweep should report it as a candidate and print a confirmation command, but not run confirmation automatically.

Confirmation uses:

- best controller from the first sweep
- 80 episodes
- a different seed

## Smoke Sweep Outcome

The first scene-aware smoke sweep was run with 2 controllers and 2 episodes per controller.

### Polygon

- `track_a_c600`: `success_rate = 0.50`
- `track_a_c700`: `success_rate = 0.50`
- no controller met the `0.95` requirement
- `recommended_controller_id: null`
- `high_success_requirement_met: false`
- polygon search result is historical and superseded by the completed mainline

### Star

- `track_a_c600`: `success_rate = 1.00`
- `track_a_c700`: `success_rate = 1.00`
- `track_a_c700` ranked ahead on lower mean / max contact force
- `recommended_controller_id: track_a_c700`
- `high_success_requirement_met: true`
- `confirmation_pending: true`
- confirmation command:

```bash
PYTHONPATH=src /opt/anaconda3/bin/mjpython scripts/sweep_track_a_fixed_controllers_by_scene.py --scenario star --scenarios-yaml configs/track_a_scenarios.yaml --controllers-yaml configs/track_a_controllers.yaml --controller-ids track_a_c700 --episodes 2 --seed 10103 --output-root artifacts/track_a_fixed_controller_search
```

The confirmation run still needs to be executed before `star` can move beyond `controller_candidate_found`.

### Star confirmation result

- confirmation episodes: 80
- `track_a_c700` confirmation success rate: `0.5125`
- `track_a_c700` confirmation mean max contact force: `134.553705 N`
- `track_a_c700` confirmation max max contact force: `1635.589369 N`
- confirmation failed the `0.95` requirement
- `recommended_controller_id: null`
- `high_success_requirement_met: false`
- `confirmation_pending: false`
- `status: controller_search`

## Current Recommendation

- `polygon`: still no high-success controller under the position-only proxy
- `star`: no confirmed high-success controller under the position-only proxy

The next step is to expand the search for `polygon` with a wider candidate set.
