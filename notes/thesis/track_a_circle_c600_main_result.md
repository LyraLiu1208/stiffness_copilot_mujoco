# Track A Circle Main Result

## Summary

- scenario: `circle`
- main controller: `track_a_c600`
- pipeline: controller-consistent Track A vision
- collection controller: `track_a_c600`
- training reference controller: `track_a_c600`
- paired baseline controller: `track_a_c600`
- policy input: native eye-in-hand RGB only
- residual output: constrained shared lateral scalar
- smoothing: always on
- objective metrics: `insertion_success`, `max_contact_force`

This is the current main Track A vision result for the circle scenario. Polygon now has its own completed mainline on the same controller-consistent family with a 2D lateral residual contract; star now has a completed mainline on `track_a_c600` with a 3-parameter constrained residual contract.

## Results

- collection success/failure: `74/6`
- eligible/quarantined: `80/0`
- catastrophic: `0`
- solver_spike_suspicious: `0`
- training input_mode: `image_only`
- training samples: `6436`
- train_episodes: `64`
- val_episodes: `16`
- initial_train_loss: `12.7138`
- final_train_loss: `3.8235`
- final_val_loss: `3.4652`
- paired baseline success rate: `0.90`
- paired residual success rate: `0.95`
- paired baseline mean max_contact_force: `188.4064 N`
- paired residual mean max_contact_force: `156.2704 N`
- mean force delta residual - baseline: `-32.1360 N`

## Provenance

- main result path: `artifacts/track_a_controller_consistent/track_a_c600/`
- collection dataset, trained policy, paired evaluation, and pipeline report are all stored under the same controller_id tree.

## Thread 3: Conservative Image Augmentation Ablation

Test purpose: whether conservative training-time image augmentation improves frozen DINOv3 residual BC on circle-only Track A.

Controlled variables:

- same dataset
- same frozen split
- same frozen paired episode_specs
- same controller
- same residual contract
- same camera pose
- same paired screening protocol
- augmentation applied only during training
- validation and paired screening unaugmented

Tested whitelist:

- `random_translation`: `p=0.50`, `max_shift <= 4 px`, edge-padded, no wraparound
- `brightness_jitter`: `p=0.20`, factor in `[0.90, 1.10]`
- `contrast_jitter`: `p=0.20`, factor in `[0.90, 1.10]`
- `gaussian_noise`: `p=0.10`, std `<= 2.0` on `[0, 255]`
- `very_light_blur`: `p=0.05`, radius `<= 0.35`

Blacklist:

- large rotation
- perspective transform
- cutout / occlusion
- strong color distortion
- hue/saturation shift
- horizontal/vertical flip
- large crop
- any transform that can remove peg/hole or alter peg-hole spatial semantics

Result summary:

| method | success_rate | mean_max_contact_force | median_max_contact_force | force_delta_vs_baseline | force_delta_vs_dinov3_no_aug |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed_baseline_controller | 0.90 | 151.4100 | 168.6665 | 0.0000 | +12.0210 |
| frozen_dinov3_no_aug | 0.90 | 139.3890 | 145.6190 | -12.0210 | 0.0000 |
| frozen_dinov3_light_aug | 0.90 | 156.6464 | 149.5790 | +5.2364 | +17.2574 |

Interpretation:

The light-augmentation bundle preserved success rate but increased mean max contact force relative to the no-augmentation DINOv3 baseline. Therefore, the current light-augmentation setting is not adopted as the default. The preferred setting for subsequent work is frozen DINOv3 without image augmentation.

Future note:

Future augmentation work is not ruled out. If revisited, augmentation should be tested as smaller micro-ablations, such as brightness/contrast only, noise only, or smaller shift only, and should always be judged by paired rollout metrics.
