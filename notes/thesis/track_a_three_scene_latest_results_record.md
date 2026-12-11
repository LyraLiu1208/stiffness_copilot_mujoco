# Track A 三场景最新实验结果详细记录（circle / polygon / star）

记录日期：2026-06-26

版本范围：
- circle 最新主结果为 2026-06-23
- polygon / star 最新 paired screening 结果为 2026-06-26

本记录按当前工作区内可见的最新文件整理。circle 使用当前主结果说明，polygon 与 star 使用 2026-06-26 的最新 paired screening 摘要。三者方法骨架一致，但几何结构、残差契约和输出维度不同。

## 一、最新结果总表

| 场景 | 最新结果要点 | 最新文件 |
| --- | --- | --- |
| circle | Collection: 74/6 success/failure, 80 eligible, 6436 samples, 64/16 split. Training: image_only, output_dim 1, final train loss 3.8235, final val loss 3.4652. Paired: 0.90 -> 0.95 success, mean delta F = -32.1360 N. | 2026-06-23<br>`track_a_circle_c600_main_result.md`<br>`paired_v2_metadata.json` |
| polygon | Collection: 38/42 success/failure, 80 eligible, 6359 samples, seed 9904. Training: output_dim 2, hidden_dim 32, train_seed 378710538, no augmentation. Paired: 0.80 -> 0.65 success, mean delta F = +12.7939 N. | 2026-06-26<br>`paired_v2_summary.json`<br>`scene_only/polygon` |
| star | Collection: 30/50 success/failure, 80 eligible, 6470 samples, seed 9905. Training: output_dim 3, hidden_dim 32, train_seed 378710538, no augmentation. Paired: 0.30 -> 0.40 success, mean delta F = +0.9570 N. | 2026-06-26<br>`paired_v2_summary.json`<br>`scene_only/star` |

## 二、逐场景记录

### 1. Circle

**Collection**

最新 collection 记录显示 success/failure = 74/6，eligible episodes = 80，raw/eligible samples = 6436/6436，train/val split = 64/16。trajectory family counts 仍为五类均衡分布，每类 16 条。

**Training**

当前主结果 note 记录 training input_mode = image_only，训练样本 = 6436，initial train loss = 12.7138，final train loss = 3.8235，final val loss = 3.4652。paired metadata 记录 residual_parameterization = constrained_shared_lateral_scalar，output_dim = 1。

**Paired screening**

20 episode objective-only screening 中，baseline success rate = 0.90，residual success rate = 0.95；baseline mean max contact force = 188.4064 N，residual mean max contact force = 156.2704 N，mean force delta residual - baseline = -32.1360 N。

**来源**

- [`track_a_circle_c600_main_result.md`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/notes/thesis/track_a_circle_c600_main_result.md)
- [`collection_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/track_a_controller_consistent/track_a_c600/datasets/track_a_c600/circle_calibrated_v1_open_loop_80ep_seed9903_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003/collection_summary.json)
- [`paired_v2_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/track_a_controller_consistent/track_a_c600/evaluations/track_a_c600_objective_20ep/paired_v2_summary.json)
- [`paired_v2_metadata.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/track_a_controller_consistent/track_a_c600/evaluations/track_a_c600_objective_20ep/paired_v2_metadata.json)

### 2. Polygon

**Collection**

最新 collection_summary 记录显示 success/failure = 38/42，eligible episodes = 80，raw/eligible samples = 6359/6359，eligible_contact_fraction = 0.321120，collection seed = 9904，split seed = 4151369402。trajectory family counts 与 circle 一样，五类各 16 条。

**Training**

模型元数据记录 frozen DINOv3 backbone，head hidden_dim = 32，output_dim = 2，train_seed = 378710538，epochs = 10，lr = 0.01，augmentation_mode = none，reference_controller_id = track_a_c600。

**Paired screening**

最新 paired_v2_summary 显示 baseline success rate = 0.80，residual success rate = 0.65；baseline mean max contact force = 138.4784 N，residual mean max contact force = 151.2724 N，mean force delta residual - baseline = +12.7939 N。

**来源**

- [`collection_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/formal_scene_only_from_old_circle_recipe/datasets/polygon_circle_logic_v1/polygon_circle_logic_v1_open_loop_80ep_seed9904_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003/collection_summary.json)
- [`polygon_only_frozen_dinov3_noaug.npz`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/polygon/models/polygon_only_frozen_dinov3_noaug.npz)
- [`paired_v2_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/polygon/evaluations/paired_v2_summary.json)
- [`paired_v2_metadata.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/polygon/evaluations/paired_v2_metadata.json)

### 3. Star

**Collection**

最新 collection_summary 记录显示 success/failure = 30/50，eligible episodes = 80，raw/eligible samples = 6470/6470，eligible_contact_fraction = 0.373570，collection seed = 9905，split seed = 3274277256。trajectory family counts 同样是五类各 16 条。

**Training**

模型元数据记录 frozen DINOv3 backbone，head hidden_dim = 32，output_dim = 3，train_seed = 378710538，epochs = 10，lr = 0.01，augmentation_mode = none，reference_controller_id = track_a_c600。

**Paired screening**

最新 paired_v2_summary 显示 baseline success rate = 0.30，residual success rate = 0.40；baseline mean max contact force = 111.7040 N，residual mean max contact force = 112.6610 N，mean force delta residual - baseline = +0.9570 N。

**来源**

- [`collection_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/formal_scene_only_from_old_circle_recipe/datasets/star_circle_logic_v1/star_circle_logic_v1_open_loop_80ep_seed9905_circle_calibrated_v1_global_hole_fixed_contact_light_clearance_m0p0003/collection_summary.json)
- [`star_only_frozen_dinov3_noaug.npz`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/star/models/star_only_frozen_dinov3_noaug.npz)
- [`paired_v2_summary.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/star/evaluations/paired_v2_summary.json)
- [`paired_v2_metadata.json`](/Users/lyra/Desktop/MasterThesis/stiffness_copilot_mujoco/artifacts/scene_only_dinov3_noaug_thread5_20260623/scene_only/star/evaluations/paired_v2_metadata.json)

## 三、方法一致性核对

**Collection / screening**

三组实验都围绕同一个 controller 体系展开，collection controller、training reference controller 和 paired baseline controller 均为 track_a_c600。paired screening 统一使用 native renderer、20 个 episode、paired seed = 9400，且 smoothing 始终开启，smoothing method = diagonal_ema，smoothing_alpha = 0.2，policy_update_period_steps = 6。

**Training**

polygon 与 star 的训练脚本显示同一套 frozen DINOv3 训练超参：train_seed = 378710538，epochs = 10，lr = 0.01，head_hidden_dim = 32，feature_batch_size = 16，augmentation_mode = none。circle 主结果文档也明确写出了相同的 controller-consistent pipeline 和相同的 paired protocol。

**Scene-specific only**

真正不同的部分是几何结构、residual contract / output_dim，以及由此带来的 collection 统计和 paired screening 结果。也就是说，这三组可以视为“同一方法骨架下的场景差异实验”，而不是三套不同的训练管线。

## 四、结论

当前最新记录的总体判断：

- circle 仍然是三者里唯一一个同时体现出成功率提升和接触力下降的场景
- polygon 的最新记录中 residual 使成功率下降且平均接触力上升
- star 的最新记录中 residual 成功率略升，但平均接触力也上升

如果后续要做论文或汇报口径，建议明确注明 polygon / star 的 latest files 是 2026-06-26，而 circle 的 latest documented main result 仍是 2026-06-23。
