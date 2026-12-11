from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec  # noqa: E402
from stiffness_copilot_mujoco.learning.frozen_train_val_split import load_frozen_train_val_split  # noqa: E402
from stiffness_copilot_mujoco.learning.vision_residual_dataset import (  # noqa: E402
    VISION_INPUT_MODES,
    load_vision_residual_dataset,
)
from stiffness_copilot_mujoco.learning.vision_residual_stiffness import (  # noqa: E402
    LINEAR_OR_MLP_V1_HEAD_TYPE,
    VisionEncoderSpec,
    VisionResidualBCPolicy,
    describe_residual_policy_contract,
    load_image_only_residual_bc_policy,
    save_vision_residual_policy,
    train_head_with_adam,
)
from stiffness_copilot_mujoco.controllers.track_a_controllers import (  # noqa: E402
    DEFAULT_TRACK_A_CONTROLLERS_YAML,
    load_track_a_controller_runtime,
)


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "models" / "vision_residual_bc"
METHOD_NAME = "image_only_residual_bc"
RESIDUAL_BOUND = 0.35


def _train_val_episode_ids(dataset, *, split_file: Path | None = None, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if split_file is not None:
        split = load_frozen_train_val_split(split_file)
        if split.dataset_path and str(split.dataset_path) != str(dataset.metadata.get("dataset_path") or dataset.metadata.get("dataset") or split.dataset_path):
            raise ValueError(
                f"Frozen split dataset path {split.dataset_path!r} does not match the loaded dataset provenance."
            )
        return split.train_episode_ids, split.val_episode_ids
    if dataset.train_episode_ids is not None and dataset.val_episode_ids is not None:
        return dataset.train_episode_ids, dataset.val_episode_ids
    rng = np.random.default_rng(int(seed if seed is not None else dataset.metadata.get("seed", 0)))
    episodes = rng.permutation(np.unique(dataset.episode_id))
    split = max(1, int(round(0.8 * len(episodes))))
    train = episodes[:split]
    val = episodes[split:] if split < len(episodes) else episodes[:1]
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def _features_for_mode(dataset, *, input_mode: str, encoder: VisionEncoderSpec | None, batch_size: int = 16) -> np.ndarray:
    if input_mode == "image_only":
        if dataset.task_state is not None:
            raise ValueError("image_only residual BC must not use task_state features.")
        if dataset.rgb_images is None:
            raise ValueError("rgb_images are required for image inputs.")
        if encoder is None:
            raise ValueError("Encoder is required for image inputs.")
        return encoder.encode(dataset.rgb_images, batch_size=batch_size)

    parts: list[np.ndarray] = []
    if input_mode != "state_only":
        if dataset.rgb_images is None:
            raise ValueError("rgb_images are required for image inputs.")
        if encoder is None:
            raise ValueError("Encoder is required for image inputs.")
        parts.append(encoder.encode(dataset.rgb_images, batch_size=batch_size))
    if input_mode != "image_only":
        if dataset.task_state is None:
            raise ValueError("task_state is required for state inputs.")
        parts.append(np.asarray(dataset.task_state, dtype=np.float32))
    return np.concatenate(parts, axis=1)


def default_output_for_dataset(dataset: Path, *, input_mode: str) -> Path:
    try:
        with np.load(dataset, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
        setting_id = metadata.get("setting_id", metadata.get("scene", "unknown"))
        episodes = metadata.get("num_episodes", "unknown")
        camera_name = metadata.get("rgb_camera_name") or "vision"
        profile_name = metadata.get("collection_controller_id") or metadata.get("reference_controller_id") or metadata.get("profile_name")
        contact_condition_name = metadata.get("contact_condition_name")
        profile_suffix = ""
        if profile_name:
            profile_suffix = f"_{profile_name}"
            if contact_condition_name:
                profile_suffix += f"_{contact_condition_name}"
        if input_mode == "image_only":
            return DEFAULT_OUTPUT_ROOT / f"{setting_id}{profile_suffix}_{episodes}ep_{camera_name}_image_only_residual_bc_policy.npz"
        return DEFAULT_OUTPUT_ROOT / f"{setting_id}{profile_suffix}_{episodes}ep_{camera_name}_{input_mode}_policy.npz"
    except Exception:
        if input_mode == "image_only":
            return DEFAULT_OUTPUT_ROOT / "image_only_residual_bc_policy.npz"
        return DEFAULT_OUTPUT_ROOT / f"vision_residual_bc_{input_mode}.npz"


def train_vision_residual_bc(
    dataset: Path,
    output: Path,
    *,
    input_mode: str = "image_only",
    camera_name: str = "eye_in_hand_rgb",
    image_width: int = 128,
    image_height: int = 128,
    epochs: int = 20,
    validation_patience: int = 5,
    seed: int = 0,
    split_file: Path | None = None,
    hidden_dim: int = 32,
    lr: float = 0.01,
    controller_id: str | None = None,
    controllers_yaml: Path = DEFAULT_TRACK_A_CONTROLLERS_YAML,
    allow_debug_fallback_rendered_dataset: bool = False,
) -> dict:
    if input_mode not in VISION_INPUT_MODES:
        raise ValueError(f"input_mode must be one of {VISION_INPUT_MODES}.")
    dataset_obj = load_vision_residual_dataset(
        dataset,
        input_mode=input_mode,
        require_native_renderer=not allow_debug_fallback_rendered_dataset,
    )
    train_episode_ids, val_episode_ids = _train_val_episode_ids(dataset_obj, split_file=split_file, seed=seed)
    train_idx = np.flatnonzero(np.isin(dataset_obj.episode_id, train_episode_ids))
    val_idx = np.flatnonzero(np.isin(dataset_obj.episode_id, val_episode_ids))
    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError("Dataset split produced an empty train or validation set.")
    if input_mode == "image_only" and dataset_obj.task_state is not None:
        raise ValueError("image_only residual BC must not load task_state into the model input.")
    renderer_mode = dataset_obj.metadata.get("renderer_mode")
    fallback_used = bool(dataset_obj.metadata.get("fallback_used", False) or renderer_mode != "mujoco_native")
    if input_mode != "state_only" and not allow_debug_fallback_rendered_dataset:
        if renderer_mode != "mujoco_native" or fallback_used:
            raise ValueError(
                "image_only residual BC training requires a native-rendered dataset. "
                "Fallback-rendered datasets are legacy debug only."
            )

    collection_controller_id = str(dataset_obj.metadata.get("collection_controller_id") or dataset_obj.metadata.get("base_profile") or "")
    if not collection_controller_id:
        raise ValueError("Residual BC training dataset is missing 'collection_controller_id'.")
    collection_scenario_id = dataset_obj.metadata.get("scenario_id")
    dataset_controllers_yaml = dataset_obj.metadata.get("controllers_yaml")
    if dataset_controllers_yaml is not None and str(dataset_controllers_yaml) != str(controllers_yaml):
        raise ValueError(
            f"Training controllers_yaml {controllers_yaml!s} does not match dataset controllers_yaml {dataset_controllers_yaml!r}."
        )
    selected_controller_id = controller_id or collection_controller_id
    if controller_id is not None and controller_id != collection_controller_id:
        raise ValueError(
            f"Training controller_id {controller_id!r} does not match dataset collection_controller_id {collection_controller_id!r}."
        )
    gain_config = Path(dataset_obj.metadata.get("gain_config") or (ROOT / "configs" / "controllers" / "fixed_impedance.yaml"))
    controller_entry, selected_profile, gains = load_track_a_controller_runtime(
        selected_controller_id,
        controllers_yaml=controllers_yaml,
        gain_config=gain_config,
    )
    collection_controller_matrix = np.asarray(dataset_obj.metadata.get("collection_stiffness_matrix"), dtype=float)
    if collection_controller_matrix.shape != (3, 3):
        raise ValueError("Dataset metadata field 'collection_stiffness_matrix' must have shape (3, 3).")
    if not np.allclose(collection_controller_matrix, controller_entry.position_stiffness_matrix, atol=1e-9, rtol=0.0):
        raise ValueError(
            "Dataset collection stiffness matrix does not match the selected controller registry entry."
        )
    base_spec = BaseStiffnessSpec.from_matrix(
        controller_entry.position_stiffness_matrix,
        active_groups=tuple(tuple(int(idx) for idx in group) for group in dataset_obj.metadata["base_stiffness_spec"]["active_groups"]),
        active_group_names=tuple(str(name) for name in dataset_obj.metadata["base_stiffness_spec"]["active_group_names"]),
        residual_bound=float(np.asarray(dataset_obj.metadata["base_stiffness_spec"]["residual_bounds"], dtype=float).max()),
    )
    contract = describe_residual_policy_contract(base_spec)

    encoder = None
    if input_mode != "state_only":
        encoder = VisionEncoderSpec.random(
            seed=seed,
            conv_channels=(8, 16, 16),
            kernel_size=3,
            stride=2,
            padding=1,
        )
    train_features = _features_for_mode(
        dataset_obj,
        input_mode=input_mode,
        encoder=encoder,
    )[train_idx]
    val_features = _features_for_mode(
        dataset_obj,
        input_mode=input_mode,
        encoder=encoder,
    )[val_idx]
    y_train_raw = dataset_obj.residual_group_target[train_idx].astype(np.float32)
    y_val_raw = dataset_obj.residual_group_target[val_idx].astype(np.float32)
    if y_train_raw.shape[1] != len(base_spec.active_groups) or y_val_raw.shape[1] != len(base_spec.active_groups):
        raise ValueError("Residual target dimensionality must match the active residual groups in base_stiffness_spec.")
    x_mean = train_features.mean(axis=0)
    x_std = train_features.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    y_mean = y_train_raw.mean(axis=0)
    y_std = y_train_raw.std(axis=0)
    y_std[y_std < 1e-8] = 1.0
    train_x_norm = (train_features - x_mean) / x_std
    val_x_norm = (val_features - x_mean) / x_std
    train_y_norm = (y_train_raw - y_mean) / y_std
    val_y_norm = (y_val_raw - y_mean) / y_std

    head, history, head_summary = train_head_with_adam(
        train_x_norm,
        train_y_norm,
        head_type=LINEAR_OR_MLP_V1_HEAD_TYPE,
        hidden_dim=hidden_dim,
        epochs=epochs,
        lr=lr,
        seed=seed,
        validation_patience=validation_patience,
        x_val=val_x_norm,
        y_val=val_y_norm,
        y_mean=y_mean,
        y_std=y_std,
        residual_bound=RESIDUAL_BOUND,
    )
    train_split = {
        "train_episode_ids": train_episode_ids.astype(int).tolist(),
        "val_episode_ids": val_episode_ids.astype(int).tolist(),
        "train_samples": int(train_idx.size),
        "val_samples": int(val_idx.size),
    }
    architecture = {
        "encoder": {
            "type": "small_cnn",
            "conv_channels": [8, 16, 16] if encoder is not None else [],
            "kernel_size": 3 if encoder is not None else None,
            "stride": 2 if encoder is not None else None,
            "padding": 1 if encoder is not None else None,
            "output_channels": int(encoder.output_channels) if encoder is not None else 0,
        },
        "head": {
            "type": "mlp",
            "hidden_dim": hidden_dim,
            "output_dim": int(y_train_raw.shape[1]),
            "activation": "relu",
        },
    }
    debug_fallback_training = bool(allow_debug_fallback_rendered_dataset and (renderer_mode != "mujoco_native" or fallback_used))
    train_metadata = {
        "method_name": METHOD_NAME,
        "schema_version": "vision_residual_bc_policy_v2",
        "dataset": str(dataset),
        "dataset_path": str(dataset),
        "scene": dataset_obj.metadata.get("scene"),
        "setting_id": dataset_obj.metadata.get("setting_id") or dataset_obj.metadata.get("difficulty", "unknown"),
        "collection_seed": dataset_obj.metadata.get("collection_seed"),
        "controllers_yaml": str(controllers_yaml),
        "scenario_id": collection_scenario_id,
        "collection_controller_id": collection_controller_id,
        "collection_stiffness_matrix": collection_controller_matrix.tolist(),
        "reference_controller_id": selected_controller_id,
        "reference_stiffness_matrix": controller_entry.position_stiffness_matrix.tolist(),
        "reference_controller_profile": selected_profile,
        "controller_policy_consistency_passed": True,
        "profile_name": dataset_obj.metadata.get("profile_name"),
        "contact_condition_name": dataset_obj.metadata.get("contact_condition_name"),
        "hole_xy_offset_semantics": dataset_obj.metadata.get("hole_xy_offset_semantics"),
        "hole_xy_offset_units": dataset_obj.metadata.get("hole_xy_offset_units"),
        "hole_xy_offset_distribution": dataset_obj.metadata.get("hole_xy_offset_distribution"),
        "trajectory_follows_randomized_hole": dataset_obj.metadata.get("trajectory_follows_randomized_hole"),
        "contact_generation_parameters_fixed": dataset_obj.metadata.get("contact_generation_parameters_fixed"),
        "fixed_hole_yaw_offset": dataset_obj.metadata.get("fixed_hole_yaw_offset"),
        "fixed_teleop_noise_xy_amplitude": dataset_obj.metadata.get("fixed_teleop_noise_xy_amplitude"),
        "fixed_teleop_noise_cycles": dataset_obj.metadata.get("fixed_teleop_noise_cycles"),
        "fixed_teleop_noise_phase_x": dataset_obj.metadata.get("fixed_teleop_noise_phase_x"),
        "fixed_teleop_noise_phase_y": dataset_obj.metadata.get("fixed_teleop_noise_phase_y"),
        "fixed_clearance_delta": dataset_obj.metadata.get("fixed_clearance_delta"),
        "fixed_friction_scale": dataset_obj.metadata.get("fixed_friction_scale"),
        "fixed_peg_tilt_x": dataset_obj.metadata.get("fixed_peg_tilt_x"),
        "fixed_peg_tilt_y": dataset_obj.metadata.get("fixed_peg_tilt_y"),
        "native_launcher_required": dataset_obj.metadata.get("native_launcher_required"),
        "legacy_field_mapping": dataset_obj.metadata.get("legacy_field_mapping"),
        "input_mode": input_mode,
        "camera_name": camera_name,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "image_resolution": [int(image_width), int(image_height)],
        "renderer_mode": renderer_mode,
        "fallback_used": fallback_used,
        "eye_in_hand_camera_pose_version": dataset_obj.metadata.get("eye_in_hand_camera_pose_version"),
        "eye_in_hand_camera_canonical": dataset_obj.metadata.get("eye_in_hand_camera_canonical"),
        "eye_in_hand_camera_name": dataset_obj.metadata.get("eye_in_hand_camera_name"),
        "eye_in_hand_camera_attachment_parent": dataset_obj.metadata.get("eye_in_hand_camera_attachment_parent"),
        "eye_in_hand_camera_mount_type": dataset_obj.metadata.get("eye_in_hand_camera_mount_type"),
        "eye_in_hand_camera_pose": dataset_obj.metadata.get("eye_in_hand_camera_pose"),
        "backbone_type": "small_cnn_trainable",
        "backbone_frozen": False,
        "stiffness_representation": "full_spd_matrix",
        "residual_parameterization": contract["residual_parameterization"],
        "residual_affects": list(contract["residual_affects"]),
        "residual_unaffected": list(contract["residual_unaffected"]),
        "smoothing_required": True,
        "samples": int(dataset_obj.sample_count),
        "train_samples": int(train_idx.size),
        "val_samples": int(val_idx.size),
        "train_episodes": int(train_episode_ids.size),
        "val_episodes": int(val_episode_ids.size),
        "train_validation_split": train_split,
        "feature_dim": int(train_features.shape[1]),
        "target_dim": int(y_train_raw.shape[1]),
        "output_space": contract["output_space"],
        "output_dim": int(y_train_raw.shape[1]),
        "residual_bound": RESIDUAL_BOUND,
        "is_residual_policy": True,
        "is_full_stiffness_policy": False,
        "uses_task_state_input": False,
        "uses_contact_force_input": False,
        "uses_clearance_input": False,
        "uses_trajectory_phase_input": False,
        "debug_fallback_training": debug_fallback_training,
        "not_for_method_claim": debug_fallback_training,
        "provenance": {
            "paper_specified": [
                "wrist_rgb_observation",
                "simulation_privileged_label_construction",
                "image_conditioned_stiffness_policy_philosophy",
            ],
            "project_adapted": [
                "residual_policy_formulation",
                f"{contract['output_space']}_output",
                "lightweight_cnn_encoder",
                "existing_residual_safety_path",
            ],
        },
        "architecture": architecture,
        "seed": seed,
        "train_seed": seed,
        "split_seed": None if split_file is None else load_frozen_train_val_split(split_file).split_seed,
        "train_split_path": None if split_file is None else str(split_file),
        "epochs": int(len(history)),
        "requested_epochs": epochs,
        "validation_patience": validation_patience,
        "hidden_dim": hidden_dim,
        "lr": lr,
        "history": history,
        "encoder_spec": encoder.to_metadata() if encoder is not None else None,
        "diagnostic_fields_available": {
            "sample_step": dataset_obj.sample_step is not None,
            "phase_id": dataset_obj.phase_id is not None,
            "trajectory_family_id": dataset_obj.trajectory_family_id is not None,
            "trajectory_parameters": dataset_obj.trajectory_parameters is not None,
            "contact_force_world": dataset_obj.contact_force_world is not None,
        },
    }
    save_vision_residual_policy(
        output,
        input_mode=input_mode,
        encoder=encoder,
        head=head,
        head_type=head_summary["head_type"],
        head_hidden_dims=tuple(head_summary["head_hidden_dims"]),
        head_dropout=float(head_summary["head_dropout"]),
        head_activation=str(head_summary["head_activation"]),
        output_bounding=str(head_summary["output_bounding"]),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        base_spec=base_spec,
        metadata=train_metadata,
    )
    policy = load_image_only_residual_bc_policy(output)
    sample_idx = int(train_idx[0])
    sample_state = dataset_obj.task_state[sample_idx] if dataset_obj.task_state is not None else None
    sample_image = dataset_obj.rgb_images[sample_idx] if dataset_obj.rgb_images is not None else None
    matrix, theta, theta_delta, bounded = policy.predict(task_state=sample_state, rgb_images=sample_image)
    if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(theta)) and np.all(np.isfinite(theta_delta)) and np.all(np.isfinite(bounded))):
        raise RuntimeError("Loaded vision policy produced non-finite predictions.")
    if np.any(np.abs(bounded) > base_spec.residual_bounds[None, :] + 1e-6):
        raise RuntimeError("Loaded vision policy exceeded residual bounds.")

    result = {
        "dataset": str(dataset),
        "output": str(output),
        "input_mode": input_mode,
        "samples": int(dataset_obj.sample_count),
        "train_samples": int(train_idx.size),
        "val_samples": int(val_idx.size),
        "train_episodes": int(train_episode_ids.size),
        "val_episodes": int(val_episode_ids.size),
        "feature_dim": int(train_features.shape[1]),
        "target_dim": int(y_train_raw.shape[1]),
        "initial_train_loss": float(history[0][1]),
        "final_train_loss": float(history[-1][1]),
        "final_val_loss": float(history[-1][2]),
        "epochs_ran": int(len(history)),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not np.isfinite(history[-1][1]) or history[-1][1] > history[0][1]:
        raise RuntimeError("Training loss did not decrease.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a small image-conditioned residual BC smoke model.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--input-mode", choices=VISION_INPUT_MODES, default="image_only")
    parser.add_argument("--camera-name", type=str, default="eye_in_hand_rgb")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--validation-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None, help="Legacy alias for --train-seed.")
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--controller-id", type=str, default=None)
    parser.add_argument("--controllers-yaml", type=Path, default=DEFAULT_TRACK_A_CONTROLLERS_YAML)
    parser.add_argument("--allow-debug-fallback-rendered-dataset", action="store_true")
    args = parser.parse_args(argv)
    output = args.output or default_output_for_dataset(args.dataset, input_mode=args.input_mode)
    train_seed = args.train_seed if args.train_seed is not None else (args.seed if args.seed is not None else 0)
    train_vision_residual_bc(
        args.dataset,
        output,
        input_mode=args.input_mode,
        camera_name=args.camera_name,
        image_width=args.image_width,
        image_height=args.image_height,
        epochs=args.epochs,
        validation_patience=args.validation_patience,
        seed=train_seed,
        split_file=args.split_file,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        controller_id=args.controller_id,
        controllers_yaml=args.controllers_yaml,
        allow_debug_fallback_rendered_dataset=args.allow_debug_fallback_rendered_dataset,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
