from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stiffness_copilot_mujoco.learning.augmented_residual_stiffness import (  # noqa: E402
    AUGMENTED_OBS_KEY,
    save_augmented_residual_policy,
)
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec  # noqa: E402
from stiffness_copilot_mujoco.learning.residual_training import _loss_and_grad, _sample_weights, _standardize  # noqa: E402


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "models" / "residual_bc_augmented"


def default_output_for_dataset(dataset: Path, *, run_name_suffix: str | None = None) -> Path:
    try:
        with np.load(dataset, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
        scene = metadata.get("scene", "unknown")
        setting_id = metadata.get("setting_id") or metadata.get("difficulty", "unknown")
        episodes = metadata.get("num_episodes", "unknown")
        history_steps = metadata.get("history_steps", "unknown")
        suffix = f"_{run_name_suffix}" if run_name_suffix else ""
        return DEFAULT_OUTPUT_ROOT / f"{setting_id}_{episodes}ep_history{history_steps}{suffix}_policy.npz"
    except Exception:
        suffix = f"_{run_name_suffix}" if run_name_suffix else ""
        return DEFAULT_OUTPUT_ROOT / f"augmented_residual_bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}{suffix}.npz"


def train_augmented_residual_bc(
    dataset: Path,
    output: Path,
    *,
    epochs: int = 80,
    hidden_dim: int = 64,
    lr: float = 0.01,
    seed: int = 0,
    loss: str = "mse",
    huber_delta: float = 1.0,
    contact_weight: float = 0.0,
    force_weight: float = 0.0,
    insert_weight: float = 0.0,
    free_delta_penalty: float = 0.0,
) -> dict:
    rng = np.random.default_rng(seed)
    with np.load(dataset, allow_pickle=False) as data:
        if AUGMENTED_OBS_KEY not in data.files:
            raise ValueError(f"{dataset} is missing {AUGMENTED_OBS_KEY}; build it with build_augmented_residual_bc_dataset.py.")
        metadata = json.loads(str(data["metadata"]))
        x = data[AUGMENTED_OBS_KEY].astype(np.float64)
        y = data["residual_group_target"].astype(np.float64)
        episode_id = data["episode_id"].astype(np.int64)
        contact_state = data["contact_state"].astype(np.float64)
        contact_force_world = data["contact_force_world"].astype(np.float64)
        action = data["action"].astype(np.float64)

    episodes = rng.permutation(np.unique(episode_id))
    split = max(1, int(0.8 * len(episodes)))
    train_episodes = episodes[:split]
    val_episodes = episodes[split:] if split < len(episodes) else episodes[:1]
    train_idx = np.flatnonzero(np.isin(episode_id, train_episodes))
    val_idx = np.flatnonzero(np.isin(episode_id, val_episodes))
    x_train_raw, y_train_raw = x[train_idx], y[train_idx]
    x_val_raw, y_val_raw = x[val_idx], y[val_idx]
    train_weight, train_contact = _sample_weights(
        contact_state=contact_state,
        contact_force_world=contact_force_world,
        action=action,
        train_idx=train_idx,
        value_idx=train_idx,
        contact_weight=contact_weight,
        force_weight=force_weight,
        insert_weight=insert_weight,
    )
    val_weight, val_contact = _sample_weights(
        contact_state=contact_state,
        contact_force_world=contact_force_world,
        action=action,
        train_idx=train_idx,
        value_idx=val_idx,
        contact_weight=contact_weight,
        force_weight=force_weight,
        insert_weight=insert_weight,
    )

    x_train, x_mean, x_std = _standardize(x_train_raw, x_train_raw)
    x_val = (x_val_raw - x_mean) / x_std
    y_train, y_mean, y_std = _standardize(y_train_raw, y_train_raw)
    y_val = (y_val_raw - y_mean) / y_std

    input_dim = x_train.shape[1]
    output_dim = y_train.shape[1]
    w1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
    b1 = np.zeros(hidden_dim, dtype=float)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, output_dim))
    b2 = np.zeros(output_dim, dtype=float)
    moments = {name: np.zeros_like(value) for name, value in {"w1": w1, "b1": b1, "w2": w2, "b2": b2}.items()}
    velocities = {name: np.zeros_like(value) for name, value in {"w1": w1, "b1": b1, "w2": w2, "b2": b2}.items()}
    params = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(xv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0.0, xv @ w1 + b1)
        return hidden, hidden @ w2 + b2

    history = []
    for epoch in range(1, epochs + 1):
        hidden, pred = forward(x_train)
        train_loss, grad_pred = _loss_and_grad(
            pred,
            y_train,
            sample_weight=train_weight,
            loss=loss,
            huber_delta=huber_delta,
            y_mean=y_mean,
            y_std=y_std,
            free_mask=~train_contact,
            free_delta_penalty=free_delta_penalty,
        )
        grad_w2 = hidden.T @ grad_pred
        grad_b2 = grad_pred.sum(axis=0)
        grad_hidden = grad_pred @ w2.T
        grad_hidden[hidden <= 0.0] = 0.0
        grad_w1 = x_train.T @ grad_hidden
        grad_b1 = grad_hidden.sum(axis=0)
        for grad, name in ((grad_w1, "w1"), (grad_b1, "b1"), (grad_w2, "w2"), (grad_b2, "b2")):
            moments[name][:] = beta1 * moments[name] + (1.0 - beta1) * grad
            velocities[name][:] = beta2 * velocities[name] + (1.0 - beta2) * (grad**2)
            mhat = moments[name] / (1.0 - beta1**epoch)
            vhat = velocities[name] / (1.0 - beta2**epoch)
            params[name][:] -= lr * mhat / (np.sqrt(vhat) + eps)
        _, val_pred = forward(x_val)
        val_loss, _ = _loss_and_grad(
            val_pred,
            y_val,
            sample_weight=val_weight,
            loss=loss,
            huber_delta=huber_delta,
            y_mean=y_mean,
            y_std=y_std,
            free_mask=~val_contact,
            free_delta_penalty=free_delta_penalty,
        )
        history.append((epoch, train_loss, val_loss))
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

    base_spec = BaseStiffnessSpec.from_metadata(metadata["base_stiffness_spec"])
    train_metadata = {
        "dataset": str(dataset),
        "source_dataset": metadata.get("source_dataset"),
        "scene": metadata["scene"],
        "setting_id": metadata.get("setting_id") or metadata.get("difficulty", "unknown"),
        "base_profile": metadata["base_profile"],
        "input_dim": int(input_dim),
        "target_dim": int(output_dim),
        "source_task_state_dim": int(metadata.get("source_task_state_dim", 8)),
        "augmented_obs_dim": int(input_dim),
        "history_steps": int(metadata.get("history_steps", 5)),
        "feature_set": metadata.get("feature_set", []),
        "previous_residual_training_source": metadata.get("previous_residual_training_source", "residual_group_target"),
        "previous_residual_deployment_source": "previous_policy_output",
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "lr": lr,
        "seed": seed,
        "loss": loss,
        "huber_delta": huber_delta,
        "contact_weight": contact_weight,
        "force_weight": force_weight,
        "insert_weight": insert_weight,
        "free_delta_penalty": free_delta_penalty,
    }
    save_augmented_residual_policy(
        output,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        history=np.asarray(history, dtype=float),
        base_spec=base_spec,
        metadata=train_metadata,
    )
    result = {
        "dataset": str(dataset),
        "output": str(output),
        "samples": int(x.shape[0]),
        "train_episodes": int(len(train_episodes)),
        "val_episodes": int(len(val_episodes)),
        "input_dim": int(input_dim),
        "target_dim": int(output_dim),
        "initial_train_loss": history[0][1],
        "final_train_loss": history[-1][1],
        "final_val_loss": history[-1][2],
        "loss": loss,
        "contact_weight": contact_weight,
        "force_weight": force_weight,
        "insert_weight": insert_weight,
        "free_delta_penalty": free_delta_penalty,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not np.isfinite(history[-1][1]) or history[-1][1] > history[0][1]:
        raise RuntimeError("Training loss did not decrease.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train temporal/contact-aware augmented residual BC policy.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss", choices=("mse", "huber"), default="mse")
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--contact-weight", type=float, default=0.0)
    parser.add_argument("--force-weight", type=float, default=0.0)
    parser.add_argument("--insert-weight", type=float, default=0.0)
    parser.add_argument("--free-delta-penalty", type=float, default=0.0)
    parser.add_argument("--run-name-suffix", type=str, default=None)
    args = parser.parse_args(argv)
    output = args.output or default_output_for_dataset(args.dataset, run_name_suffix=args.run_name_suffix)
    train_augmented_residual_bc(
        args.dataset,
        output,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        seed=args.seed,
        loss=args.loss,
        huber_delta=args.huber_delta,
        contact_weight=args.contact_weight,
        force_weight=args.force_weight,
        insert_weight=args.insert_weight,
        free_delta_penalty=args.free_delta_penalty,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
