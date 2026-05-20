from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stiffness_copilot_mujoco.learning.residual_dataset import validate_residual_dataset
from stiffness_copilot_mujoco.learning.residual_stiffness import BaseStiffnessSpec, save_residual_policy
from stiffness_copilot_mujoco.sim.scene import ROOT


DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "models" / "residual_bc"


def _standardize(train: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (value - mean) / std, mean, std


def train_residual_bc(
    dataset: Path,
    output: Path,
    *,
    epochs: int = 80,
    hidden_dim: int = 64,
    lr: float = 0.01,
    seed: int = 0,
) -> dict:
    metadata = validate_residual_dataset(dataset)
    rng = np.random.default_rng(seed)
    with np.load(dataset, allow_pickle=False) as data:
        x = data["task_state"].astype(np.float64)
        y = data["residual_group_target"].astype(np.float64)
        episode_id = data["episode_id"].astype(np.int64)

    episodes = rng.permutation(np.unique(episode_id))
    split = max(1, int(0.8 * len(episodes)))
    train_episodes = episodes[:split]
    val_episodes = episodes[split:] if split < len(episodes) else episodes[:1]
    train_idx = np.flatnonzero(np.isin(episode_id, train_episodes))
    val_idx = np.flatnonzero(np.isin(episode_id, val_episodes))
    x_train_raw, y_train_raw = x[train_idx], y[train_idx]
    x_val_raw, y_val_raw = x[val_idx], y[val_idx]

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
        diff = pred - y_train
        train_loss = float(np.mean(diff**2))
        grad_pred = 2.0 * diff / diff.size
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
        val_loss = float(np.mean((val_pred - y_val) ** 2))
        history.append((epoch, train_loss, val_loss))
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

    base_spec = BaseStiffnessSpec.from_metadata(metadata["base_stiffness_spec"])
    train_metadata = {
        "schema_version": "residual_bc_policy_v1",
        "dataset": str(dataset),
        "scene": metadata["scene"],
        "difficulty": metadata.get("difficulty", "unknown"),
        "base_profile": metadata["base_profile"],
        "input_dim": int(input_dim),
        "target_dim": int(output_dim),
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "lr": lr,
        "seed": seed,
    }
    save_residual_policy(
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
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not np.isfinite(history[-1][1]) or history[-1][1] > history[0][1]:
        raise RuntimeError("Training loss did not decrease.")
    return result


__all__ = ["DEFAULT_OUTPUT_ROOT", "train_residual_bc"]
