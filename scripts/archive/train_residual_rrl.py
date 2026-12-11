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

from stiffness_copilot_mujoco.learning.residual_rrl import (  # noqa: E402
    POLICY_MODES,
    ResidualActorCriticPolicy,
    save_actor_critic_checkpoint,
    save_residual_rrl_policy,
)
from stiffness_copilot_mujoco.learning.residual_stiffness import ResidualSPDStiffnessPolicy  # noqa: E402
from stiffness_copilot_mujoco.rl.residual_insertion_env import ResidualInsertionEnv, ResidualRRLRewardConfig  # noqa: E402
from stiffness_copilot_mujoco.robustness import RobustnessPreset, get_robustness_preset, sample_robustness_perturbations  # noqa: E402
from stiffness_copilot_mujoco.rollouts.fixed_impedance import RolloutConfig  # noqa: E402
from stiffness_copilot_mujoco.scenes import get_scene_spec, scene_names  # noqa: E402


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("train_residual_rrl.py requires torch. Install the project dependencies first.") from exc
    return torch


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def compute_gae(
    *,
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float64)
    last_gae = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        next_nonterminal = 1.0 - float(dones[idx])
        next_values = next_value if idx == len(rewards) - 1 else values[idx + 1]
        delta = rewards[idx] + gamma * next_values * next_nonterminal - values[idx]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[idx] = last_gae
    returns = advantages + values
    return advantages, returns


def deterministic_eval(
    *,
    policy: ResidualActorCriticPolicy,
    bc_policy: ResidualSPDStiffnessPolicy,
    scene: str,
    robustness_preset: RobustnessPreset,
    seed: int,
    episodes: int,
    rollout_config: RolloutConfig,
    base_profile: str,
    control_stride: int,
    reward_config: ResidualRRLRewardConfig,
) -> dict[str, float]:
    perturbations = sample_robustness_perturbations(
        scene=scene,
        episodes=episodes,
        seed=seed,
        preset=robustness_preset,
    )
    successes: list[float] = []
    max_forces: list[float] = []
    rewards: list[float] = []
    for episode_id, perturbation in enumerate(perturbations):
        env = ResidualInsertionEnv(
            scene_config=rollout_config.config_path,
            gain_config=rollout_config.gain_config_path,
            base_profile=base_profile,
            bc_policy=bc_policy,
            base_spec=bc_policy.base_spec,
            rollout_config=rollout_config,
            control_stride=control_stride,
            reward_config=reward_config,
        )
        obs = env.reset(seed=seed, perturbation=perturbation, episode_id=episode_id)
        done = False
        while not done:
            bc_action = bc_policy.predict(obs)[3]
            action = policy.deterministic_action_np(obs, bc_action=bc_action)
            obs, _, done, _ = env.step(action)
        summary = env.episode_summary_info()
        successes.append(float(summary["completion_like"]))
        max_forces.append(float(summary["max_normal_force"]))
        rewards.append(float(summary["reward_sum"]))
        env.close()
    return {
        "eval_success_rate": float(np.mean(successes)),
        "eval_mean_max_normal_force": float(np.mean(max_forces)),
        "eval_p95_max_normal_force": float(np.percentile(max_forces, 95.0)),
        "eval_p99_max_normal_force": float(np.percentile(max_forces, 99.0)),
        "eval_max_normal_force": float(np.max(max_forces)),
        "eval_mean_reward_sum": float(np.mean(rewards)),
    }


def reward_config_from_args(args: argparse.Namespace) -> ResidualRRLRewardConfig:
    return ResidualRRLRewardConfig(
        force_weight=args.force_weight,
        force_clip=args.force_clip,
        force_tail_weight=args.force_tail_weight,
        safe_force_threshold=args.safe_force_threshold,
        tail_force_threshold=args.tail_force_threshold,
        tail_quadratic_weight=args.tail_quadratic_weight,
        catastrophic_force_threshold=args.catastrophic_force_threshold,
        catastrophic_termination_threshold=args.catastrophic_termination_threshold,
        catastrophic_penalty=args.catastrophic_penalty,
        bc_deviation_weight=args.bc_deviation_weight,
        action_rate_weight=args.action_rate_weight,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train residual RRL PPO policy.")
    parser.add_argument("--scene", choices=scene_names(), required=True)
    parser.add_argument("--bc-policy", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts" / "models" / "residual_rrl")
    parser.add_argument("--gain-config", type=Path, default=ROOT / "configs" / "controllers" / "fixed_impedance.yaml")
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--ppo-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--control-stride", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--safety-eval-seed", type=int, default=0)
    parser.add_argument("--safety-eval-episodes", type=int, default=50)
    parser.add_argument("--safety-eval-every", type=int, default=10000)
    parser.add_argument("--policy-mode", choices=POLICY_MODES, default="bc_residual")
    parser.add_argument("--residual-alpha", type=float, default=0.05)
    parser.add_argument("--correction-bound-scale", type=float, default=1.0)
    parser.add_argument("--force-weight", type=float, default=0.002)
    parser.add_argument("--force-clip", type=float, default=500.0)
    parser.add_argument("--force-tail-weight", type=float, default=0.0)
    parser.add_argument("--safe-force-threshold", type=float, default=200.0)
    parser.add_argument("--tail-force-threshold", type=float, default=500.0)
    parser.add_argument("--catastrophic-force-threshold", type=float, default=1000.0)
    parser.add_argument("--catastrophic-termination-threshold", type=float, default=30000.0)
    parser.add_argument("--tail-quadratic-weight", type=float, default=1e-5)
    parser.add_argument("--catastrophic-penalty", type=float, default=500.0)
    parser.add_argument("--bc-deviation-weight", type=float, default=5.0)
    parser.add_argument("--action-rate-weight", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional MuJoCo step cap for smoke tests.")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args(argv)

    if args.scene == "star":
        raise SystemExit("Residual RRL v1 intentionally rejects star until yaw/orientation action support exists.")
    if args.timesteps <= 0:
        raise SystemExit("--timesteps must be positive.")

    torch = _torch()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    spec = get_scene_spec(args.scene)
    robustness_preset = get_robustness_preset(args.scene)
    bc_policy = ResidualSPDStiffnessPolicy.load(args.bc_policy)
    if len(spec.active_groups) != len(bc_policy.base_spec.active_groups):
        raise SystemExit("Scene active groups do not match the BC policy action dimension.")

    run_id = args.run_id or (
        f"{robustness_preset.setting_id}_ppo_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    policy_output = args.output_root / f"{robustness_preset.setting_id}_ppo_seed{args.seed}_policy.npz"
    checkpoint_output = args.output_root / f"{robustness_preset.setting_id}_ppo_seed{args.seed}_checkpoint.pt"
    metrics_path = run_dir / "training_metrics.jsonl"

    rollout_config = RolloutConfig(config_path=spec.config_path, gain_config_path=args.gain_config, max_steps=args.max_steps)
    reward_config = reward_config_from_args(args)
    policy = ResidualActorCriticPolicy.from_bc(
        bc_policy,
        seed=args.seed,
        policy_mode=args.policy_mode,
        residual_alpha=args.residual_alpha,
        correction_bound_scale=args.correction_bound_scale,
    )
    optimizer = torch.optim.Adam(
        [
            {"params": list(policy.actor.parameters()) + [policy.log_std], "lr": args.actor_lr},
            {"params": policy.critic.parameters(), "lr": args.critic_lr},
        ]
    )
    run_config = vars(args).copy()
    run_config.update(
        {
            "run_id": run_id,
            "scene_config": spec.config_path,
            "base_profile": spec.base_profile,
            "policy_output": policy_output,
            "checkpoint_output": checkpoint_output,
            "reward_config": reward_config.to_dict(),
            "algorithm": "ppo",
            "setting_id": robustness_preset.setting_id,
            "robustness_preset": robustness_preset.to_metadata(),
        }
    )
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")

    perturbations = sample_robustness_perturbations(
        scene=args.scene,
        episodes=max(1, args.timesteps),
        seed=args.seed,
        preset=robustness_preset,
    )
    env = ResidualInsertionEnv(
        scene_config=spec.config_path,
        gain_config=args.gain_config,
        base_profile=spec.base_profile,
        bc_policy=bc_policy,
        base_spec=bc_policy.base_spec,
        rollout_config=rollout_config,
        control_stride=args.control_stride,
        reward_config=reward_config,
    )
    episode_counter = 0
    obs = env.reset(seed=args.seed, perturbation=perturbations[episode_counter], episode_id=episode_counter)
    total_steps = 0
    update_idx = 0
    episode_returns: list[float] = []
    episode_forces: list[float] = []
    episode_successes: list[float] = []

    with metrics_path.open("w", encoding="utf-8") as metrics_handle:
        while total_steps < args.timesteps:
            obs_buf: list[np.ndarray] = []
            raw_action_buf: list[np.ndarray] = []
            reward_buf: list[float] = []
            done_buf: list[bool] = []
            log_prob_buf: list[float] = []
            value_buf: list[float] = []
            info_buf: list[dict] = []

            for _ in range(args.rollout_steps):
                if total_steps >= args.timesteps:
                    break
                obs_tensor = torch.as_tensor(obs[None, :], dtype=torch.float64)
                bc_action_np = bc_policy.predict(obs)[3]
                bc_action_tensor = torch.as_tensor(bc_action_np[None, :], dtype=torch.float64)
                with torch.no_grad():
                    raw_action, bounded_action, log_prob, value = policy.act(
                        obs_tensor,
                        deterministic=False,
                        bc_action=bc_action_tensor,
                    )
                next_obs, reward, done, info = env.step(bounded_action.cpu().numpy()[0])
                obs_buf.append(obs.copy())
                raw_action_buf.append(raw_action.cpu().numpy()[0].copy())
                reward_buf.append(float(reward))
                done_buf.append(bool(done))
                log_prob_buf.append(float(log_prob.cpu().numpy()[0]))
                value_buf.append(float(value.cpu().numpy()[0]))
                info_buf.append(info)
                obs = next_obs
                total_steps += 1
                if done:
                    summary = env.episode_summary_info()
                    episode_returns.append(float(summary["reward_sum"]))
                    episode_forces.append(float(summary["max_normal_force"]))
                    episode_successes.append(float(summary["completion_like"]))
                    episode_counter += 1
                    perturbation = perturbations[episode_counter % len(perturbations)]
                    obs = env.reset(seed=args.seed, perturbation=perturbation, episode_id=episode_counter)

            if not obs_buf:
                break
            with torch.no_grad():
                next_value = float(policy.value(torch.as_tensor(obs[None, :], dtype=torch.float64)).cpu().numpy()[0])
            rewards = np.asarray(reward_buf, dtype=np.float64)
            dones = np.asarray(done_buf, dtype=bool)
            values = np.asarray(value_buf, dtype=np.float64)
            advantages, returns = compute_gae(
                rewards=rewards,
                dones=dones,
                values=values,
                next_value=next_value,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            obs_train = torch.as_tensor(np.asarray(obs_buf), dtype=torch.float64)
            raw_action_train = torch.as_tensor(np.asarray(raw_action_buf), dtype=torch.float64)
            old_log_prob_train = torch.as_tensor(np.asarray(log_prob_buf), dtype=torch.float64)
            advantage_train = torch.as_tensor(advantages, dtype=torch.float64)
            return_train = torch.as_tensor(returns, dtype=torch.float64)

            batch_size = len(obs_buf)
            approx_kl = 0.0
            policy_loss_value = 0.0
            value_loss_value = 0.0
            entropy_value = 0.0
            for _ in range(args.ppo_epochs):
                indices = rng.permutation(batch_size)
                stop_epoch = False
                for start in range(0, batch_size, args.minibatch_size):
                    mb = indices[start : start + args.minibatch_size]
                    new_log_prob, entropy, new_value = policy.evaluate_raw_actions(obs_train[mb], raw_action_train[mb])
                    log_ratio = new_log_prob - old_log_prob_train[mb]
                    ratio = torch.exp(log_ratio)
                    unclipped = ratio * advantage_train[mb]
                    clipped = torch.clamp(ratio, 1.0 - args.clip_ratio, 1.0 + args.clip_ratio) * advantage_train[mb]
                    policy_loss = -torch.mean(torch.minimum(unclipped, clipped))
                    value_loss = torch.mean((new_value - return_train[mb]) ** 2)
                    entropy_loss = torch.mean(entropy)
                    loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy_loss

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(policy.actor.parameters()) + [policy.log_std] + list(policy.critic.parameters()), args.max_grad_norm)
                    optimizer.step()

                    approx_kl = float(torch.mean(old_log_prob_train[mb] - new_log_prob).detach().cpu().numpy())
                    policy_loss_value = float(policy_loss.detach().cpu().numpy())
                    value_loss_value = float(value_loss.detach().cpu().numpy())
                    entropy_value = float(entropy_loss.detach().cpu().numpy())
                    if approx_kl > args.target_kl:
                        stop_epoch = True
                        break
                if stop_epoch:
                    break

            update_idx += 1
            metric = {
                "update": update_idx,
                "timesteps": total_steps,
                "episodes": episode_counter,
                "mean_rollout_reward": float(np.mean(rewards)),
                "mean_recent_episode_return": float(np.mean(episode_returns[-10:])) if episode_returns else 0.0,
                "mean_recent_success": float(np.mean(episode_successes[-10:])) if episode_successes else 0.0,
                "mean_recent_max_force": float(np.mean(episode_forces[-10:])) if episode_forces else 0.0,
                "approx_kl": approx_kl,
                "policy_loss": policy_loss_value,
                "value_loss": value_loss_value,
                "entropy": entropy_value,
                "log_std_mean": float(torch.mean(policy.log_std).detach().cpu().numpy()),
                "mean_bc_deviation": float(np.mean([row["bc_deviation"] for row in info_buf])),
            }
            if args.eval_every > 0 and total_steps % args.eval_every < args.rollout_steps:
                metric.update(
                    deterministic_eval(
                        policy=policy,
                        bc_policy=bc_policy,
                        scene=args.scene,
                        robustness_preset=robustness_preset,
                        seed=args.seed + 10000,
                        episodes=args.eval_episodes,
                        rollout_config=rollout_config,
                        base_profile=spec.base_profile,
                        control_stride=args.control_stride,
                        reward_config=reward_config,
                    )
                )
            if args.safety_eval_every > 0 and total_steps % args.safety_eval_every < args.rollout_steps:
                safety = deterministic_eval(
                    policy=policy,
                    bc_policy=bc_policy,
                    scene=args.scene,
                    robustness_preset=robustness_preset,
                    seed=args.safety_eval_seed,
                    episodes=args.safety_eval_episodes,
                    rollout_config=rollout_config,
                    base_profile=spec.base_profile,
                    control_stride=args.control_stride,
                    reward_config=reward_config,
                )
                metric.update({f"safety_{key}": value for key, value in safety.items()})
            metrics_handle.write(json.dumps(metric, sort_keys=True) + "\n")
            metrics_handle.flush()
            print(json.dumps(metric, sort_keys=True))

    env.close()
    metadata = {
        "schema_version": "residual_rrl_policy_v1",
        "algorithm": "ppo",
        "scene": args.scene,
        "setting_id": robustness_preset.setting_id,
        "robustness_preset": robustness_preset.to_metadata(),
        "seed": args.seed,
        "bc_policy": str(args.bc_policy),
        "source_bc_policy": str(args.bc_policy),
        "run_dir": str(run_dir),
        "timesteps": total_steps,
        "control_stride": args.control_stride,
        "reward_config": reward_config.to_dict(),
        "policy_mode": args.policy_mode,
        "residual_alpha": args.residual_alpha,
        "correction_bound_scale": args.correction_bound_scale,
    }
    np_policy = policy.to_numpy_policy(metadata=metadata)
    save_residual_rrl_policy(
        policy_output,
        w1=np_policy.w1,
        b1=np_policy.b1,
        w2=np_policy.w2,
        b2=np_policy.b2,
        x_mean=np_policy.x_mean,
        x_std=np_policy.x_std,
        y_mean=np_policy.y_mean,
        y_std=np_policy.y_std,
        log_std=np_policy.log_std,
        base_spec=np_policy.base_spec,
        metadata=np_policy.metadata,
    )
    save_actor_critic_checkpoint(checkpoint_output, policy=policy, optimizer=optimizer, metadata=metadata)
    print(f"wrote policy: {policy_output}")
    print(f"wrote checkpoint: {checkpoint_output}")
    print(f"wrote metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
