"""PPO smoke test (PRD §23) — the default RL evaluator.

Measures whether a standard algorithm shows measurable learning under a
fixed, ordinary training budget. This is a smoke test / learnability-under-
budget measurement, NOT a proof of convergence or of theoretical
learnability.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from envforge.rl_eval.metrics import RunMetrics, evaluate_learnability
from envforge.rl_eval.thresholds import default_thresholds


def _episode_batch(env: gym.Env, policy, n_episodes: int, seed: int) -> dict[str, float]:
    returns: list[float] = []
    successes: list[bool] = []
    lengths: list[int] = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 10_000 + ep)
        total = 0.0
        steps = 0
        done = False
        terminated = False
        while not done:
            action = policy(obs)
            obs, reward, term, trunc, _ = env.step(action)
            total += reward
            steps += 1
            terminated, done = term, term or trunc
        returns.append(total)
        successes.append(terminated)
        lengths.append(steps)
    return {
        "return": float(np.mean(returns)),
        "success": float(np.mean(successes)),
        "length": float(np.mean(lengths)),
    }


def run_ppo_smoke_test(
    env: gym.Env,
    timesteps: int = 20_000,
    eval_episodes: int = 10,
    seed: int = 0,
    thresholds=None,
    curve_checkpoints: int = 5,
) -> RunMetrics:
    """Train PPO under a fixed budget and evaluate against the random baseline.

    The environment must already have passed schema, execution, and
    reachability validation (AGENTS.md §3: no RL compute on unsolvable envs).
    """
    thresholds = thresholds or default_thresholds()
    rng = np.random.default_rng(seed)

    baseline = _episode_batch(
        env, lambda obs: int(rng.integers(env.action_space.n)), eval_episodes, seed
    )

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=256,
        batch_size=64,
        seed=seed,
        verbose=0,
        device="cpu",
    )
    curve: list[dict[str, float]] = []
    chunk = max(1, timesteps // max(1, curve_checkpoints))
    trained_steps = 0
    while trained_steps < timesteps:
        chunk = min(chunk, timesteps - trained_steps)
        model.learn(total_timesteps=chunk)
        trained_steps += chunk
        snapshot = _episode_batch(
            env,
            lambda obs: int(model.predict(obs, deterministic=True)[0]),
            max(2, eval_episodes // 2),
            seed,
        )
        curve.append({
            "timestep": float(trained_steps),
            "mean_return": snapshot["return"],
            "success_rate": snapshot["success"],
        })

    trained = _episode_batch(
        env, lambda obs: int(model.predict(obs, deterministic=True)[0]),
        eval_episodes, seed,
    )

    metrics = RunMetrics(
        algorithm="PPO",
        timesteps=timesteps,
        baseline_return=baseline["return"],
        trained_return=trained["return"],
        baseline_success_rate=baseline["success"],
        trained_success_rate=trained["success"],
        baseline_episode_length=baseline["length"],
        trained_episode_length=trained["length"],
        learning_curve=curve,
        exploit_suspected=(
            trained["success"] == 0.0
            and baseline["success"] == 0.0
            and trained["return"] > baseline["return"]
        ),
    )
    return evaluate_learnability(metrics, thresholds)
