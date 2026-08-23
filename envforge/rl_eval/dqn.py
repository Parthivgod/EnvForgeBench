"""DQN smoke test (PRD §23) — secondary evaluator for discrete action spaces.

Same smoke-test semantics as the PPO evaluator: measurable learning under a
fixed budget, never a convergence proof.
"""

from __future__ import annotations

import gymnasium as gym
from stable_baselines3 import DQN

from envforge.rl_eval.metrics import RunMetrics, evaluate_learnability
from envforge.rl_eval.ppo import _episode_batch
from envforge.rl_eval.thresholds import default_thresholds


def run_dqn_smoke_test(
    env: gym.Env,
    timesteps: int = 20_000,
    eval_episodes: int = 10,
    seed: int = 0,
    thresholds=None,
) -> RunMetrics:
    """Train DQN under a fixed budget and evaluate against the random baseline."""
    if not hasattr(env.action_space, "n"):
        raise ValueError("DQN evaluator requires a discrete action space")
    thresholds = thresholds or default_thresholds()
    import numpy as np

    rng = np.random.default_rng(seed)
    baseline = _episode_batch(
        env, lambda obs: int(rng.integers(env.action_space.n)), eval_episodes, seed
    )
    model = DQN("MlpPolicy", env, seed=seed, verbose=0,
                learning_starts=min(500, max(100, timesteps // 10)),
                target_update_interval=250)
    model.learn(total_timesteps=timesteps)
    trained = _episode_batch(
        env, lambda obs: int(model.predict(obs, deterministic=True)[0]),
        eval_episodes, seed,
    )
    metrics = RunMetrics(
        algorithm="DQN",
        timesteps=timesteps,
        baseline_return=baseline["return"],
        trained_return=trained["return"],
        baseline_success_rate=baseline["success"],
        trained_success_rate=trained["success"],
        baseline_episode_length=baseline["length"],
        trained_episode_length=trained["length"],
        exploit_suspected=(
            trained["success"] == 0.0
            and baseline["success"] == 0.0
            and trained["return"] > baseline["return"]
        ),
    )
    return evaluate_learnability(metrics, thresholds)
