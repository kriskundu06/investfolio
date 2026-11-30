"""Shared inference service for saved portfolio policies.

A2C inference must use the exact VecNormalize observation statistics saved at
training time. This module loads existing checkpoints only; it never trains.
"""

from functools import lru_cache

import numpy as np
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import A2C_CONFIG, PPO_MODEL_PATH
from backend.ml.environment.market_portfolio_env import ASSETS, MarketPortfolioEnv


MODEL_METADATA = {
    "ppo": {
        "name": "PPO Market Baseline",
        "checkpoint": PPO_MODEL_PATH,
    },
    "a2c": {
        "name": A2C_CONFIG["name"],
        "checkpoint": A2C_CONFIG["model_path"],
        "vecnormalize": A2C_CONFIG["vecnormalize_path"],
    },
}


@lru_cache(maxsize=2)
def _load_policy(model_key):
    if model_key == "ppo":
        checkpoint = PPO_MODEL_PATH
        if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
            raise FileNotFoundError(f"PPO checkpoint not found: {checkpoint}")
        return PPO.load(str(checkpoint)), None

    if model_key == "a2c":
        checkpoint = A2C_CONFIG["model_path"]
        stats_path = A2C_CONFIG["vecnormalize_path"]
        if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
            raise FileNotFoundError(f"A2C checkpoint not found: {checkpoint}")
        if not stats_path.exists():
            raise FileNotFoundError(f"A2C VecNormalize statistics not found: {stats_path}")

        base_env = DummyVecEnv([lambda: MarketPortfolioEnv()])
        try:
            normalized_env = VecNormalize.load(str(stats_path), base_env)
        except Exception:
            base_env.close()
            raise
        normalized_env.training = False
        normalized_env.norm_reward = False
        model = A2C.load(str(checkpoint), env=normalized_env)
        return model, normalized_env

    raise ValueError(f"Unsupported model: {model_key}")


def get_portfolio_recommendation(model_key="ppo"):
    """Recommend weights using the latest completed feature row.

    The observation uses equal starting holdings, matching the environment's
    reset convention. This is a model recommendation, not personalized
    rebalancing against a user's actual brokerage holdings.
    """
    if model_key not in MODEL_METADATA:
        raise ValueError(f"Unsupported model: {model_key}")

    model, normalization_env = _load_policy(model_key)

    market_env = MarketPortfolioEnv()
    try:
        market_env.current_step = len(market_env.data) - 1
        market_env.weights = np.ones(len(ASSETS), dtype=np.float64) / len(ASSETS)
        raw_observation = market_env._get_observation()
        as_of = market_env.data.index[-1].date().isoformat()

        if model_key == "a2c":
            observation = normalization_env.normalize_obs(
                raw_observation[np.newaxis, :]
            )
        else:
            observation = raw_observation

        action, _ = model.predict(observation, deterministic=True)
        action = np.asarray(action)
        if action.ndim > 1:
            action = action[0]

        weights = market_env._softmax(
            np.clip(action, -A2C_CONFIG["action_bound"], A2C_CONFIG["action_bound"])
        )
        return {
            "model": model_key,
            "model_name": MODEL_METADATA[model_key]["name"],
            "as_of": as_of,
            "assumed_starting_weights": {
                asset: 0.2 for asset in ASSETS
            },
            "weights": {
                asset: float(weights[index])
                for index, asset in enumerate(ASSETS)
            },
        }
    finally:
        market_env.close()
