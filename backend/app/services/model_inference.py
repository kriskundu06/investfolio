"""Shared inference service for saved portfolio policies.

A2C and SAC use their exact saved VecNormalize observation statistics.
This module loads existing checkpoints only; it never trains models.
"""

from functools import lru_cache

import numpy as np
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import (
    A2C_CONFIG,
    PPO_MODEL_PATH,
    PPO_EXPERIMENTS,
    SAC_CONFIG,
    SAC_V2_CONFIG,
)
from backend.ml.environment.market_portfolio_env import ASSETS, MarketPortfolioEnv


MODEL_CONFIGS = {
    "ppo": {
        "name": "PPO Market Baseline",
        "algorithm": PPO,
        "checkpoint": PPO_EXPERIMENTS["v1"]["model_path"],
        "normalize_observations": False,
        "action_bound": PPO_EXPERIMENTS["v1"]["action_bound"],
    },
    "a2c": {
        "name": A2C_CONFIG["name"],
        "algorithm": A2C,
        "checkpoint": A2C_CONFIG["model_path"],
        "vecnormalize": A2C_CONFIG["vecnormalize_path"],
        "normalize_observations": True,
        "action_bound": A2C_CONFIG["action_bound"],
    },
    "sac": {
        "name": SAC_CONFIG["name"],
        "algorithm": SAC,
        "checkpoint": SAC_CONFIG["model_path"],
        "vecnormalize": SAC_CONFIG["vecnormalize_path"],
        "normalize_observations": True,
        "action_bound": SAC_CONFIG["action_bound"],
    },
    "sac_v2": {
        "name": SAC_V2_CONFIG["name"],
        "algorithm": SAC,
        "checkpoint": SAC_V2_CONFIG["model_path"],
        "vecnormalize": SAC_V2_CONFIG["vecnormalize_path"],
        "normalize_observations": True,
        "action_bound": SAC_V2_CONFIG["action_bound"],
    },
}


@lru_cache(maxsize=4)
def _load_policy(model_key):
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_key}")

    config = MODEL_CONFIGS[model_key]
    checkpoint = config["checkpoint"]
    if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
        raise FileNotFoundError(f"{config['name']} checkpoint not found: {checkpoint}")

    if not config["normalize_observations"]:
        return config["algorithm"].load(str(checkpoint)), None

    stats_path = config["vecnormalize"]
    if not stats_path.exists():
        raise FileNotFoundError(
            f"{config['name']} VecNormalize statistics not found: {stats_path}"
        )

    base_env = DummyVecEnv([lambda: MarketPortfolioEnv(action_bound=config["action_bound"])])
    try:
        normalized_env = VecNormalize.load(str(stats_path), base_env)
        normalized_env.training = False
        normalized_env.norm_reward = False
        model = config["algorithm"].load(str(checkpoint), env=normalized_env)
        return model, normalized_env
    except Exception:
        base_env.close()
        raise


def get_portfolio_recommendation(model_key="a2c"):
    """Recommend weights using the latest completed feature row.

    The observation uses equal starting holdings, matching the environment's
    reset convention. This is a model recommendation, not personalized
    rebalancing against a user's actual brokerage holdings.
    """
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_key}")

    config = MODEL_CONFIGS[model_key]
    model, normalization_env = _load_policy(model_key)

    market_env = MarketPortfolioEnv(action_bound=config["action_bound"])
    try:
        market_env.current_step = len(market_env.data) - 1
        market_env.weights = np.ones(len(ASSETS), dtype=np.float64) / len(ASSETS)
        raw_observation = market_env._get_observation()
        as_of = market_env.data.index[-1].date().isoformat()

        if config["normalize_observations"]:
            observation = normalization_env.normalize_obs(raw_observation[np.newaxis, :])
        else:
            observation = raw_observation

        action, _ = model.predict(observation, deterministic=True)
        action = np.asarray(action)
        if action.ndim > 1:
            action = action[0]

        weights = market_env._softmax(
            np.clip(action, -config["action_bound"], config["action_bound"])
        )
        return {
            "model": model_key,
            "model_name": config["name"],
            "as_of": as_of,
            "assumed_starting_weights": {asset: 0.2 for asset in ASSETS},
            "weights": {
                asset: float(weights[index])
                for index, asset in enumerate(ASSETS)
            },
        }
    finally:
        market_env.close()
