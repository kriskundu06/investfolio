from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

# Production inference remains pinned to the existing baseline until a
# research candidate has been evaluated and explicitly promoted.
PPO_MODEL_PATH = MODEL_DIR / "ppo_market_baseline"

PPO_EXPERIMENTS = {
    "v1": {
        "name": "Market PPO v1 (baseline)",
        "model_path": MODEL_DIR / "ppo_market_only_v1",
        "action_bound": 1.0,
        "turnover_penalty": 0.0,
        "downside_penalty": 0.0,
        "downside_target_annual": 0.15,
    },
    "v2": {
        "name": "Market PPO v2 (wider action range)",
        "model_path": MODEL_DIR / "ppo_market_v2_wide_actions",
        "action_bound": 2.0,
        "turnover_penalty": 0.0,
        "downside_penalty": 0.0,
        "downside_target_annual": 0.15,
    },
    "v3": {
        "name": "Market PPO v3 (turnover-aware)",
        "model_path": MODEL_DIR / "ppo_market_v3_turnover",
        "action_bound": 1.0,
        "turnover_penalty": 0.002,
        "downside_penalty": 0.0,
        "downside_target_annual": 0.15,
    },
    "v4": {
        "name": "Market PPO v4 (downside-risk-aware)",
        "model_path": MODEL_DIR / "ppo_market_v4_downside",
        "action_bound": 1.0,
        "turnover_penalty": 0.0,
        "downside_penalty": 0.01,
        "downside_target_annual": 0.15,
    },
    "v5": {
        "name": "Market PPO v5 (combined)",
        "model_path": MODEL_DIR / "ppo_market_v5_combined",
        "action_bound": 1.0,
        "turnover_penalty": 0.002,
        "downside_penalty": 0.01,
        "downside_target_annual": 0.15,
    },
}

TRAINING = {
    "seed": 42,
    "start_date": "2008-01-01",
    "end_date": "2020-12-31",
    "total_timesteps": 100_000,
    "learning_rate": 0.0003,
    "n_steps": 128,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
    "transaction_cost": 0.001,
}


# SAC research baseline. Kept separate from every PPO checkpoint and from
# the production inference path.
SAC_CONFIG = {
    "name": "Market SAC v1 (normalized observations)",
    "model_path": MODEL_DIR / "sac_market_v1",
    "vecnormalize_path": MODEL_DIR / "sac_market_v1_vecnormalize.pkl",
    "seed": 42,
    "total_timesteps": 100_000,
    "learning_rate": 0.0003,
    "buffer_size": 100_000,
    "learning_starts": 1_000,
    "batch_size": 64,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto_0.1",
    "action_bound": 1.0,
    "normalize_observations": True,
    "normalize_rewards": False,
}


# One controlled SAC v2 experiment: same setup as v1, twice the training
# budget. No reward, action-space, architecture, or optimizer changes.
SAC_V2_CONFIG = {
    **SAC_CONFIG,
    "name": "Market SAC v2 (200k timesteps)",
    "model_path": MODEL_DIR / "sac_market_v2",
    "vecnormalize_path": MODEL_DIR / "sac_market_v2_vecnormalize.pkl",
    "total_timesteps": 200_000,
}

# A2C is the final planned algorithm baseline. No tuning variants are planned.
A2C_CONFIG = {
    "name": "Market A2C v1 (normalized observations)",
    "model_path": MODEL_DIR / "a2c_market_v1",
    "vecnormalize_path": MODEL_DIR / "a2c_market_v1_vecnormalize.pkl",
    "seed": 42,
    "total_timesteps": 100_000,
    "learning_rate": 0.0007,
    "n_steps": 128,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "action_bound": 1.0,
    "normalize_observations": True,
    "normalize_rewards": False,
}
