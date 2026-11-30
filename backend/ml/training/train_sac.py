from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import SAC_CONFIG, TRAINING
from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv


def make_training_env():
    return Monitor(
        MarketPortfolioEnv(
            start_date=TRAINING["start_date"],
            end_date=TRAINING["end_date"],
            transaction_cost=TRAINING["transaction_cost"],
            action_bound=SAC_CONFIG["action_bound"],
        )
    )


def train():
    model_path = SAC_CONFIG["model_path"]
    stats_path = SAC_CONFIG["vecnormalize_path"]
    if model_path.with_suffix(".zip").exists() or model_path.exists():
        raise FileExistsError(f"SAC checkpoint already exists: {model_path}")
    if stats_path.exists():
        raise FileExistsError(f"SAC normalization statistics already exist: {stats_path}")

    set_random_seed(SAC_CONFIG["seed"])
    validation_env = MarketPortfolioEnv(
        start_date=TRAINING["start_date"],
        end_date=TRAINING["end_date"],
        transaction_cost=TRAINING["transaction_cost"],
        action_bound=SAC_CONFIG["action_bound"],
    )
    try:
        check_env(validation_env, warn=True)
    finally:
        validation_env.close()

    base_env = DummyVecEnv([make_training_env])
    env = VecNormalize(
        base_env,
        norm_obs=SAC_CONFIG["normalize_observations"],
        norm_reward=SAC_CONFIG["normalize_rewards"],
        clip_obs=10.0,
    )

    try:
        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=SAC_CONFIG["learning_rate"],
            buffer_size=SAC_CONFIG["buffer_size"],
            learning_starts=SAC_CONFIG["learning_starts"],
            batch_size=SAC_CONFIG["batch_size"],
            tau=SAC_CONFIG["tau"],
            gamma=SAC_CONFIG["gamma"],
            train_freq=SAC_CONFIG["train_freq"],
            gradient_steps=SAC_CONFIG["gradient_steps"],
            ent_coef=SAC_CONFIG["ent_coef"],
            seed=SAC_CONFIG["seed"],
            verbose=1,
            tensorboard_log="./sac_experiments/v1/",
        )
        print(f"Training {SAC_CONFIG['name']}")
        print(f"Training period: {TRAINING['start_date']} to {TRAINING['end_date']}")
        print(f"Timesteps: {SAC_CONFIG['total_timesteps']:,}")
        model.learn(
            total_timesteps=SAC_CONFIG["total_timesteps"],
            progress_bar=True,
        )

        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
        env.save(str(stats_path))

        # Reload both artifacts to catch missing or incompatible files early.
        eval_env = DummyVecEnv([make_training_env])
        try:
            loaded_stats = VecNormalize.load(str(stats_path), eval_env)
            loaded_stats.training = False
            loaded_stats.norm_reward = False
            loaded_model = SAC.load(str(model_path), env=loaded_stats)
            if loaded_model.observation_space.shape != loaded_stats.observation_space.shape:
                raise RuntimeError("SAC checkpoint observation-space mismatch.")
            if loaded_model.action_space.shape != loaded_stats.action_space.shape:
                raise RuntimeError("SAC checkpoint action-space mismatch.")
        finally:
            eval_env.close()

        print(f"Saved SAC checkpoint: {model_path}.zip")
        print(f"Saved observation statistics: {stats_path}")
    finally:
        env.close()


if __name__ == "__main__":
    train()
