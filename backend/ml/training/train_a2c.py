from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import A2C_CONFIG, TRAINING
from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv


def make_env():
    return Monitor(
        MarketPortfolioEnv(
            start_date=TRAINING["start_date"],
            end_date=TRAINING["end_date"],
            transaction_cost=TRAINING["transaction_cost"],
            action_bound=A2C_CONFIG["action_bound"],
        )
    )


def train():
    cfg = A2C_CONFIG
    if cfg["model_path"].with_suffix(".zip").exists() or cfg["model_path"].exists():
        raise FileExistsError(f"Checkpoint already exists: {cfg['model_path']}")
    if cfg["vecnormalize_path"].exists():
        raise FileExistsError(f"Normalization statistics already exist: {cfg['vecnormalize_path']}")

    set_random_seed(cfg["seed"])
    validation_env = MarketPortfolioEnv(
        start_date=TRAINING["start_date"],
        end_date=TRAINING["end_date"],
        transaction_cost=TRAINING["transaction_cost"],
        action_bound=cfg["action_bound"],
    )
    try:
        check_env(validation_env, warn=True)
    finally:
        validation_env.close()

    env = VecNormalize(
        DummyVecEnv([make_env]),
        norm_obs=cfg["normalize_observations"],
        norm_reward=cfg["normalize_rewards"],
        clip_obs=10.0,
    )
    try:
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=cfg["learning_rate"],
            n_steps=cfg["n_steps"],
            gamma=cfg["gamma"],
            gae_lambda=cfg["gae_lambda"],
            ent_coef=cfg["ent_coef"],
            vf_coef=cfg["vf_coef"],
            max_grad_norm=cfg["max_grad_norm"],
            seed=cfg["seed"],
            verbose=1,
            tensorboard_log="./a2c_experiments/v1/",
        )
        print(f"Training {cfg['name']} for {cfg['total_timesteps']:,} timesteps")
        model.learn(total_timesteps=cfg["total_timesteps"], progress_bar=True)

        cfg["model_path"].parent.mkdir(parents=True, exist_ok=True)
        model.save(str(cfg["model_path"]))
        env.save(str(cfg["vecnormalize_path"]))

        validation_vec_env = DummyVecEnv([make_env])
        try:
            stats = VecNormalize.load(str(cfg["vecnormalize_path"]), validation_vec_env)
            stats.training = False
            stats.norm_reward = False
            loaded = A2C.load(str(cfg["model_path"]), env=stats)
            if loaded.observation_space.shape != stats.observation_space.shape:
                raise RuntimeError("A2C observation-space mismatch.")
            if loaded.action_space.shape != stats.action_space.shape:
                raise RuntimeError("A2C action-space mismatch.")
        finally:
            validation_vec_env.close()

        print(f"Saved checkpoint: {cfg['model_path']}.zip")
        print(f"Saved normalization stats: {cfg['vecnormalize_path']}")
    finally:
        env.close()


if __name__ == "__main__":
    train()
