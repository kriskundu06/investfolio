import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from backend.ml.config import PPO_EXPERIMENTS, TRAINING
from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv


def build_env(experiment, start_date=None, end_date=None):
    return MarketPortfolioEnv(
        start_date=start_date,
        end_date=end_date,
        transaction_cost=TRAINING["transaction_cost"],
        action_bound=experiment["action_bound"],
        turnover_penalty=experiment["turnover_penalty"],
        downside_penalty=experiment["downside_penalty"],
        downside_target_annual=experiment["downside_target_annual"],
    )


def train_experiment(key, experiment):
    # PPO v1 is a fixed reference checkpoint and is never retrained here.
    if key == "v1":
        raise ValueError("PPO v1 is the immutable reference baseline; refusing to overwrite it.")

    checkpoint = experiment["model_path"]
    if checkpoint.with_suffix(".zip").exists() or checkpoint.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint}. "
            "Move it aside or change its configured path before retraining."
        )

    seed = TRAINING["seed"]
    set_random_seed(seed)

    env = build_env(
        experiment,
        start_date=TRAINING["start_date"],
        end_date=TRAINING["end_date"],
    )
    try:
        check_env(env, warn=True)
        monitored_env = Monitor(env)
        model = PPO(
            policy="MlpPolicy",
            env=monitored_env,
            learning_rate=TRAINING["learning_rate"],
            n_steps=TRAINING["n_steps"],
            batch_size=TRAINING["batch_size"],
            n_epochs=TRAINING["n_epochs"],
            gamma=TRAINING["gamma"],
            gae_lambda=TRAINING["gae_lambda"],
            ent_coef=TRAINING["ent_coef"],
            seed=seed,
            verbose=1,
            tensorboard_log=f"./ppo_experiments/{key}/",
        )

        print(f"\nTraining {experiment['name']}")
        print(f"Training period: {TRAINING['start_date']} to {TRAINING['end_date']}")
        print(f"Timesteps: {TRAINING['total_timesteps']:,}")
        model.learn(total_timesteps=TRAINING["total_timesteps"], progress_bar=True)

        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(checkpoint))
        print(f"Saved checkpoint: {checkpoint}.zip")

        reloaded = PPO.load(str(checkpoint))
        if reloaded.observation_space.shape != env.observation_space.shape:
            raise RuntimeError(f"{key}: checkpoint observation shape mismatch")
        if reloaded.action_space.shape != env.action_space.shape:
            raise RuntimeError(f"{key}: checkpoint action shape mismatch")
        return str(checkpoint)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Train selected InvestFolio PPO research variants."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(PPO_EXPERIMENTS.keys()),
        default=["v2", "v3", "v4", "v5"],
        help="Variants to train. v1 is reserved as the existing reference baseline.",
    )
    args = parser.parse_args()

    if "v1" in args.variants:
        parser.error("v1 is the immutable reference baseline and cannot be retrained.")

    for key in args.variants:
        train_experiment(key, PPO_EXPERIMENTS[key])


if __name__ == "__main__":
    main()
