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
    seed = TRAINING["seed"]
    set_random_seed(seed)

    env = build_env(
        experiment,
        start_date=TRAINING["start_date"],
        end_date=TRAINING["end_date"],
    )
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

    checkpoint = experiment["model_path"]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(checkpoint))
    print(f"Saved checkpoint: {checkpoint}.zip")

    # Verify serialization and policy/environment compatibility.
    reloaded = PPO.load(str(checkpoint))
    if reloaded.observation_space.shape != env.observation_space.shape:
        raise RuntimeError(f"{key}: checkpoint observation shape mismatch")
    if reloaded.action_space.shape != env.action_space.shape:
        raise RuntimeError(f"{key}: checkpoint action shape mismatch")

    monitored_env.close()
    return str(checkpoint)


def main():
    # Research variants are trained independently. The production checkpoint
    # is not overwritten by this experiment runner.
    for key, experiment in PPO_EXPERIMENTS.items():
        train_experiment(key, experiment)


if __name__ == "__main__":
    main()
