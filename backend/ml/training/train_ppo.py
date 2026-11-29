
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42

START_DATE = "2008-01-01"
END_DATE = "2020-12-31"

TOTAL_TIMESTEPS = 100_000

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "ppo_market_only_v1"

LEARNING_RATE = 0.0003
N_STEPS = 128
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99
GAE_LAMBDA = 0.95
ENT_COEF = 0.01


def main():

    # Reproducibility
    set_random_seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Create market-only training environment
    # --------------------------------------------------

    base_env = MarketPortfolioEnv(
        start_date=START_DATE,
        end_date=END_DATE,
        transaction_cost=0.001
    )

    print("Checking market-only environment...")

    check_env(base_env, warn=True)

    print("Environment validation passed.")

    print("Observation space:", base_env.observation_space)
    print("Action space:", base_env.action_space)

    # Monitor records episode information
    train_env = Monitor(base_env)

    # --------------------------------------------------
    # Initialize PPO
    # --------------------------------------------------

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        ent_coef=ENT_COEF,
        seed=SEED,
        verbose=1,
        tensorboard_log="./ppo_market_tensorboard/"
    )

    # --------------------------------------------------
    # Train
    # --------------------------------------------------

    print("\nStarting market-only PPO training...")
    print("Training period:", START_DATE, "to", END_DATE)
    print("Total timesteps:", TOTAL_TIMESTEPS)

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    model.save(str(MODEL_PATH))

    print("\nTraining complete.")
    print("Model saved to:", MODEL_PATH)

    # --------------------------------------------------
    # Verify saved model
    # --------------------------------------------------

    loaded_model = PPO.load(str(MODEL_PATH))

    print("\nModel verification successful.")
    print(
        "Loaded model observation space:",
        loaded_model.observation_space
    )
    print(
        "Loaded model action space:",
        loaded_model.action_space
    )

    train_env.close()


if __name__ == "__main__":
    main()
