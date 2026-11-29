
from gymnasium.utils.env_checker import check_env

from backend.ml.environment.market_portfolio_env import (
    MarketPortfolioEnv
)

env = MarketPortfolioEnv(
    start_date="2007-01-01",
    end_date="2025-12-31"
)

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

observation, info = env.reset(seed=42)

print("\nInitial observation shape:", observation.shape)
print("Initial weights:", observation[-5:])

# Test one environment step
action = env.action_space.sample()

observation, reward, terminated, truncated, info = env.step(action)

print("\nReward:", reward)
print("Portfolio return:", info["portfolio_return"])
print("Transaction cost:", info["transaction_cost"])
print("Turnover:", info["turnover"])
print("New weights:", info["weights"])
print("New observation shape:", observation.shape)

# Run Gymnasium's environment checker
check_env(env)

print("\nSUCCESS: Gymnasium environment checks passed!")
