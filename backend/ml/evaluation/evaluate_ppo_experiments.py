import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from backend.ml.config import PPO_EXPERIMENTS, TRAINING
from backend.ml.environment.market_portfolio_env import (
    ASSETS,
    RETURN_COLUMNS,
    MarketPortfolioEnv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OBSERVATION_START = "2022-12-01"
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2025-12-31")
INITIAL_CAPITAL = 100_000.0


def metrics(returns, dates):
    returns = np.asarray(returns, dtype=float)
    dates = pd.DatetimeIndex(dates)

    if len(returns) != 36 or not np.isfinite(returns).all():
        raise ValueError("Expected 36 finite monthly returns for 2023-2025.")
    if np.any(1.0 + returns <= 0):
        raise ValueError("Returns contain a non-positive growth factor.")

    cumulative = np.cumprod(1.0 + returns)
    # Each row is one monthly return; use the actual number of return periods.
    years = len(returns) / 12.0
    total_return = float(cumulative[-1] - 1.0)
    cagr = float(cumulative[-1] ** (1.0 / years) - 1.0)
    monthly_std = float(np.std(returns, ddof=1))
    volatility = monthly_std * np.sqrt(12.0)
    sharpe = float(np.mean(returns) / monthly_std * np.sqrt(12.0)) if monthly_std else 0.0
    downside_dev = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
    sortino = float(np.mean(returns) / downside_dev * np.sqrt(12.0)) if downside_dev else 0.0
    drawdown = cumulative / np.maximum.accumulate(np.concatenate(([1.0], cumulative)))[1:] - 1.0
    max_drawdown = float(np.min(drawdown))
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "volatility": float(volatility),
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }


def evaluate_ppo(key, experiment, test_dates):
    checkpoint = experiment["model_path"]
    if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing {key} checkpoint: {checkpoint}. "
            "Run backend.ml.training.train_ppo_experiments first."
        )

    env = MarketPortfolioEnv(
        start_date=OBSERVATION_START,
        end_date=TEST_END,
        transaction_cost=TRAINING["transaction_cost"],
        action_bound=experiment["action_bound"],
        turnover_penalty=experiment["turnover_penalty"],
        downside_penalty=experiment["downside_penalty"],
        downside_target_annual=experiment["downside_target_annual"],
    )
    if env.data.index[0].to_period("M") != pd.Period("2022-12"):
        raise ValueError("Evaluation must begin with the December 2022 observation.")

    model = PPO.load(str(checkpoint))
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(f"{key}: observation-space mismatch")
    if model.action_space.shape != env.action_space.shape:
        raise ValueError(f"{key}: action-space mismatch")

    observation, _ = env.reset(seed=TRAINING["seed"])
    rows = []
    while env.current_step < len(env.data) - 1:
        next_date = env.data.index[env.current_step + 1]
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, info = env.step(action)

        if TEST_START <= next_date <= TEST_END:
            # Evaluate economic net returns, not shaped training rewards.
            net_return = info["portfolio_return"] - info["transaction_cost"]
            rows.append({
                "Date": next_date,
                "Portfolio_Return": float(net_return),
                "Gross_Return": float(info["portfolio_return"]),
                "Transaction_Cost": float(info["transaction_cost"]),
                "Turnover": float(info["turnover"]),
                **{
                    f"{asset}_Weight": float(info["weights"][i])
                    for i, asset in enumerate(ASSETS)
                },
            })
        if terminated or truncated:
            break

    env.close()
    frame = pd.DataFrame(rows)
    if not pd.DatetimeIndex(frame["Date"]).equals(test_dates):
        raise ValueError(f"{key}: evaluation dates do not match the benchmark period.")
    return frame


def evaluate_equal_weight(test_data):
    target = np.ones(len(ASSETS)) / len(ASSETS)
    current = target.copy()
    rows = []
    for date, row in test_data.iterrows():
        asset_returns = row[RETURN_COLUMNS].to_numpy(dtype=float)
        turnover = float(np.abs(target - current).sum())
        cost = TRAINING["transaction_cost"] * turnover
        gross = float(np.dot(target, asset_returns))
        current = target * (1.0 + asset_returns)
        current /= current.sum()
        rows.append({
            "Date": date,
            "Portfolio_Return": gross - cost,
            "Gross_Return": gross,
            "Transaction_Cost": cost,
            "Turnover": turnover,
        })
    return pd.DataFrame(rows)


def evaluate_buy_hold(test_data):
    weights = np.ones(len(ASSETS)) / len(ASSETS)
    rows = []
    for date, row in test_data.iterrows():
        asset_returns = row[RETURN_COLUMNS].to_numpy(dtype=float)
        gross = float(np.dot(weights, asset_returns))
        weights = weights * (1.0 + asset_returns)
        weights /= weights.sum()
        rows.append({
            "Date": date,
            "Portfolio_Return": gross,
            "Gross_Return": gross,
            "Transaction_Cost": 0.0,
            "Turnover": 0.0,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate selected PPO experiments.")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(PPO_EXPERIMENTS.keys()),
        default=sorted(PPO_EXPERIMENTS.keys()),
        help="PPO variants to evaluate, e.g. --variants v1 v2",
    )
    args = parser.parse_args()
    selected_experiments = {
        key: PPO_EXPERIMENTS[key] for key in args.variants
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Use one shared 36-month test window for every candidate and benchmark.
    data_env = MarketPortfolioEnv(
        start_date=OBSERVATION_START,
        end_date=TEST_END,
        transaction_cost=TRAINING["transaction_cost"],
    )
    try:
        test_data = data_env.data.loc[
            (data_env.data.index >= TEST_START) & (data_env.data.index <= TEST_END)
        ].copy()
    finally:
        data_env.close()

    expected = pd.period_range("2023-01", "2025-12", freq="M")
    if not test_data.index.to_period("M").equals(expected):
        raise ValueError("Dataset must contain exactly 36 consecutive test months.")

    test_dates = pd.DatetimeIndex(test_data.index)
    strategies = {
        "Equal Weight": evaluate_equal_weight(test_data),
        "Buy and Hold": evaluate_buy_hold(test_data),
    }

    for key, experiment in selected_experiments.items():
        strategies[experiment["name"]] = evaluate_ppo(key, experiment, test_dates)

    summary = []
    for name, frame in strategies.items():
        frame.to_csv(OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_test.csv", index=False)
        result = metrics(frame["Portfolio_Return"], frame["Date"])
        result["strategy"] = name
        result["average_turnover"] = float(frame["Turnover"].mean())
        summary.append(result)

    comparison = pd.DataFrame(summary).set_index("strategy")
    comparison.to_csv(OUTPUT_DIR / "ppo_experiments_comparison.csv")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved comparison: {OUTPUT_DIR / 'ppo_experiments_comparison.csv'}")


if __name__ == "__main__":
    main()
