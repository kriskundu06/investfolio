from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import SAC_CONFIG, TRAINING, PPO_EXPERIMENTS
from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv
from backend.ml.evaluation.evaluate_ppo_experiments import (
    OBSERVATION_START,
    TEST_START,
    TEST_END,
    OUTPUT_DIR,
    metrics,
    evaluate_ppo,
    evaluate_equal_weight,
    evaluate_buy_hold,
)


def evaluate_sac(test_dates):
    checkpoint = SAC_CONFIG["model_path"]
    stats_path = SAC_CONFIG["vecnormalize_path"]
    if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing SAC checkpoint: {checkpoint}. Train SAC v1 first."
        )
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Missing SAC observation statistics: {stats_path}. "
            "Keep the VecNormalize file alongside the SAC checkpoint."
        )

    def make_env():
        return MarketPortfolioEnv(
            start_date=OBSERVATION_START,
            end_date=TEST_END,
            transaction_cost=TRAINING["transaction_cost"],
            action_bound=SAC_CONFIG["action_bound"],
        )

    base_env = DummyVecEnv([make_env])
    env = VecNormalize.load(str(stats_path), base_env)
    env.training = False
    env.norm_reward = False

    try:
        model = SAC.load(str(checkpoint), env=env)
        observation = env.reset()
        rows = []

        for step in range(36):
            next_date = test_dates[step]
            action, _ = model.predict(observation, deterministic=True)
            observation, _, dones, infos = env.step(action)
            info = infos[0]
            net_return = info["portfolio_return"] - info["transaction_cost"]
            rows.append({
                "Date": next_date,
                "Portfolio_Return": float(net_return),
                "Gross_Return": float(info["portfolio_return"]),
                "Transaction_Cost": float(info["transaction_cost"]),
                "Turnover": float(info["turnover"]),
                **{
                    f"{asset}_Weight": float(info["weights"][i])
                    for i, asset in enumerate(
                        ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]
                    )
                },
            })
            if dones[0] and step != 35:
                raise RuntimeError("SAC evaluation episode ended before all 36 months.")
        return pd.DataFrame(rows)
    finally:
        env.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data_env = MarketPortfolioEnv(
        start_date=OBSERVATION_START,
        end_date=TEST_END,
        transaction_cost=TRAINING["transaction_cost"],
    )
    try:
        test_data = data_env.data.loc[
            (data_env.data.index >= TEST_START)
            & (data_env.data.index <= TEST_END)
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
        "Market PPO v1 (baseline)": evaluate_ppo(
            "v1", PPO_EXPERIMENTS["v1"], test_dates
        ),
        SAC_CONFIG["name"]: evaluate_sac(test_dates),
    }

    summary = []
    for name, frame in strategies.items():
        frame.to_csv(
            OUTPUT_DIR / f"{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_test.csv",
            index=False,
        )
        result = metrics(frame["Portfolio_Return"], frame["Date"])
        result["strategy"] = name
        result["average_turnover"] = float(frame["Turnover"].mean())
        summary.append(result)

    comparison = pd.DataFrame(summary).set_index("strategy")
    output_path = OUTPUT_DIR / "sac_ppo_comparison.csv"
    comparison.to_csv(output_path)
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved comparison: {output_path}")


if __name__ == "__main__":
    main()
