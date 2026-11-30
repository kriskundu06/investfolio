from pathlib import Path

import pandas as pd
from stable_baselines3 import A2C, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from backend.ml.config import A2C_CONFIG, SAC_CONFIG, SAC_V2_CONFIG, TRAINING, PPO_EXPERIMENTS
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


def evaluate_normalized_agent(algorithm, config, test_dates):
    checkpoint = config["model_path"]
    stats_path = config["vecnormalize_path"]
    if not checkpoint.with_suffix(".zip").exists() and not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing VecNormalize statistics: {stats_path}")

    def make_env():
        return MarketPortfolioEnv(
            start_date=OBSERVATION_START,
            end_date=TEST_END,
            transaction_cost=TRAINING["transaction_cost"],
            action_bound=config["action_bound"],
        )

    base_env = DummyVecEnv([make_env])
    env = VecNormalize.load(str(stats_path), base_env)
    env.training = False
    env.norm_reward = False

    try:
        model_class = SAC if algorithm == "SAC" else A2C
        model = model_class.load(str(checkpoint), env=env)
        observation = env.reset()
        rows = []

        for step, next_date in enumerate(test_dates):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, dones, infos = env.step(action)
            info = infos[0]
            rows.append({
                "Date": next_date,
                "Portfolio_Return": float(info["portfolio_return"] - info["transaction_cost"]),
                "Gross_Return": float(info["portfolio_return"]),
                "Transaction_Cost": float(info["transaction_cost"]),
                "Turnover": float(info["turnover"]),
                "SP500_Weight": float(info["weights"][0]),
                "NASDAQ_Weight": float(info["weights"][1]),
                "GOLD_Weight": float(info["weights"][2]),
                "OIL_Weight": float(info["weights"][3]),
                "NIFTY_Weight": float(info["weights"][4]),
                "SP500_Target_Weight": float(info["target_weights"][0]),
                "NASDAQ_Target_Weight": float(info["target_weights"][1]),
                "GOLD_Target_Weight": float(info["target_weights"][2]),
                "OIL_Target_Weight": float(info["target_weights"][3]),
                "NIFTY_Target_Weight": float(info["target_weights"][4]),
            })
            if dones[0] and step != len(test_dates) - 1:
                raise RuntimeError(f"{config['name']} ended before the test window completed.")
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
        "Market PPO v1 (baseline)": evaluate_ppo("v1", PPO_EXPERIMENTS["v1"], test_dates),
        SAC_CONFIG["name"]: evaluate_normalized_agent("SAC", SAC_CONFIG, test_dates),
        SAC_V2_CONFIG["name"]: evaluate_normalized_agent("SAC", SAC_V2_CONFIG, test_dates),
        A2C_CONFIG["name"]: evaluate_normalized_agent("A2C", A2C_CONFIG, test_dates),
    }

    summary = []
    for name, frame in strategies.items():
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        frame.to_csv(OUTPUT_DIR / f"{safe_name}_test.csv", index=False)
        result = metrics(frame["Portfolio_Return"], frame["Date"])
        result["strategy"] = name
        result["average_turnover"] = float(frame["Turnover"].mean())
        summary.append(result)

    comparison = pd.DataFrame(summary).set_index("strategy")
    output_path = OUTPUT_DIR / "final_algorithm_comparison.csv"
    comparison.to_csv(output_path)
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved comparison: {output_path}")


if __name__ == "__main__":
    main()
