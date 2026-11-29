
from pathlib import Path

import numpy as np
import pandas as pd

from stable_baselines3 import PPO

from backend.ml.environment.market_portfolio_env import (
    MarketPortfolioEnv,
    ASSETS,
    RETURN_COLUMNS
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path("models/ppo_market_only_v1")

OUTPUT_DIR = Path("data/processed")

START_OBSERVATION_DATE = "2022-12-01"
TEST_START_DATE = pd.Timestamp("2023-01-01")
TEST_END_DATE = pd.Timestamp("2025-12-31")

INITIAL_CAPITAL = 100000

TRANSACTION_COST = 0.001

STRATEGY_NAMES = [
    "Market PPO v1",
    "Equal Weight",
    "Buy and Hold"
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def calculate_drifted_weights(weights, asset_returns):

    portfolio_values = weights * (1.0 + asset_returns)

    total_value = np.sum(portfolio_values)

    if not np.isfinite(total_value) or total_value <= 0:
        raise ValueError("Invalid portfolio value.")

    return portfolio_values / total_value


def calculate_metrics(df):

    returns = df["Portfolio_Return"].to_numpy(dtype=float)

    cumulative_values = df["Cumulative_Value"].to_numpy(dtype=float)

    if len(returns) == 0:
        raise ValueError("No returns available for metric calculation.")

    if not np.isfinite(returns).all():
        raise ValueError("Non-finite returns detected.")

    if np.any(1.0 + returns <= 0):
        raise ValueError("Portfolio contains a non-positive monthly growth factor.")

    total_return = cumulative_values[-1] - 1.0

    elapsed_days = (
        df["Date"].iloc[-1] - df["Date"].iloc[0]
    ).days

    years = elapsed_days / 365.25

    if years <= 0:
        raise ValueError("Invalid evaluation period.")

    cagr = cumulative_values[-1] ** (1.0 / years) - 1.0

    volatility = np.std(returns, ddof=1) * np.sqrt(12) if len(returns) > 1 else 0.0

    monthly_std = np.std(returns, ddof=1) if len(returns) > 1 else 0.0

    sharpe = (
        np.mean(returns) / monthly_std * np.sqrt(12)
        if monthly_std > 0 else 0.0
    )

    # Downside deviation relative to a zero minimum acceptable return
    downside_deviation = np.sqrt(
        np.mean(np.minimum(returns, 0.0) ** 2)
    )

    sortino = (
        np.mean(returns) / downside_deviation * np.sqrt(12)
        if downside_deviation > 0 else 0.0
    )

    drawdown = (
        cumulative_values / np.maximum.accumulate(cumulative_values)
    ) - 1.0

    max_drawdown = np.min(drawdown)

    calmar = (
        cagr / abs(max_drawdown)
        if max_drawdown < 0 else 0.0
    )

    average_turnover = (
        df["Turnover"].mean()
        if "Turnover" in df.columns else 0.0
    )

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar),
        "average_turnover": float(average_turnover)
    }


def save_strategy_results(name, rows):

    df = pd.DataFrame(rows)

    df["Cumulative_Value"] = (
        1.0 + df["Portfolio_Return"]
    ).cumprod()

    df["Portfolio_Value"] = (
        INITIAL_CAPITAL * df["Cumulative_Value"]
    )

    df["Drawdown"] = (
        df["Cumulative_Value"]
        / df["Cumulative_Value"].cummax()
        - 1.0
    )

    filename = name.lower().replace(" ", "_") + "_test.csv"

    output_path = OUTPUT_DIR / filename

    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")

    return df


# ============================================================
# STRATEGY 1: PPO MARKET-ONLY
# ============================================================

def evaluate_ppo():

    print("\nEvaluating Market PPO v1...")

    if not MODEL_PATH.with_suffix(".zip").exists() and not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"PPO checkpoint not found: {MODEL_PATH}"
        )

    env = MarketPortfolioEnv(
        start_date=START_OBSERVATION_DATE,
        end_date=TEST_END_DATE,
        transaction_cost=TRANSACTION_COST
    )

    # Verify that the starting observation is December 2022.
    first_date = env.data.index[0]

    if first_date.to_period("M") != pd.Period("2022-12"):
        raise ValueError(
            f"Expected December 2022 starting observation, "
            f"but found {first_date.date()}."
        )

    model = PPO.load(str(MODEL_PATH))

    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(
            "PPO model and evaluation environment have incompatible "
            "observation spaces."
        )

    observation, _ = env.reset(seed=42)

    rows = []

    while env.current_step < len(env.data) - 1:

        # The agent sees information available at month t.
        action, _ = model.predict(
            observation,
            deterministic=True
        )

        next_date = env.data.index[env.current_step + 1]

        observation, reward, terminated, truncated, info = env.step(action)

        if next_date < TEST_START_DATE:
            continue

        if next_date > TEST_END_DATE:
            break

        row = {
            "Date": next_date,
            "Portfolio_Return": float(reward),
            "Turnover": info["turnover"],
            "Transaction_Cost": info["transaction_cost"],
            "Gross_Return": info["portfolio_return"]
        }

        for i, asset in enumerate(ASSETS):
            row[f"{asset}_Weight"] = float(info["weights"][i])

        rows.append(row)

        if terminated or truncated:
            break

    env.close()

    if not rows:
        raise ValueError("PPO evaluation produced no test observations.")

    return save_strategy_results("market_ppo_v1", rows)


# ============================================================
# STRATEGY 2: EQUAL WEIGHT
# ============================================================

def evaluate_equal_weight(test_data):

    print("\nEvaluating Equal Weight benchmark...")

    n_assets = len(ASSETS)

    target_weights = np.ones(n_assets) / n_assets

    current_weights = target_weights.copy()

    rows = []

    for date, row in test_data.iterrows():

        asset_returns = row[RETURN_COLUMNS].to_numpy(dtype=float)

        # Rebalance to equal weights every month.
        turnover = np.sum(
            np.abs(target_weights - current_weights)
        )

        cost = TRANSACTION_COST * turnover

        gross_return = np.dot(
            target_weights,
            asset_returns
        )

        net_return = gross_return - cost

        # Holdings drift after monthly market returns.
        current_weights = calculate_drifted_weights(
            target_weights,
            asset_returns
        )

        result = {
            "Date": date,
            "Portfolio_Return": float(net_return),
            "Turnover": float(turnover),
            "Transaction_Cost": float(cost),
            "Gross_Return": float(gross_return)
        }

        for i, asset in enumerate(ASSETS):
            result[f"{asset}_Weight"] = float(current_weights[i])

        rows.append(result)

    return save_strategy_results("equal_weight", rows)


# ============================================================
# STRATEGY 3: BUY AND HOLD
# ============================================================

def evaluate_buy_hold(test_data):

    print("\nEvaluating Buy and Hold benchmark...")

    n_assets = len(ASSETS)

    current_weights = np.ones(n_assets) / n_assets

    rows = []

    for date, row in test_data.iterrows():

        asset_returns = row[RETURN_COLUMNS].to_numpy(dtype=float)

        # No rebalancing: weights naturally drift.
        gross_return = np.dot(
            current_weights,
            asset_returns
        )

        current_weights = calculate_drifted_weights(
            current_weights,
            asset_returns
        )

        result = {
            "Date": date,
            "Portfolio_Return": float(gross_return),
            "Turnover": 0.0,
            "Transaction_Cost": 0.0,
            "Gross_Return": float(gross_return)
        }

        for i, asset in enumerate(ASSETS):
            result[f"{asset}_Weight"] = float(current_weights[i])

        rows.append(result)

    return save_strategy_results("buy_hold", rows)


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("INVESTFOLIO - MARKET PPO OUT-OF-SAMPLE EVALUATION")
    print("=" * 60)

    # Load monthly data for benchmark strategies.
    env = MarketPortfolioEnv(
        start_date=START_OBSERVATION_DATE,
        end_date=TEST_END_DATE,
        transaction_cost=TRANSACTION_COST
    )

    test_data = env.data[
        (env.data.index >= TEST_START_DATE)
        & (env.data.index <= TEST_END_DATE)
    ].copy()

    env.close()

    if test_data.empty:
        raise ValueError("No test data found for 2023-2025.")

    expected_months = pd.period_range(
        "2023-01",
        "2025-12",
        freq="M"
    )

    actual_months = test_data.index.to_period("M")

    if not actual_months.equals(expected_months):
        raise ValueError(
            "Test dataset does not contain exactly 36 consecutive "
            "monthly observations from January 2023 to December 2025."
        )

    print("\nEvaluation period:")
    print(test_data.index[0], "to", test_data.index[-1])

    print("Number of monthly returns:", len(test_data))
    print("Initial capital:", INITIAL_CAPITAL)
    print("Transaction cost:", TRANSACTION_COST)

    # Run all three strategies.
    ppo_df = evaluate_ppo()

    equal_df = evaluate_equal_weight(test_data)

    buy_hold_df = evaluate_buy_hold(test_data)

    # Verify all strategies use identical evaluation dates.
    reference_dates = pd.to_datetime(test_data.index).normalize()

    for strategy_df in [ppo_df, equal_df, buy_hold_df]:

        strategy_dates = pd.to_datetime(
            strategy_df["Date"]
        ).dt.normalize()

        if not strategy_dates.equals(
            pd.Series(reference_dates)
        ):
            raise ValueError(
                "Strategy evaluation dates do not match."
            )

    # Calculate performance metrics.
    results = []

    strategy_data = {
        "Market PPO v1": ppo_df,
        "Equal Weight": equal_df,
        "Buy and Hold": buy_hold_df
    }

    for strategy_name, strategy_df in strategy_data.items():

        metrics = calculate_metrics(strategy_df)

        results.append({
            "Strategy": strategy_name,
            **metrics
        })

    comparison_df = pd.DataFrame(results)

    comparison_path = (
        OUTPUT_DIR / "market_ppo_v1_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # Display results.
    print("\n" + "=" * 60)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 60)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nComparison saved to:", comparison_path)

    print("\nAll evaluations completed successfully.")


if __name__ == "__main__":
    main()
