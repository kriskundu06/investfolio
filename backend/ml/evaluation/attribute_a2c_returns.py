"""Attribute saved A2C monthly returns to asset exposures and trading costs.

This is a post-evaluation analysis only: it loads saved CSV outputs and does not
load or train any reinforcement-learning model.
"""

import numpy as np
import pandas as pd

from backend.ml.environment.market_portfolio_env import ASSETS, FEATURES_PATH
from backend.ml.evaluation.evaluate_ppo_experiments import OUTPUT_DIR


A2C_RESULTS = OUTPUT_DIR / "market_a2c_v1_normalized_observations_test.csv"
ATTRIBUTION_PATH = OUTPUT_DIR / "a2c_monthly_attribution.csv"
SUMMARY_PATH = OUTPUT_DIR / "a2c_asset_attribution_summary.csv"
RETURN_COLUMNS = {asset: f"{asset}_return_1m" for asset in ASSETS}


def main():
    if not A2C_RESULTS.exists():
        raise FileNotFoundError(
            f"Missing {A2C_RESULTS}. Run evaluate_final_algorithms.py first."
        )
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing monthly feature data: {FEATURES_PATH}")

    strategy = pd.read_csv(A2C_RESULTS, parse_dates=["Date"])
    market = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)

    if len(strategy) != 36:
        raise ValueError(f"Expected 36 A2C evaluation months, found {len(strategy)}.")
    if strategy["Date"].duplicated().any() or market.index.duplicated().any():
        raise ValueError("Duplicate dates found in strategy or market data.")

    required = ["Date", "Gross_Return", "Portfolio_Return", "Transaction_Cost",
                "Turnover", *[f"{asset}_Target_Weight" for asset in ASSETS],
                *[f"{asset}_Weight" for asset in ASSETS]]
    missing_strategy = [column for column in required if column not in strategy.columns]
    missing_market = [column for column in RETURN_COLUMNS.values() if column not in market.columns]
    if missing_strategy or missing_market:
        raise ValueError(
            f"Missing strategy columns: {missing_strategy}; "
            f"missing market columns: {missing_market}"
        )

    market_returns = market[list(RETURN_COLUMNS.values())].copy()
    market_returns.columns = ASSETS
    market_returns.index = market_returns.index.to_period("M")
    strategy["Month"] = strategy["Date"].dt.to_period("M")
    if strategy["Month"].duplicated().any():
        raise ValueError("More than one strategy row maps to the same calendar month.")

    joined = strategy.merge(
        market_returns,
        left_on="Month",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    if joined[ASSETS].isna().any().any():
        missing_months = joined.loc[joined[ASSETS].isna().any(axis=1), "Month"].astype(str).tolist()
        raise ValueError(f"Market returns missing for evaluation months: {missing_months}")

    attribution = joined[["Date", "Gross_Return", "Transaction_Cost",
                          "Portfolio_Return", "Turnover"]].copy()
    previous_held = np.full(len(ASSETS), 1.0 / len(ASSETS), dtype=float)

    for asset in ASSETS:
        attribution[f"{asset}_Market_Return"] = joined[asset].astype(float)
        attribution[f"{asset}_Target_Weight"] = joined[f"{asset}_Target_Weight"].astype(float)
        attribution[f"{asset}_Gross_Contribution"] = (
            attribution[f"{asset}_Market_Return"] * attribution[f"{asset}_Target_Weight"]
        )

    gross_contribution_columns = [f"{asset}_Gross_Contribution" for asset in ASSETS]
    attribution["Contribution_Check"] = (
        attribution[gross_contribution_columns].sum(axis=1) - attribution["Gross_Return"]
    )
    if not np.allclose(attribution["Contribution_Check"], 0.0, atol=1e-8):
        raise ValueError("Asset gross contributions do not reconcile to portfolio gross returns.")

    cost_shares = []
    for row_index, row in joined.iterrows():
        target = np.array([row[f"{asset}_Target_Weight"] for asset in ASSETS], dtype=float)
        trades = np.abs(target - previous_held)
        total_traded = trades.sum()
        if total_traded > 0:
            shares = trades / total_traded
        else:
            shares = np.zeros(len(ASSETS), dtype=float)
        cost_shares.append(shares)
        previous_held = np.array([row[f"{asset}_Weight"] for asset in ASSETS], dtype=float)

    cost_shares = np.asarray(cost_shares)
    for index, asset in enumerate(ASSETS):
        attribution[f"{asset}_Transaction_Cost_Allocation"] = (
            attribution["Transaction_Cost"].to_numpy() * cost_shares[:, index]
        )
        attribution[f"{asset}_Net_Contribution"] = (
            attribution[f"{asset}_Gross_Contribution"]
            - attribution[f"{asset}_Transaction_Cost_Allocation"]
        )

    net_contribution_columns = [f"{asset}_Net_Contribution" for asset in ASSETS]
    attribution["Net_Contribution_Check"] = (
        attribution[net_contribution_columns].sum(axis=1) - attribution["Portfolio_Return"]
    )
    if not np.allclose(attribution["Net_Contribution_Check"], 0.0, atol=1e-8):
        raise ValueError("Asset net contributions do not reconcile to portfolio net returns.")

    summary_rows = []
    for asset in ASSETS:
        gross_col = f"{asset}_Gross_Contribution"
        cost_col = f"{asset}_Transaction_Cost_Allocation"
        net_col = f"{asset}_Net_Contribution"
        summary_rows.append({
            "asset": asset,
            "average_target_weight": attribution[f"{asset}_Target_Weight"].mean(),
            "average_monthly_market_return": attribution[f"{asset}_Market_Return"].mean(),
            "sum_gross_contribution_pct_points": attribution[gross_col].sum() * 100,
            "sum_allocated_transaction_cost_pct_points": attribution[cost_col].sum() * 100,
            "sum_net_contribution_pct_points": attribution[net_col].sum() * 100,
            "positive_contribution_months": int((attribution[net_col] > 0).sum()),
            "negative_contribution_months": int((attribution[net_col] < 0).sum()),
        })

    summary = pd.DataFrame(summary_rows).set_index("asset")
    attribution.to_csv(ATTRIBUTION_PATH, index=False)
    summary.to_csv(SUMMARY_PATH)

    print("A2C monthly asset attribution")
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nBest 5 months by net portfolio return:")
    print(attribution.nlargest(5, "Portfolio_Return")[
        ["Date", "Portfolio_Return", "Gross_Return", "Transaction_Cost", "OIL_Target_Weight"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nWorst 5 months by net portfolio return:")
    print(attribution.nsmallest(5, "Portfolio_Return")[
        ["Date", "Portfolio_Return", "Gross_Return", "Transaction_Cost", "OIL_Target_Weight"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nMonths with oil target allocation above 40%:")
    oil_heavy = attribution[attribution["OIL_Target_Weight"] > 0.40]
    if oil_heavy.empty:
        print("None")
    else:
        print(oil_heavy[["Date", "OIL_Target_Weight", "Gross_Return",
                         "Portfolio_Return", "Transaction_Cost"]].to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        ))

    print(f"\nSaved monthly attribution: {ATTRIBUTION_PATH}")
    print(f"Saved asset summary: {SUMMARY_PATH}")
    print("\nNote: transaction costs are allocated to assets in proportion to absolute trades.")
    print("Contribution totals are additive percentage-point attribution, not compounded returns.")


if __name__ == "__main__":
    main()
