from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


router = APIRouter(
    prefix="/portfolio",
    tags=["Custom Portfolio Backtest"]
)

FEATURES_PATH = Path("data/processed/monthly_features.csv")

ASSETS = ["SP500", "NASDAQ", "GOLD", "OIL", "NIFTY"]

RETURN_COLUMNS = [
    f"{asset}_return_1m"
    for asset in ASSETS
]

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
TRANSACTION_COST_RATE = 0.001


class BacktestRequest(BaseModel):
    weights: Dict[str, float]
    initial_capital: float = Field(gt=0)


def calculate_metrics(
    returns: pd.Series,
    portfolio_values: pd.Series,
    dates: pd.DatetimeIndex,
    initial_capital: float,
    allocation_date: pd.Timestamp
):
    returns = returns.dropna()

    years = (
        dates[-1] - allocation_date
    ).days / 365.25

    total_return = (
        portfolio_values.iloc[-1] / initial_capital
    ) - 1

    cagr = (
        (portfolio_values.iloc[-1] / initial_capital)
        ** (1 / years) - 1
    ) if years > 0 else 0.0

    monthly_volatility = returns.std()

    volatility = (
        monthly_volatility * np.sqrt(12)
        if pd.notna(monthly_volatility)
        else 0.0
    )

    sharpe = (
        returns.mean() / monthly_volatility * np.sqrt(12)
        if pd.notna(monthly_volatility) and monthly_volatility > 0
        else 0.0
    )

    negative_returns = returns[returns < 0]
    downside_deviation = negative_returns.std()

    sortino = (
        returns.mean() / downside_deviation * np.sqrt(12)
        if pd.notna(downside_deviation) and downside_deviation > 0
        else 0.0
    )

    # Include initial capital when calculating the running peak.
    values_with_initial = pd.concat([
        pd.Series([initial_capital]),
        portfolio_values.reset_index(drop=True)
    ])

    drawdown = (
        values_with_initial / values_with_initial.cummax()
    ) - 1

    max_drawdown = float(drawdown.min())

    calmar = (
        cagr / abs(max_drawdown)
        if max_drawdown < 0
        else 0.0
    )

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_drawdown,
        "calmar": float(calmar)
    }

@router.post("/backtest")
def backtest_custom_portfolio(request: BacktestRequest):

    # 1. Validate submitted allocation
    if set(request.weights.keys()) != set(ASSETS):
        raise HTTPException(
            status_code=400,
            detail=f"Weights must contain exactly: {ASSETS}"
        )

    weights = np.array(
        [request.weights[asset] for asset in ASSETS],
        dtype=float
    )

    if not np.all(np.isfinite(weights)):
        raise HTTPException(
            status_code=400,
            detail="Weights must contain valid finite numbers."
        )

    if np.any(weights < 0):
        raise HTTPException(
            status_code=400,
            detail="Negative asset weights are not supported."
        )

    if not np.isclose(weights.sum(), 1.0, atol=1e-4):
        raise HTTPException(
            status_code=400,
            detail="Portfolio weights must add up to 100%."
        )

    # Remove tiny floating-point differences.
    weights = weights / weights.sum()

    # 2. Load the same historical feature data used by the market PPO.
    if not FEATURES_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Historical data file not found: {FEATURES_PATH}"
        )

    data = pd.read_csv(
        FEATURES_PATH,
        index_col=0,
        parse_dates=True
    )

    missing_columns = [
        column for column in RETURN_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=500,
            detail=f"Missing return columns: {missing_columns}"
        )

    data = data.loc[
        (data.index >= START_DATE) &
        (data.index <= END_DATE)
    ].copy()

    data = data.dropna(subset=RETURN_COLUMNS)

    if len(data) < 2:
        raise HTTPException(
            status_code=500,
            detail="Not enough historical data for the requested backtest."
        )

    # The first row (January 2023) is the allocation date.
    # The first investment return is therefore February 2023.
    asset_returns = data[RETURN_COLUMNS].iloc[1:].copy()

    if not np.isfinite(asset_returns.to_numpy()).all():
        raise HTTPException(
            status_code=500,
            detail="Historical returns contain invalid values."
        )

    dates = asset_returns.index

    # 3. Apply the initial allocation and transaction cost.
    equal_weights = np.ones(len(ASSETS)) / len(ASSETS)

    initial_turnover = float(
        np.abs(weights - equal_weights).sum()
    )

    initial_transaction_cost = (
        TRANSACTION_COST_RATE * initial_turnover
    )

    initial_capital = float(request.initial_capital)

    portfolio_value = (
        initial_capital * (1 - initial_transaction_cost)
    )

    current_weights = weights.copy()

    portfolio_values = []
    monthly_returns = []
    drawdowns = []
    asset_contributions = {
        asset: 0.0 for asset in ASSETS
    }

    # 4. Simulate a buy-and-hold portfolio.
    for row_number, (_, row) in enumerate(asset_returns.iterrows()):

        monthly_asset_returns = row.to_numpy(dtype=float)

        previous_value = portfolio_value

        # Dollar contribution from each asset before market movement.
        for index, asset in enumerate(ASSETS):
            asset_contributions[asset] += (
                previous_value
                * current_weights[index]
                * monthly_asset_returns[index]
            )

        # Portfolio return using the weights held at the start
        # of this month.
        gross_portfolio_return = float(
            np.dot(current_weights, monthly_asset_returns)
        )

        portfolio_value = (
            previous_value * (1 + gross_portfolio_return)
        )

        # Update weights naturally as asset prices change.
        asset_values = (
            current_weights * (1 + monthly_asset_returns)
        )

        current_weights = (
            asset_values / asset_values.sum()
        )

        # First monthly return includes the initial transaction cost.
        if row_number == 0:
            monthly_return = (
                portfolio_value / initial_capital
            ) - 1
        else:
            monthly_return = (
                portfolio_value / previous_value
            ) - 1

        portfolio_values.append(float(portfolio_value))
        monthly_returns.append(float(monthly_return))

    values_series = pd.Series(
        portfolio_values,
        index=dates
    )

    returns_series = pd.Series(
        monthly_returns,
        index=dates
    )

    drawdown_series = (
        values_series / values_series.cummax()
    ) - 1

    # Include the initial capital as the starting point for drawdown.
    running_peak = initial_capital
    drawdown_values = []

    for value in portfolio_values:
        running_peak = max(running_peak, value)
        drawdown_values.append(
            float(value / running_peak - 1)
        )

    # 5. Calculate portfolio metrics.
    metrics = calculate_metrics(
        returns_series,
        values_series,
        dates,
        initial_capital,
        data.index[0]
    )   

    total_profit = portfolio_value - initial_capital

    contribution_details = {}

    for asset, contribution in asset_contributions.items():
        contribution_details[asset] = {
            "amount": float(contribution),
            "percentage_of_profit": (
                float(contribution / total_profit * 100)
                if abs(total_profit) > 1e-9
                else 0.0
            )
        }

    # 6. Return dashboard-ready data.
    return {
        "period": {
            "start": dates[0].strftime("%Y-%m-%d"),
            "end": dates[-1].strftime("%Y-%m-%d"),
            "months": len(dates)
        },
        "initial_capital": initial_capital,
        "final_value": float(portfolio_value),
        "profit_loss": float(total_profit),
        "initial_transaction_cost": float(
            initial_capital * initial_transaction_cost
        ),
        "initial_turnover": initial_turnover,
        "initial_weights": {
            asset: float(weights[index])
            for index, asset in enumerate(ASSETS)
        },
        "ending_weights": {
            asset: float(current_weights[index])
            for index, asset in enumerate(ASSETS)
        },
        "metrics": metrics,
        "asset_contributions": contribution_details,
        "dates": [
            date.strftime("%Y-%m-%d")
            for date in dates
        ],
        "portfolio_values": portfolio_values,
        "monthly_returns": monthly_returns,
        "drawdown": drawdown_values,
        "methodology": {
            "type": "buy_and_hold",
            "transaction_cost_rate": TRANSACTION_COST_RATE,
            "rebalancing": False,
            "note": (
                "Initial allocation transaction cost is applied once. "
                "Weights drift naturally with asset returns; no periodic "
                "rebalancing is performed."
            )
        }
    }