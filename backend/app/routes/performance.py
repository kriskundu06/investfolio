from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from backend.app.services.model_inference import MODEL_CONFIGS, _load_policy
from backend.ml.config import TRAINING
from backend.ml.environment.market_portfolio_env import ASSETS, MarketPortfolioEnv

router = APIRouter()

OBSERVATION_START = "2022-12-01"
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2025-12-31")
SUPPORTED_MODELS = tuple(MODEL_CONFIGS)


def _run_model_backtest(model_key: str):
    """Run deterministic inference for a saved policy over the frozen 2023–2025 window.

    This is evaluation only: it never trains or updates a checkpoint.
    """
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model: {model_key}")

    config = MODEL_CONFIGS[model_key]
    model, normalization_env = _load_policy(model_key)
    env = MarketPortfolioEnv(
        start_date=OBSERVATION_START,
        end_date=TEST_END,
        transaction_cost=TRAINING["transaction_cost"],
        action_bound=config["action_bound"],
    )

    try:
        expected_dates = pd.period_range("2023-01", "2025-12", freq="M")
        test_dates = env.data.loc[
            (env.data.index >= TEST_START) & (env.data.index <= TEST_END)
        ].index
        if not test_dates.to_period("M").equals(expected_dates):
            raise ValueError("Dataset must contain exactly 36 consecutive test months.")

        observation, _ = env.reset(seed=TRAINING["seed"])
        portfolio_value = 1.0
        values = []
        returns = []
        dates = []

        while env.current_step < len(env.data) - 1:
            next_date = env.data.index[env.current_step + 1]
            if normalization_env is not None:
                policy_observation = normalization_env.normalize_obs(
                    observation[np.newaxis, :]
                )
            else:
                policy_observation = observation

            action, _ = model.predict(policy_observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)

            if TEST_START <= next_date <= TEST_END:
                net_return = float(
                    info["portfolio_return"] - info["transaction_cost"]
                )
                portfolio_value *= 1.0 + net_return
                dates.append(next_date.strftime("%Y-%m-%d"))
                returns.append(net_return)
                values.append(float(portfolio_value))

            if terminated or truncated:
                break

        if len(returns) != 36:
            raise ValueError(
                f"{config['name']} produced {len(returns)} test months; expected 36."
            )

        return _summarize_performance(dates, returns, values)
    finally:
        env.close()
        if normalization_env is not None:
            normalization_env.close()


def _summarize_performance(dates, returns, values):
    monthly_returns = np.asarray(returns, dtype=float)
    cumulative_values = np.asarray(values, dtype=float)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], cumulative_values)))[1:]
    drawdown = cumulative_values / running_peak - 1.0

    monthly_std = float(np.std(monthly_returns, ddof=1))
    downside_deviation = float(
        np.sqrt(np.mean(np.minimum(monthly_returns, 0.0) ** 2))
    )
    total_return = float(cumulative_values[-1] - 1.0)
    cagr = float(cumulative_values[-1] ** (12.0 / len(monthly_returns)) - 1.0)
    volatility = float(monthly_std * np.sqrt(12.0))
    sharpe = (
        float(np.mean(monthly_returns) / monthly_std * np.sqrt(12.0))
        if monthly_std > 0 else 0.0
    )
    sortino = (
        float(np.mean(monthly_returns) / downside_deviation * np.sqrt(12.0))
        if downside_deviation > 0 else 0.0
    )
    max_drawdown = float(np.min(drawdown))
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else 0.0

    return {
        "dates": dates,
        "portfolio_value": cumulative_values.tolist(),
        "returns": monthly_returns.tolist(),
        "drawdown": drawdown.tolist(),
        "metrics": {
            "total_return": total_return,
            "cagr": cagr,
            "volatility": volatility,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_drawdown,
            "calmar": calmar,
        },
        "model": None,
        "period": {"start": "2023-01", "end": "2025-12", "months": 36},
    }


@router.get("/performance")
def get_performance(
    model: str = Query(default="a2c", pattern="^(ppo|a2c|sac|sac_v2)$")
):
    try:
        result = _run_model_backtest(model)
        result["model"] = model
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to evaluate {model.upper()} performance."
        ) from exc


@router.get("/metrics")
def get_metrics(
    model: str = Query(default="a2c", pattern="^(ppo|a2c|sac|sac_v2)$")
):
    try:
        return _run_model_backtest(model)["metrics"]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to calculate {model.upper()} metrics."
        ) from exc
