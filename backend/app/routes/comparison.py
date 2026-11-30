from fastapi import APIRouter

router = APIRouter(
    prefix="/comparison",
    tags=["Model Comparison"],
)

# Frozen results from the completed 2023–2025 comparison.
# This endpoint reports the recorded experiment results; it does not run models.
MODEL_RESULTS = [
    {
        "name": "A2C v1 (default RL candidate)",
        "total_return": 0.8462,
        "cagr": 0.2268,
        "volatility": 0.0880,
        "sharpe": 2.3848,
        "sortino": 6.1477,
        "max_drawdown": -0.0551,
        "calmar": 4.1176,
        "average_turnover": 0.3171,
        "category": "rl_candidate",
    },
    {
        "name": "PPO v1",
        "total_return": 0.4932,
        "cagr": 0.1430,
        "volatility": 0.1212,
        "sharpe": 1.1696,
        "sortino": 1.7581,
        "max_drawdown": -0.1153,
        "calmar": 1.2403,
        "average_turnover": 0.4508,
        "category": "research",
    },
    {
        "name": "SAC v1",
        "total_return": 0.5531,
        "cagr": 0.1581,
        "volatility": 0.1128,
        "sharpe": 1.3646,
        "sortino": 2.2814,
        "max_drawdown": -0.0766,
        "calmar": 2.0648,
        "average_turnover": 0.4855,
        "category": "research",
    },
    {
        "name": "SAC v2 (200k)",
        "total_return": 0.5113,
        "cagr": 0.1476,
        "volatility": 0.1153,
        "sharpe": 1.2570,
        "sortino": 2.0316,
        "max_drawdown": -0.0832,
        "calmar": 1.7744,
        "average_turnover": 0.4743,
        "category": "research",
    },
    {
        "name": "Equal Weight",
        "total_return": 0.6760,
        "cagr": 0.1879,
        "volatility": 0.0797,
        "sharpe": 2.2137,
        "sortino": 5.9236,
        "max_drawdown": -0.0500,
        "calmar": 3.7546,
        "average_turnover": 0.0286,
        "category": "benchmark",
    },
    {
        "name": "Buy and Hold",
        "total_return": 0.7527,
        "cagr": 0.2057,
        "volatility": 0.0801,
        "sharpe": 2.3913,
        "sortino": 6.9604,
        "max_drawdown": -0.0449,
        "calmar": 4.5763,
        "average_turnover": 0.0,
        "category": "benchmark",
    },
]


@router.get("")
def get_model_comparison():
    return {
        "period": {"start": "2023-01", "end": "2025-12", "months": 36},
        "caveat": (
            "The 2023–2025 window was repeatedly used during model selection "
            "and is not an untouched final holdout. Results are historical and "
            "do not establish future performance."
        ),
        "models": MODEL_RESULTS,
    }
