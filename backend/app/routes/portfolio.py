from fastapi import APIRouter, HTTPException, Query
from stable_baselines3 import PPO

from backend.ml.config import PPO_MODEL_PATH
from backend.ml.environment.market_portfolio_env import MarketPortfolioEnv
from backend.app.services.model_inference import get_portfolio_recommendation

router = APIRouter()


@router.get("/portfolio")
def get_portfolio():
    env = MarketPortfolioEnv(
        start_date="2023-01-01",
        end_date="2025-12-31"
    )

    try:
        model = PPO.load(str(PPO_MODEL_PATH))
        observation, _ = env.reset()

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        weights = env._softmax(action)

        return {
            "SP500": float(weights[0]),
            "NASDAQ": float(weights[1]),
            "GOLD": float(weights[2]),
            "OIL": float(weights[3]),
            "NIFTY": float(weights[4])
        }
    finally:
        env.close()


@router.get("/portfolio/recommendation", tags=["Portfolio Recommendation"])
def portfolio_recommendation(
    model: str = Query(default="ppo", pattern="^(ppo|a2c)$")
):
    """Return a latest-observation recommendation from PPO or A2C."""
    try:
        return get_portfolio_recommendation(model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate {model.upper()} recommendation."
        ) from exc
