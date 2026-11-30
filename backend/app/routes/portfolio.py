from fastapi import APIRouter, HTTPException, Query

from backend.app.services.model_inference import get_portfolio_recommendation
from backend.ml.environment.market_portfolio_env import ASSETS

router = APIRouter()


def _recommendation_or_http_error(model: str):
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


@router.get("/portfolio")
def get_portfolio(
    model: str = Query(default="a2c", pattern="^(ppo|a2c)$")
):
    """Return allocation weights; A2C is default, PPO is explicitly selectable."""
    result = _recommendation_or_http_error(model)
    return result["weights"]


@router.get("/portfolio/recommendation", tags=["Portfolio Recommendation"])
def portfolio_recommendation(
    model: str = Query(default="a2c", pattern="^(ppo|a2c)$")
):
    """Return model metadata and latest-observation allocation recommendation."""
    return _recommendation_or_http_error(model)
