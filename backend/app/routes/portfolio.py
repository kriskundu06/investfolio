from fastapi import APIRouter, HTTPException, Query

from backend.app.services.model_inference import get_portfolio_recommendation

router = APIRouter()

SUPPORTED_MODELS = "a2c, ppo, sac, sac_v2"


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
    model: str = Query(default="a2c", pattern="^(ppo|a2c|sac|sac_v2)$")
):
    """Return allocation weights; A2C is default, other models are selectable."""
    result = _recommendation_or_http_error(model)
    return result["weights"]


@router.get("/portfolio/recommendation", tags=["Portfolio Recommendation"])
def portfolio_recommendation(
    model: str = Query(default="a2c", pattern="^(ppo|a2c|sac|sac_v2)$")
):
    """Return model metadata and latest-observation allocation recommendation."""
    return _recommendation_or_http_error(model)
