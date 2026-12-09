# Model Lab endpoints: train a model, list saved models, get one, get its monthly predictions, delete one
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from src.database import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_IDS,
    MODEL_SORTS,
    delete_model,
    get_model,
    get_models,
    get_predictions,
    save_new_model,
)
from src.features import ALL_FEATURES
from src.modeling import DEFAULT_SETTINGS, LAB_BONDS, MODEL_TYPES, RETRAIN_MODES, run_lab
from src.models import Bond, LabOptions, PredictionsResponse, SavedModel, TrainRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Model Lab"])

MONTH_PATTERN = r"^\d{4}-\d{2}$"  # "YYYY-MM"
SortBy = Literal[tuple(MODEL_SORTS)]


def get_db_path():
    """Which database the endpoints use. Tests swap this for a temp database."""
    return DEFAULT_DB_PATH


def find_model_or_404(model_id, db_path):
    model = get_model(model_id, db_path)
    if model is None:
        raise HTTPException(status_code=404, detail=f"No saved model with id {model_id}")
    return model


@router.get("/lab/options", response_model=LabOptions)
def lab_options():
    """The choices the Model Lab page offers (bonds, model types, features) and the defaults."""
    return {
        "bonds": LAB_BONDS,
        "model_types": MODEL_TYPES,
        "retrain_modes": RETRAIN_MODES,
        "features": ALL_FEATURES,
        "default_settings": DEFAULT_SETTINGS,
        "default_model_ids": DEFAULT_MODEL_IDS,
    }


@router.get("/models/{model_id}/predictions", response_model=PredictionsResponse)
def model_predictions(
    model_id: int,
    start: str | None = Query(None, pattern=MONTH_PATTERN, description="First month, YYYY-MM"),
    end: str | None = Query(None, pattern=MONTH_PATTERN, description="Last month, YYYY-MM"),
    db_path=Depends(get_db_path),
):
    """One model's test-month predictions (probability, what happened, Brier), oldest first."""
    find_model_or_404(model_id, db_path)
    rows = get_predictions(model_id, start, end, db_path)
    return {"model_id": model_id, "predictions": rows}


@router.get("/models", response_model=list[SavedModel])
def list_models(
    bond: Bond | None = None,
    sort_by: SortBy = "brier",
    limit: int = Query(20, ge=1, le=100),
    db_path=Depends(get_db_path),
):
    """Saved models, best first (lowest Brier by default)."""
    return get_models(bond, sort_by, limit, db_path)


@router.get("/models/{model_id}", response_model=SavedModel)
def one_model(model_id: int, db_path=Depends(get_db_path)):
    """One saved model's settings, scores and weights."""
    return find_model_or_404(model_id, db_path)


# Plain def (not async): training takes a few seconds, and FastAPI runs plain
# functions in a separate thread so other requests aren't stuck waiting.
@router.post("/train", response_model=SavedModel, status_code=201)
def train(request: TrainRequest, db_path=Depends(get_db_path)):
    """Train a model with these settings, save it and its predictions, and return it."""
    try:
        result = run_lab(request.model_dump(), db_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    new_id = save_new_model(result, db_path=db_path)
    logger.info(f"Saved lab model {new_id} ({request.name}, {request.bond}, brier {result['brier']})")
    return get_model(new_id, db_path)


@router.delete("/models/{model_id}", status_code=204)
def remove_model(model_id: int, db_path=Depends(get_db_path)):
    """Delete a saved model (used by Discard). The 3 default models can't be deleted."""
    if model_id in DEFAULT_MODEL_IDS.values():
        raise HTTPException(status_code=403, detail="The default models can't be deleted")
    find_model_or_404(model_id, db_path)
    delete_model(model_id, db_path)
    logger.info(f"Deleted lab model {model_id}")
