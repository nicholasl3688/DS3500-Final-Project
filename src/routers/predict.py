# Predict endpoint: POST /predict gives the chance a saved model's bond yield goes up next month, and saves it
import logging

from fastapi import APIRouter, Depends, HTTPException

from src.database import DEFAULT_DB_PATH, get_model
from src.models import PredictRequest, PredictResponse
from src.predictor import MODEL_DIR, make_prediction, save_prediction

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Predict"])


def get_db_path():
    """Which database the endpoint uses. Tests swap this for a temp database."""
    return DEFAULT_DB_PATH


def get_model_dir():
    """Where the model files are. Tests swap this for a temp folder."""
    return MODEL_DIR


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, db_path=Depends(get_db_path), model_dir=Depends(get_model_dir)):
    """Predict one month (newest if none is given) with one saved model, and save it."""
    model_info = get_model(request.model_id, db_path)
    if model_info is None:
        raise HTTPException(status_code=404, detail=f"No saved model with id {request.model_id}")

    try:
        result = make_prediction(model_info, request.month, request.what_if, db_path, model_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))  # model not trained yet
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))  # e.g. a month with no data

    save_prediction(result, db_path)
    return result
