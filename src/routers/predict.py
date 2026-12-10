# Predict endpoint: POST /predict gives the chance a bond's yield goes up next month, and saves it
import logging
 
from fastapi import APIRouter, Depends, HTTPException
 
from src.database import DEFAULT_DB_PATH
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
    """Predict one bond for one month (newest month if none is given) and save it."""
    try:
        result = make_prediction(request.bond, request.month, request.what_if, db_path, model_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))  # model not trained yet
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))  # e.g. a month with no data
 
    save_prediction(result, db_path)
    return result