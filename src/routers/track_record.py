# GET /models/{id}/track-record - how one saved model did on its test months
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from src.database import get_predictions
from src.models import SavedModel
from src.routers.lab import MONTH_PATTERN, find_model_or_404, get_db_path
from src.track_record import build_track_record

router = APIRouter(tags=["Track Record"])


class WorstMiss(BaseModel):
    month: str
    prob_up: float
    actual_up: int


class Summary(BaseModel):
    months: int
    hits: int
    misses: int
    accuracy: float
    baseline_accuracy: float
    accuracy_lift: float
    up_share: float
    brier: float
    baseline_brier: float
    brier_skill: Optional[float] = None
    worst_miss: Optional[WorstMiss] = None


class SeriesPoint(BaseModel):
    month: str
    prob_up: float
    actual_up: int
    correct: bool
    rolling_accuracy: Optional[float] = None
    error: float
    rolling_error: Optional[float] = None


class CalibrationBand(BaseModel):
    band: str
    months: int
    avg_prob_up: Optional[float] = None
    actual_up_rate: Optional[float] = None


class TrackRecordResponse(BaseModel):
    model: SavedModel
    summary: Optional[Summary] = None
    series: List[SeriesPoint]
    calibration: List[CalibrationBand]


@router.get("/models/{model_id}/track-record", response_model=TrackRecordResponse)
def get_track_record(
    model_id: int,
    start: Optional[str] = Query(None, pattern=MONTH_PATTERN, description="First month, YYYY-MM"),
    end: Optional[str] = Query(None, pattern=MONTH_PATTERN, description="Last month, YYYY-MM"),
    db_path=Depends(get_db_path),
):
    """Accuracy, Brier, baselines, month-by-month results and calibration for one model."""
    model = find_model_or_404(model_id, db_path)
    if start and end and start > end:
        raise HTTPException(status_code=400, detail="start must not be after end")

    rows = get_predictions(model_id, start, end, db_path)
    return {"model": model, **build_track_record(rows)}
