# GET /compare-models?ids=1&ids=2 - put saved models side by side
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from src.compare import build_comparison
from src.database import get_predictions
from src.models import SavedModel
from src.routers.lab import find_model_or_404, get_db_path

router = APIRouter(tags=["Compare Models"])

MAX_MODELS = 4


class Score(BaseModel):
    model_id: int
    name: str
    accuracy: float
    brier: float
    avg_prob_up: float


class ComparePoint(BaseModel):
    month: str
    actual_up: int
    probs: Dict[str, float]


class CompareResponse(BaseModel):
    models: List[SavedModel]
    months_compared: int
    scores: List[Score]
    series: List[ComparePoint]
    best_brier_id: Optional[int] = None


@router.get("/compare-models", response_model=CompareResponse)
def compare_models(
    ids: List[int] = Query(..., description="Saved model ids, 2 to 4"),
    db_path=Depends(get_db_path),
):
    """Same test months, side by side: accuracy, Brier and each model's probabilities."""
    ids = list(dict.fromkeys(ids))  # drop repeats, keep order
    if not 2 <= len(ids) <= MAX_MODELS:
        raise HTTPException(status_code=400, detail=f"Pick 2 to {MAX_MODELS} different models")

    models = [find_model_or_404(i, db_path) for i in ids]
    if len({m['bond'] for m in models}) > 1:
        # "did the yield rise" is a different question for each bond
        raise HTTPException(status_code=400, detail="Models must use the same bond to be compared")
    predictions = {i: get_predictions(i, None, None, db_path) for i in ids}
    result = build_comparison(models, predictions)
    return {"models": models, **result}
