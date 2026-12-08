import sqlite3
from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from src.database import DEFAULT_DB_PATH
from src.indicators import INDICATOR_INFO, indicator_catalog, indicator_history

router = APIRouter(tags=["indicators"])

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


class IndicatorInfo(BaseModel):
    name: str
    label: str
    unit: str
    kind: str
    first_month: Optional[str] = None
    last_month: Optional[str] = None


class IndicatorPoint(BaseModel):
    month: str
    value: float


class IndicatorHistory(BaseModel):
    name: str
    label: str
    unit: str
    count: int
    points: List[IndicatorPoint]


def get_db_path():
    """FastAPI dependency. Tests replace it with a temporary database."""
    return DEFAULT_DB_PATH


@router.get("/indicator-catalog", response_model=List[IndicatorInfo])
def get_indicator_catalog(db_path=Depends(get_db_path)):
    """List every indicator and the months it covers."""
    try:
        return indicator_catalog(db_path)
    except (sqlite3.Error, pd.errors.DatabaseError):
        raise HTTPException(status_code=500, detail="Could not read indicator data")


@router.get("/indicators", response_model=IndicatorHistory)
def get_indicators(
    series: str = Query(..., description="Indicator name from /indicator-catalog"),
    start: Optional[str] = Query(None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    end: Optional[str] = Query(None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    db_path=Depends(get_db_path),
):
    """Return one indicator's history, optionally limited to a month range."""
    if series not in INDICATOR_INFO:
        raise HTTPException(status_code=404, detail=f"Unknown indicator: {series}")
    if start and end and start > end:
        raise HTTPException(status_code=400, detail="start must not be after end")

    try:
        points = indicator_history(series, start, end, db_path)
    except (sqlite3.Error, pd.errors.DatabaseError):
        raise HTTPException(status_code=500, detail="Could not read indicator data")

    info = INDICATOR_INFO[series]
    return {
        "name": series,
        "label": info["label"],
        "unit": info["unit"],
        "count": len(points),
        "points": points,
    }
