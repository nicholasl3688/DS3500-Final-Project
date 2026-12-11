from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.features import ALL_FEATURES
from src.modeling import DEFAULT_SETTINGS, LAB_BONDS, MODEL_TYPES, RETRAIN_MODES

# Allowed values come from the lists in modeling.py / features.py,
# so adding a bond or feature there updates the API rules too.
Bond = Literal[tuple(LAB_BONDS)]
ModelType = Literal[tuple(MODEL_TYPES)]
RetrainMode = Literal[tuple(RETRAIN_MODES)]
Feature = Literal[tuple(ALL_FEATURES)]


class HealthResponse(BaseModel):
    status: str
    version: str


class TrainRequest(BaseModel):
    """What the Model Lab sends to POST /train. Anything left out uses the default settings."""

    name: str = Field("unnamed", min_length=1, max_length=60)
    bond: Bond = DEFAULT_SETTINGS["bond"]
    model_type: ModelType = DEFAULT_SETTINGS["model_type"]
    features: list[Feature] = Field(
        default_factory=lambda: list(DEFAULT_SETTINGS["features"]), min_length=1
    )
    train_start: int = DEFAULT_SETTINGS["train_start"]
    train_end: int = DEFAULT_SETTINGS["train_end"]
    move_cutoff: float = Field(DEFAULT_SETTINGS["move_cutoff"], ge=0, le=0.5)
    retrain: RetrainMode = DEFAULT_SETTINGS["retrain"]

    @model_validator(mode="after")
    def check_years(self):
        if self.train_start >= self.train_end:
            raise ValueError("train_start must be before train_end")
        return self


class LabOptions(BaseModel):
    """Everything the Model Lab page needs to draw its controls."""

    bonds: list[str]
    model_types: list[str]
    retrain_modes: list[str]
    features: list[str]  # every feature you can tick
    default_settings: dict  # what the default model uses (pre-ticks the boxes)
    default_model_ids: dict[str, int]  # bond -> id of its default model (to compare against)


class SavedModel(BaseModel):
    """One row from the saved_models table: the settings plus how it scored."""

    id: int
    name: str
    created_at: str | None = None
    bond: str
    model_type: str
    features: list[str]
    train_start: int
    train_end: int
    move_cutoff: float
    retrain: str
    accuracy: float | None = None
    accuracy_real_moves: float | None = None
    brier: float | None = None
    n_test: int | None = None
    weights: dict[str, float] | None = None  # None for gradient boosting (it has no weights)


class PredictionRow(BaseModel):
    """One test month for one model."""

    month: str  # "YYYY-MM"
    prob_up: float
    actual_up: int  # 1 = yield went up that month, 0 = it didn't
    brier: float


class PredictionsResponse(BaseModel):
    """A model's monthly predictions, for the graphs."""

    model_id: int
    predictions: list[PredictionRow]

class PredictRequest(BaseModel):
    """What the Predict page sends to POST /predict. Leave month out for the latest month."""

    model_id: int = Field(1, ge=1)  # 1-3 are the defaults, higher ids come from the Model Lab
    month: str | None = Field(None, pattern=r"^\d{4}-\d{2}$")  # "YYYY-MM"
    what_if: dict[Feature, float] = Field(default_factory=dict)  # slider values that replace the real ones


class PredictResponse(BaseModel):
    """One prediction, as the Predict page shows it."""

    model_id: int
    model_name: str
    bond: str
    month: str
    probability_up: float
    leaning: str  # "up" or "down"
    actual_up: int | None = None  # what really happened (None for the newest month)
    features: dict[str, float]  # the values the model used
    model_version: str  # e.g. "model_1"