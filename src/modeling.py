# trains a model from Model Lab settings, scores it, and pulls out its weights
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.database import DEFAULT_DB_PATH
from src.features import (
    ALL_FEATURES,
    DEFAULT_FEATURES,
    TARGET_COLUMN,
    build_features,
    training_rows,
)

logger = logging.getLogger(__name__)

LAB_BONDS = ["gs2", "gs5", "gs10"]
MODEL_TYPES = ["logreg", "hgb"]  # logistic regression, gradient boosting
REAL_MOVE = 0.10  # a month counts as a "real move" if the yield changed at least this much

# The settings the default (saved) models use
DEFAULT_SETTINGS = {
    "bond": "gs10",
    "model_type": "logreg",
    "features": DEFAULT_FEATURES,
    "train_start": 1976,
    "train_end": 2014,
    "move_cutoff": 0.10,
}


def check_settings(settings):
    """Fill in missing settings with the defaults and make sure they make sense.

    Returns a new dict. Raises ValueError if something is off.
    """
    s = {**DEFAULT_SETTINGS, **settings}
    s["features"] = list(s["features"])

    if s["bond"] not in LAB_BONDS:
        raise ValueError(f"bond must be one of {LAB_BONDS}")
    if s["model_type"] not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}")
    if not s["features"]:
        raise ValueError("pick at least one feature")
    unknown = [f for f in s["features"] if f not in ALL_FEATURES]
    if unknown:
        raise ValueError(f"unknown features: {unknown}")
    if s["train_start"] >= s["train_end"]:
        raise ValueError("train_start must be before train_end")
    if not 0 <= s["move_cutoff"] <= 0.5:
        raise ValueError("move_cutoff must be between 0 and 0.5")
    return s


def split_rows(settings, db_path=DEFAULT_DB_PATH):
    """Get the training months and the test months for these settings.

    Train = train_start..train_end, minus tiny-move months.
    Test  = every month after train_end (tiny moves kept, so the score is honest).
    """
    df = build_features(settings["bond"], db_path)
    rows = training_rows(df, settings["features"])
    year = rows["as_of"].str[:4].astype(int)

    train = rows[(year >= settings["train_start"]) & (year <= settings["train_end"])]
    train = train[train["next_change"].abs() >= settings["move_cutoff"]]
    test = rows[year > settings["train_end"]]
    return train, test


def make_pipeline(model_type):
    """An untrained scaler + model bundle."""
    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000)
    else:
        model = HistGradientBoostingClassifier(max_depth=3, random_state=0)
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def build_model(settings, db_path=DEFAULT_DB_PATH):
    """Train a model with these settings and return it."""
    s = check_settings(settings)
    train, _ = split_rows(s, db_path)
    if train[TARGET_COLUMN].nunique() < 2:
        raise ValueError("not enough training months for these settings")

    model = make_pipeline(s["model_type"])
    model.fit(train[s["features"]], train[TARGET_COLUMN])
    logger.info(f"Trained {s['model_type']} for {s['bond']} on {len(train)} months")
    return model


def evaluate(model, settings, db_path=DEFAULT_DB_PATH):
    """Score a trained model on the test months (everything after train_end)."""
    s = check_settings(settings)
    _, test = split_rows(s, db_path)
    if test.empty:
        raise ValueError("no test months after train_end")

    probs = model.predict_proba(test[s["features"]])[:, 1]
    actual = test[TARGET_COLUMN].to_numpy()
    calls = (probs >= 0.5).astype(float)
    real = (test["next_change"].abs() >= REAL_MOVE).to_numpy()

    return {
        "accuracy": round(float(accuracy_score(actual, calls)), 4),
        "accuracy_real_moves": round(float(accuracy_score(actual[real], calls[real])), 4)
        if real.any()
        else None,
        "brier": round(float(brier_score_loss(actual, probs)), 4),
        "n_test": int(len(test)),
    }


def get_weights(model, features):
    """{feature: weight} for logistic regression, None for gradient boosting.

    Features are scaled first, so the weights can be compared with each other:
    bigger number = bigger effect. Positive pushes toward "yield goes up".
    """
    inner = model.named_steps["model"]
    if not hasattr(inner, "coef_"):
        return None
    return {f: round(float(w), 4) for f, w in zip(features, inner.coef_[0])}


def run_lab(settings, db_path=DEFAULT_DB_PATH):
    """Train, score, and get weights in one go.

    Returns one dict shaped like a saved_models row, ready for save_new_model().
    """
    s = check_settings(settings)
    model = build_model(s, db_path)
    scores = evaluate(model, s, db_path)
    return {**s, **scores, "weights": get_weights(model, s["features"])}
