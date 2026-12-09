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
RETRAIN_MODES = ["none", "yearly", "monthly"]  # how often to retrain during the test period
REAL_MOVE = 0.10  # a month counts as a "real move" if the yield changed at least this much

# The settings the default (saved) models use
DEFAULT_SETTINGS = {
    "bond": "gs10",
    "model_type": "logreg",
    "features": DEFAULT_FEATURES,
    "train_start": 1976,
    "train_end": 2014,
    "move_cutoff": 0.10,
    "retrain": "monthly",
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
    if s["retrain"] not in RETRAIN_MODES:
        raise ValueError(f"retrain must be one of {RETRAIN_MODES}")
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

    Train = train_start..train_end (tiny moves get dropped later, in fit_on).
    Test  = every month after train_end (tiny moves kept, so the score is honest).
    """
    df = build_features(settings["bond"], db_path)
    rows = training_rows(df, settings["features"])
    year = rows["as_of"].str[:4].astype(int)

    train = rows[(year >= settings["train_start"]) & (year <= settings["train_end"])]
    test = rows[year > settings["train_end"]]
    return train, test


def make_pipeline(model_type):
    """An untrained scaler + model bundle."""
    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000)
    else:
        model = HistGradientBoostingClassifier(max_depth=3, random_state=0)
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def fit_on(rows, s):
    """Drop tiny-move months, then train a fresh model on what's left."""
    rows = rows[rows["next_change"].abs() >= s["move_cutoff"]]
    if rows[TARGET_COLUMN].nunique() < 2:
        raise ValueError("not enough training months for these settings")
    model = make_pipeline(s["model_type"])
    model.fit(rows[s["features"]], rows[TARGET_COLUMN])
    return model


def build_model(settings, db_path=DEFAULT_DB_PATH):
    """Train one model on train_start..train_end and return it."""
    s = check_settings(settings)
    train, _ = split_rows(s, db_path)
    model = fit_on(train, s)
    logger.info(f"Trained {s['model_type']} for {s['bond']} on data through {s['train_end']}")
    return model


def predict_test_months(model, s, db_path=DEFAULT_DB_PATH):
    """P(yield goes up) for every test month. Returns (test_rows, probs).

    retrain="none":    use the one model trained through train_end for every month.
    retrain="yearly":  every January, retrain on all months before it.
    retrain="monthly": before every month, retrain on all months before it.
    """
    train, test = split_rows(s, db_path)
    if test.empty:
        raise ValueError("no test months after train_end")
    features = s["features"]

    if s["retrain"] == "none":
        return test, model.predict_proba(test[features])[:, 1]

    # Walk forward: line up train + test in time order and step through the test months
    timeline = pd.concat([train, test])
    probs = []
    current_model = None
    last_key = None
    for k in range(len(test)):
        pos = len(train) + k  # where this test month sits in the timeline
        month = timeline.iloc[pos]["as_of"]
        key = month if s["retrain"] == "monthly" else month[:4]  # new month, or new year?
        if key != last_key:
            current_model = fit_on(timeline.iloc[:pos], s)  # only months BEFORE this one
            last_key = key
        probs.append(current_model.predict_proba(timeline.iloc[[pos]][features])[0, 1])
    return test, np.array(probs)


def build_final_model(settings, db_path=DEFAULT_DB_PATH):
    """Train one model on every month from train_start to the latest month.

    This is the most up-to-date version, used for live predictions and for the
    weights chart when retraining is on.
    """
    s = check_settings(settings)
    train, test = split_rows(s, db_path)
    return fit_on(pd.concat([train, test]), s)


def score(test, probs):
    """Accuracy, accuracy on real moves, Brier and month count for test predictions."""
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


def monthly_rows(test, probs):
    """One dict per test month, shaped like a model_predictions row."""
    rows = []
    for month, actual, p in zip(test["as_of"], test[TARGET_COLUMN], probs):
        rows.append(
            {
                "month": month,
                "prob_up": round(float(p), 4),
                "actual_up": int(actual),
                "brier": round(float((p - actual) ** 2), 4),
            }
        )
    return rows


def evaluate(model, settings, db_path=DEFAULT_DB_PATH):
    """Score the model on the test months (everything after train_end)."""
    s = check_settings(settings)
    test, probs = predict_test_months(model, s, db_path)
    return score(test, probs)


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

    Returns one dict shaped like a saved_models row, plus a "predictions" list
    (one per test month), ready for save_new_model().

    Weights come from the newest model: the one trained through train_end if
    retrain is "none", otherwise the one trained on every month up to today.
    """
    s = check_settings(settings)
    model = build_model(s, db_path)
    test, probs = predict_test_months(model, s, db_path)
    weights_model = model if s["retrain"] == "none" else build_final_model(s, db_path)
    return {
        **s,
        **score(test, probs),
        "weights": get_weights(weights_model, s["features"]),
        "predictions": monthly_rows(test, probs),
    }
