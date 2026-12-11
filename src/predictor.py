# Predict feature: uses a saved model (a default or one from the Model Lab) to give the chance its bond's yield goes up next month
import logging
from pathlib import Path

import joblib
import pandas as pd

from src.database import DEFAULT_DB_PATH, DEFAULT_MODEL_IDS, get_connection
from src.features import TARGET_COLUMN, build_features, latest_row
from src.modeling import build_final_model

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load_model(model_info, db_path=DEFAULT_DB_PATH, model_dir=MODEL_DIR):
    """Get a trained model for one saved_models row.

    The 3 defaults have a model file (made by scripts/train.py), so we load it.
    Model Lab models only have their settings saved, so we train them again from those settings.
    """
    if model_info["id"] in DEFAULT_MODEL_IDS.values():
        path = Path(model_dir) / f"default_{model_info['bond']}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"No model file at {path}. Run python -m scripts.train first.")
        return joblib.load(path)
    logger.info(f"Retraining Model Lab model {model_info['id']} from its saved settings")
    return build_final_model(model_info, db_path)


def pick_row(df, features, month=None):
    """The features for one month. No month means the newest month."""
    if month is None or month == df["as_of"].iloc[-1]:
        row, _ = latest_row(df, features)  # _ = which values were filled in (latest_row logs them)
        return row
    matches = df[df["as_of"] == month]
    if matches.empty:
        raise ValueError(f"No data for {month}")
    row = matches.iloc[0]
    if row[features].isna().any():
        raise ValueError(f"{month} is missing some feature values, pick another month")
    return row


def make_prediction(model_info, month=None, what_if=None, db_path=DEFAULT_DB_PATH, model_dir=MODEL_DIR):
    """Predict one month with one saved model. what_if replaces some feature values (the sliders)."""
    features = model_info["features"]  # each model has its own list of features
    model = load_model(model_info, db_path, model_dir)
    df = build_features(model_info["bond"], db_path)
    row = pick_row(df, features, month)

    values = {name: float(row[name]) for name in features}
    for name, value in (what_if or {}).items():
        if name not in features:
            raise ValueError(f"'{name}' is not one of this model's features: {features}")
        values[name] = value

    table = pd.DataFrame([values], columns=features)  # one row, same columns as in training
    probability = float(model.predict_proba(table)[0][1])  # column 1 = chance of "up"

    actual = row[TARGET_COLUMN]
    return {
        "model_id": model_info["id"],
        "model_name": model_info["name"],
        "bond": model_info["bond"],
        "month": row["as_of"],
        "probability_up": round(probability, 3),
        "leaning": "up" if probability >= 0.5 else "down",
        "actual_up": None if pd.isna(actual) else int(actual),
        "features": values,
        "model_version": f"model_{model_info['id']}",
    }


def save_prediction(result, db_path=DEFAULT_DB_PATH):
    """Add one prediction to the predictions table."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO predictions (as_of, probability_up, prediction, model_version) "
            "VALUES (?, ?, ?, ?)",
            (result["month"], result["probability_up"], result["leaning"], result["model_version"]),
        )
        conn.commit()
    finally:
        conn.close()
    logger.info(f"Saved prediction: {result['model_version']} {result['month']} -> {result['probability_up']}")