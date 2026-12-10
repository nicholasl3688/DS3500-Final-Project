# Predict feature: loads a bond's saved default model and gives the chance its yield goes up next month
import logging
from pathlib import Path

import joblib
import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection
from src.features import TARGET_COLUMN, build_features, latest_row
from src.modeling import DEFAULT_SETTINGS

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FEATURES = DEFAULT_SETTINGS["features"]  # the 6 features the default models were trained on


def load_model(bond, model_dir=MODEL_DIR):
    """Load the saved default model for one bond (made by scripts/train.py)."""
    path = Path(model_dir) / f"default_{bond}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No model file at {path}. Run python -m scripts.train first.")
    return joblib.load(path)


def pick_row(df, month=None):
    """The features for one month. No month means the newest month."""
    if month is None:
        row, _ = latest_row(df, FEATURES)  # _ = which values were filled in (latest_row logs them)
        return row
    matches = df[df["as_of"] == month]
    if matches.empty:
        raise ValueError(f"No data for {month}")
    row = matches.iloc[0]
    if row[FEATURES].isna().any():
        raise ValueError(f"{month} is missing some feature values, pick another month")
    return row


def make_prediction(bond, month=None, what_if=None, db_path=DEFAULT_DB_PATH, model_dir=MODEL_DIR):
    """Predict one bond for one month. what_if replaces some feature values (the sliders)."""
    model = load_model(bond, model_dir)
    df = build_features(bond, db_path)
    row = pick_row(df, month)

    values = {name: float(row[name]) for name in FEATURES}
    for name, value in (what_if or {}).items():
        if name not in FEATURES:
            raise ValueError(f"'{name}' is not one of the model's features: {FEATURES}")
        values[name] = value

    table = pd.DataFrame([values], columns=FEATURES)  # one row, same columns as in training
    probability = float(model.predict_proba(table)[0][1])  # column 1 = chance of "up"

    actual = row[TARGET_COLUMN]
    return {
        "bond": bond,
        "month": row["as_of"],
        "probability_up": round(probability, 3),
        "leaning": "up" if probability >= 0.5 else "down",
        "actual_up": None if pd.isna(actual) else int(actual),
        "features": values,
        "model_version": f"default_{bond}",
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

