# trains the default model, saves it to models/, and saves it + its monthly predictions to SQLite (id 1)
import logging
import sys
from pathlib import Path

import joblib

from data_pipeline.utils import setup_logging
from src.database import DEFAULT_DB_PATH, DEFAULT_MODEL_ID, initialize_database, save_new_model
from src.modeling import DEFAULT_SETTINGS, build_final_model, run_lab

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "default_model.joblib"


def train_default(db_path=DEFAULT_DB_PATH, model_path=MODEL_PATH):
    """Score the default settings, save the model file, and put it at id 1.

    Running this again replaces id 1 and its predictions; Model Lab saves
    (id 2 and up) are left alone. To change the default, edit DEFAULT_SETTINGS
    in src/modeling.py and run this again.
    """
    initialize_database(db_path)

    info = run_lab(DEFAULT_SETTINGS, db_path)  # scores + monthly predictions
    info["name"] = "default"

    final_model = build_final_model(DEFAULT_SETTINGS, db_path)  # trained through the latest month
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    logger.info(f"Saved model file -> {model_path}")

    model_id = save_new_model(info, model_id=DEFAULT_MODEL_ID, db_path=db_path)
    logger.info(f"Saved default model as id {model_id} with {len(info['predictions'])} months")
    return info


def main():
    setup_logging()
    try:
        info = train_default()
    except ValueError as exc:
        logger.error(f"Training failed: {exc}")
        sys.exit(1)
    print(
        f"default ({info['bond']}, {info['retrain']} retrain): "
        f"accuracy {info['accuracy']}, real moves {info['accuracy_real_moves']}, "
        f"brier {info['brier']}, {info['n_test']} test months"
    )


if __name__ == "__main__":
    main()
