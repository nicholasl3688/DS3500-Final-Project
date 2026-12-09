# trains the 3 default models (one per bond), saves them to models/, and saves them + their monthly predictions to SQLite (ids 1-3)
import logging
import sys
from pathlib import Path

import joblib

from data_pipeline.utils import setup_logging
from src.database import (
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_IDS,
    get_model,
    initialize_database,
    save_new_model,
)
from src.modeling import DEFAULT_SETTINGS, build_final_model, run_lab

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


def model_path_for(bond, model_dir=MODEL_DIR):
    """Where a bond's default model file lives, e.g. models/default_gs10.joblib."""
    return Path(model_dir) / f"default_{bond}.joblib"


def train_default(bond, db_path=DEFAULT_DB_PATH, model_dir=MODEL_DIR):
    """Score the default settings for one bond, save its model file, and put it at its fixed id.

    Running this again replaces that id and its predictions. Model Lab saves
    are left alone. To change the defaults, edit DEFAULT_SETTINGS in
    src/modeling.py and run this again.
    """
    model_id = DEFAULT_MODEL_IDS[bond]
    settings = {**DEFAULT_SETTINGS, "bond": bond}
    info = run_lab(settings, db_path)  # scores + monthly predictions
    info["name"] = f"default {bond}"

    final_model = build_final_model(settings, db_path)  # trained through the latest month
    path = model_path_for(bond, model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, path)
    logger.info(f"Saved model file -> {path}")

    save_new_model(info, model_id=model_id, db_path=db_path)
    logger.info(f"Saved default {bond} as id {model_id} with {len(info['predictions'])} months")
    return info


def check_default_ids_free(db_path=DEFAULT_DB_PATH):
    """Stop before training if a Model Lab model sits at one of the default ids."""
    for bond, model_id in DEFAULT_MODEL_IDS.items():
        existing = get_model(model_id, db_path)
        if existing and not existing["name"].startswith("default"):
            raise ValueError(
                f"id {model_id} (the {bond} default's spot) holds Model Lab model "
                f"'{existing['name']}'. Delete it first so train.py doesn't overwrite it."
            )


def train_all_defaults(db_path=DEFAULT_DB_PATH, model_dir=MODEL_DIR):
    initialize_database(db_path)
    check_default_ids_free(db_path)  # check all 3 before changing anything
    return [train_default(bond, db_path, model_dir) for bond in DEFAULT_MODEL_IDS]


def main():
    setup_logging()
    try:
        results = train_all_defaults()
    except ValueError as exc:
        logger.error(f"Training failed: {exc}")
        sys.exit(1)
    for info in results:
        print(
            f"{info['name']} (id {DEFAULT_MODEL_IDS[info['bond']]}, {info['retrain']} retrain): "
            f"accuracy {info['accuracy']}, real moves {info['accuracy_real_moves']}, "
            f"brier {info['brier']}, {info['n_test']} test months"
        )


if __name__ == "__main__":
    main()
