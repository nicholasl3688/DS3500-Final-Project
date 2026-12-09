import json
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS bond_yields (
    obs_date TEXT PRIMARY KEY,
    gs10 REAL,
    gs2 REAL,
    baa REAL,
    aaa REAL,
    gs5 REAL
);

CREATE TABLE IF NOT EXISTS macro_monthly (
    obs_date TEXT PRIMARY KEY,
    cpi REAL,
    unemployment REAL,
    fed_funds REAL,
    indpro REAL,
    payrolls REAL
);

CREATE TABLE IF NOT EXISTS saved_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    bond TEXT NOT NULL,
    model_type TEXT NOT NULL,
    features TEXT NOT NULL,
    train_start INTEGER NOT NULL,
    train_end INTEGER NOT NULL,
    move_cutoff REAL NOT NULL,
    accuracy REAL,
    accuracy_real_moves REAL,
    brier REAL,
    n_test INTEGER,
    weights TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of TEXT NOT NULL,
    probability_up REAL NOT NULL,
    prediction TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def get_connection(db_path=DEFAULT_DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(db_path=DEFAULT_DB_PATH):
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


# Columns you're allowed to sort saved models by. SQL can't fill in a column
# name with ?, so we only accept names from this list.
MODEL_SORTS = {
    "brier": "brier ASC",
    "accuracy": "accuracy DESC",
    "accuracy_real_moves": "accuracy_real_moves DESC",
    "newest": "created_at DESC, id DESC",
}


def save_new_model(model_info, db_path=DEFAULT_DB_PATH):
    """Save one model from the Model Lab and return its new id.

    model_info is a dict with the settings and scores. features is a list and
    weights is a dict (or None), so both are stored as JSON text.
    """
    weights = model_info.get("weights")
    values = (
        model_info["bond"],
        model_info["model_type"],
        json.dumps(model_info["features"]),
        model_info["train_start"],
        model_info["train_end"],
        model_info["move_cutoff"],
        model_info.get("accuracy"),
        model_info.get("accuracy_real_moves"),
        model_info.get("brier"),
        model_info.get("n_test"),
        json.dumps(weights) if weights is not None else None,
    )
    sql = """
        INSERT INTO saved_models (bond, model_type, features, train_start, train_end,
                              move_cutoff, accuracy, accuracy_real_moves, brier,
                              n_test, weights)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(sql, values)
        conn.commit()
        return cursor.lastrowid
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_models(bond=None, sort_by="brier", limit=20, db_path=DEFAULT_DB_PATH):
    """Saved Model Lab models as a list of dicts, best first by default.

    bond filters to one bond (or None for all). sort_by must be a key of
    MODEL_SORTS.
    """
    if sort_by not in MODEL_SORTS:
        raise ValueError(f"sort_by must be one of {list(MODEL_SORTS)}")

    sql = "SELECT * FROM saved_models"
    params = []
    if bond is not None:
        sql += " WHERE bond = ?"
        params.append(bond)
    sql += f" ORDER BY {MODEL_SORTS[sort_by]} LIMIT ?"
    params.append(limit)

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    models = []
    for row in rows:
        model_info = dict(row)
        model_info["features"] = json.loads(model_info["features"])
        model_info["weights"] = json.loads(model_info["weights"]) if model_info["weights"] else None
        models.append(model_info)
    return models
