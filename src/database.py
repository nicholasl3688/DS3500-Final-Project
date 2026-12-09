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
    name TEXT NOT NULL DEFAULT 'unnamed',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    bond TEXT NOT NULL,
    model_type TEXT NOT NULL,
    features TEXT NOT NULL,
    train_start INTEGER NOT NULL,
    train_end INTEGER NOT NULL,
    move_cutoff REAL NOT NULL,
    retrain TEXT NOT NULL DEFAULT 'monthly',
    accuracy REAL,
    accuracy_real_moves REAL,
    brier REAL,
    n_test INTEGER,
    weights TEXT
);

-- One row per saved model per test month. model_id points to saved_models.id
CREATE TABLE IF NOT EXISTS model_predictions (
    model_id INTEGER NOT NULL REFERENCES saved_models(id),
    month TEXT NOT NULL,
    prob_up REAL NOT NULL,
    actual_up INTEGER NOT NULL,
    brier REAL NOT NULL,
    PRIMARY KEY (model_id, month)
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
    "id": "id ASC",
}


# One default model per bond, always at these ids (scripts/train.py puts them there).
# Model Lab saves get the next free id after these.
DEFAULT_MODEL_IDS = {"gs10": 1, "gs2": 2, "gs5": 3}
DEFAULT_MODEL_ID = DEFAULT_MODEL_IDS["gs10"]  # the overall default (10-year)


def save_new_model(model_info, model_id=None, db_path=DEFAULT_DB_PATH):
    """Save one model and its monthly predictions. Returns the model's id.

    model_info is a dict with the settings and scores (what run_lab returns).
    features is a list and weights is a dict (or None), so both are stored as
    JSON text. If model_info has a "predictions" list, those rows go into
    model_predictions with the same id.

    model_id=None gives the next free id (Model Lab saves). Passing an id
    replaces whatever is there (train.py uses this for the default at id 1).
    """
    weights = model_info.get("weights")
    values = (
        model_info.get("name", "unnamed"),
        model_info["bond"],
        model_info["model_type"],
        json.dumps(model_info["features"]),
        model_info["train_start"],
        model_info["train_end"],
        model_info["move_cutoff"],
        model_info.get("retrain", "monthly"),
        model_info.get("accuracy"),
        model_info.get("accuracy_real_moves"),
        model_info.get("brier"),
        model_info.get("n_test"),
        json.dumps(weights) if weights is not None else None,
    )
    columns = """name, bond, model_type, features, train_start, train_end, move_cutoff,
                 retrain, accuracy, accuracy_real_moves, brier, n_test, weights"""
    if model_id is None:
        sql = f"INSERT INTO saved_models ({columns}) VALUES ({', '.join(['?'] * 13)})"
    else:
        sql = f"INSERT OR REPLACE INTO saved_models (id, {columns}) VALUES ({', '.join(['?'] * 14)})"
        values = (model_id, *values)

    predictions = model_info.get("predictions") or []

    conn = get_connection(db_path)
    try:
        cursor = conn.execute(sql, values)
        new_id = model_id if model_id is not None else cursor.lastrowid
        # Clear old predictions for this id (matters when replacing the default)
        conn.execute("DELETE FROM model_predictions WHERE model_id = ?", (new_id,))
        conn.executemany(
            "INSERT INTO model_predictions (model_id, month, prob_up, actual_up, brier) "
            "VALUES (?, ?, ?, ?, ?)",
            [(new_id, p["month"], p["prob_up"], p["actual_up"], p["brier"]) for p in predictions],
        )
        conn.commit()  # model row and its predictions are saved together, or not at all
        return new_id
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_predictions(model_id=DEFAULT_MODEL_ID, start=None, end=None, db_path=DEFAULT_DB_PATH):
    """Monthly predictions for one saved model, oldest first.

    start and end are 'YYYY-MM' strings (both optional) for a date range.
    """
    sql = """
        SELECT p.month, p.prob_up, p.actual_up, p.brier, m.name, m.bond
        FROM model_predictions p
        JOIN saved_models m ON p.model_id = m.id
        WHERE p.model_id = ?
    """
    params = [model_id]
    if start:
        sql += " AND p.month >= ?"
        params.append(start)
    if end:
        sql += " AND p.month <= ?"
        params.append(end)
    sql += " ORDER BY p.month"

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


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
    return [_row_to_model(row) for row in rows]


def get_model(model_id, db_path=DEFAULT_DB_PATH):
    """One saved model as a dict (settings, scores, weights), or None if the id doesn't exist."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM saved_models WHERE id = ?", (model_id,)).fetchone()
    finally:
        conn.close()
    return _row_to_model(row) if row else None


def delete_model(model_id, db_path=DEFAULT_DB_PATH):
    """Delete one saved model and its monthly predictions. Returns True if it existed."""
    conn = get_connection(db_path)
    try:
        # predictions point at the model, so they go first
        conn.execute("DELETE FROM model_predictions WHERE model_id = ?", (model_id,))
        cursor = conn.execute("DELETE FROM saved_models WHERE id = ?", (model_id,))
        conn.commit()  # both deletes happen together, or not at all
        return cursor.rowcount > 0
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def _row_to_model(row):
    """Turn a saved_models row into a dict, with features and weights back as a list and dict."""
    model_info = dict(row)
    model_info["features"] = json.loads(model_info["features"])
    model_info["weights"] = json.loads(model_info["weights"]) if model_info["weights"] else None
    return model_info
