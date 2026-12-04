import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS bond_yields (
    obs_date TEXT PRIMARY KEY,
    gs10 REAL,
    gs2 REAL,
    baa REAL,
    aaa REAL
);

CREATE TABLE IF NOT EXISTS macro_monthly (
    obs_date TEXT PRIMARY KEY,
    cpi REAL,
    unemployment REAL,
    fed_funds REAL,
    indpro REAL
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
