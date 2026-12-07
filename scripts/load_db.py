# cleans the CSVs with our MP1 functions and puts them in SQLite
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from data_pipeline import (
    create_cleaning_report,
    load_data,
    process_data,
    validate_dataframe,
)
from data_pipeline.utils import setup_logging, validate_input
from scripts.download_fred import BOND_SERIES, MACRO_SERIES, RAW_DIR
from src.database import DEFAULT_DB_PATH, get_connection, initialize_database

logger = logging.getLogger(__name__)

CLEAN_CONFIG = {
    "processing": {
        "remove_duplicates": True,
        "missing": {"enabled": True, "axis": "rows"},
        "outliers": {"enabled": False},  # keep 2008 and 2020, they are real
    }
}


def load_series(series_id, raw_dir=RAW_DIR):
    """Load and clean one FRED CSV. Returns a Series indexed by obs_date."""
    path = Path(raw_dir) / f"{series_id}.csv"
    if not validate_input(path):
        raise FileNotFoundError(
            f"{path} not found. Run: python -m scripts.download_fred"
        )

    df = load_data(path)
    df.columns = ["obs_date", "value"]  # FRED: date column first, value second
    df_raw = df

    df = validate_dataframe(df, ["obs_date", "value"], ["value"])
    df = process_data(df, CLEAN_CONFIG)
    logger.info(f"{series_id}: {create_cleaning_report(df_raw, df)}")

    df["obs_date"] = pd.to_datetime(df["obs_date"]).dt.strftime("%Y-%m-%d")
    return df.set_index("obs_date")["value"]


def write_table(table, series_map, raw_dir, db_path):
    """Load every series for one table and save the rows. Returns the row count."""
    columns = list(series_map.values())
    wide = pd.concat(
        {col: load_series(sid, raw_dir) for sid, col in series_map.items()}, axis=1
    ).sort_index()

    rows = [
        (obs_date, *[None if pd.isna(v) else float(v) for v in values])
        for obs_date, values in zip(wide.index, wide[columns].to_numpy())
    ]
    placeholders = ", ".join(["?"] * (len(columns) + 1))
    sql = f"INSERT OR REPLACE INTO {table} (obs_date, {', '.join(columns)}) VALUES ({placeholders})"

    conn = get_connection(db_path)
    try:
        conn.executemany(sql, rows)
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        logger.error(f"Could not save {table}", exc_info=True)
        raise
    finally:
        conn.close()
    logger.info(f"Saved {len(rows)} rows to {table}")
    return len(rows)


def load_all(raw_dir=RAW_DIR, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    return {
        "bond_yields": write_table("bond_yields", BOND_SERIES, raw_dir, db_path),
        "macro_monthly": write_table("macro_monthly", MACRO_SERIES, raw_dir, db_path),
    }


def main():
    setup_logging()
    try:
        counts = load_all()
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)
    print(counts)


if __name__ == "__main__":
    main()
