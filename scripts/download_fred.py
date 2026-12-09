# grabs the FRED CSVs and saves them in raw_data/
import logging
import sys
from pathlib import Path

import requests

from data_pipeline.utils import setup_logging

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# FRED series ID -> column name in the SQLite table
BOND_SERIES = {"GS10": "gs10", "GS5": "gs5", "GS2": "gs2", "BAA": "baa", "AAA": "aaa"}
MACRO_SERIES = {
    "CPIAUCSL": "cpi",
    "UNRATE": "unemployment",
    "FEDFUNDS": "fed_funds",
    "INDPRO": "indpro",
    "PAYEMS": "payrolls",
}
ALL_SERIES = list(BOND_SERIES) + list(MACRO_SERIES)


def download_series(series_id, raw_dir=RAW_DIR):
    """Download one FRED series as a CSV and return the saved path."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    response = requests.get(FRED_URL, params={"id": series_id}, timeout=30)
    response.raise_for_status()

    lines = response.text.splitlines()
    header = lines[0] if lines else ""
    if series_id not in header:
        raise ValueError(f"Unexpected response for {series_id}: {header[:80]!r}")

    path = raw_dir / f"{series_id}.csv"
    path.write_text(response.text)
    logger.info(f"Saved {series_id}: {len(lines) - 1} rows -> {path}")
    return path


def download_all(raw_dir=RAW_DIR):
    return [download_series(series_id, raw_dir) for series_id in ALL_SERIES]


def main():
    setup_logging()
    try:
        download_all()
    except (requests.RequestException, ValueError) as exc:
        logger.error(f"Download failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
