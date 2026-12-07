import sqlite3

import pytest

from scripts import download_fred
from scripts.download_fred import ALL_SERIES
from scripts.load_db import load_all
from src.database import initialize_database


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def write_fake_csvs(raw_dir, months=36):
    """One CSV per series in FRED's format. GS10 has a '.' gap and UNRATE a blank one."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dates = [f"{2020 + i // 12}-{i % 12 + 1:02d}-01" for i in range(months)]
    for number, series_id in enumerate(ALL_SERIES):
        lines = [f"observation_date,{series_id}"]
        for i, date in enumerate(dates):
            value = f"{number + i * 0.1:.1f}"
            if series_id == "GS10" and i == 5:
                value = "."
            if series_id == "UNRATE" and i == 7:
                value = ""
            lines.append(f"{date},{value}")
        (raw_dir / f"{series_id}.csv").write_text("\n".join(lines) + "\n")


def test_download_series_saves_csv(tmp_path, monkeypatch):
    csv_text = "observation_date,GS10\n2020-01-01,1.5\n2020-02-01,1.6\n"
    monkeypatch.setattr(download_fred.requests, "get", lambda *a, **k: FakeResponse(csv_text))
    path = download_fred.download_series("GS10", tmp_path)
    assert path == tmp_path / "GS10.csv"
    assert path.read_text() == csv_text


def test_download_series_rejects_unexpected_response(tmp_path, monkeypatch):
    monkeypatch.setattr(download_fred.requests, "get", lambda *a, **k: FakeResponse("<html>oops</html>"))
    with pytest.raises(ValueError):
        download_fred.download_series("GS10", tmp_path)


def test_load_all_fills_both_tables(tmp_path):
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "test.db"
    write_fake_csvs(raw_dir)

    counts = load_all(raw_dir, db_path)
    assert counts == {"bond_yields": 36, "macro_monthly": 36}

    conn = sqlite3.connect(db_path)
    gs10_rows = conn.execute("SELECT COUNT(gs10) FROM bond_yields").fetchone()[0]
    unemployment_rows = conn.execute("SELECT COUNT(unemployment) FROM macro_monthly").fetchone()[0]
    first = conn.execute("SELECT obs_date, gs10, gs2 FROM bond_yields ORDER BY obs_date LIMIT 1").fetchone()
    conn.close()

    assert gs10_rows == 35          # the '.' row was dropped
    assert unemployment_rows == 35  # the blank row was dropped
    assert first[0] == "2020-01-01"


def test_load_all_twice_does_not_duplicate(tmp_path):
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "test.db"
    write_fake_csvs(raw_dir)
    load_all(raw_dir, db_path)
    load_all(raw_dir, db_path)
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM bond_yields").fetchone()[0] == 36
    conn.close()


def test_load_all_missing_file_points_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_fred"):
        load_all(tmp_path / "empty", tmp_path / "test.db")
