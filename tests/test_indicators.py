import pytest

import main
from src.database import get_connection, initialize_database
from src.routers.indicators import get_db_path
from tests.test_features import make_frames


def fill_database(db_path):
    """Synthetic data: 40 months from 2020-01. Gap at 2021-09, no CPI or INDPRO for 2023-04."""
    initialize_database(db_path)
    bonds, macro = make_frames()
    conn = get_connection(db_path)
    for date, row in bonds.iterrows():
        conn.execute(
            "INSERT INTO bond_yields VALUES (?, ?, ?, ?, ?)",
            (date.strftime("%Y-%m-%d"), *[float(v) for v in row]),
        )
    for date, row in macro.iterrows():
        conn.execute(
            "INSERT INTO macro_monthly VALUES (?, ?, ?, ?, ?)",
            (date.strftime("%Y-%m-%d"), *[None if v != v else float(v) for v in row]),
        )
    conn.commit()
    conn.close()


@pytest.fixture
def db(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    fill_database(db_path)
    monkeypatch.setitem(main.app.dependency_overrides, get_db_path, lambda: db_path)
    return db_path


@pytest.fixture
def empty_db(tmp_path, monkeypatch):
    db_path = tmp_path / "empty.db"
    initialize_database(db_path)
    monkeypatch.setitem(main.app.dependency_overrides, get_db_path, lambda: db_path)
    return db_path


def test_catalog_lists_raw_and_computed_indicators(client, db):
    catalog = {item["name"]: item for item in client.get("/indicator-catalog").json()}
    assert catalog["gs10"]["kind"] == "raw"
    assert catalog["curve_slope"]["kind"] == "computed"
    assert [name for name in catalog if name == "fed_funds"] == ["fed_funds"]
    assert catalog["gs10"]["first_month"] == "2020-01"
    assert catalog["gs10"]["last_month"] == "2023-04"
    assert catalog["cpi"]["last_month"] == "2023-03"  # April CPI is not published yet


def test_raw_series_history_with_date_range(client, db):
    body = client.get("/indicators", params={"series": "gs10", "start": "2020-01", "end": "2020-03"}).json()
    assert body["count"] == 3
    assert [p["month"] for p in body["points"]] == ["2020-01", "2020-02", "2020-03"]
    assert [p["value"] for p in body["points"]] == [4.0, 4.1, 4.2]
    assert body["label"] == "10-year Treasury yield"


def test_computed_indicator_value(client, db):
    body = client.get("/indicators", params={"series": "curve_slope", "start": "2022-07", "end": "2022-07"}).json()
    assert body["count"] == 1
    assert body["points"][0]["value"] == pytest.approx(2.5)  # (4 + 3.0) - (3 + 1.5)


def test_start_only_and_no_range(client, db):
    start_only = client.get("/indicators", params={"series": "gs10", "start": "2023-01"}).json()
    assert [p["month"] for p in start_only["points"]] == ["2023-01", "2023-02", "2023-03", "2023-04"]
    everything = client.get("/indicators", params={"series": "gs10"}).json()
    assert everything["count"] == 40


def test_months_without_a_value_are_skipped(client, db):
    body = client.get("/indicators", params={"series": "unemployment"}).json()
    months = [p["month"] for p in body["points"]]
    assert "2021-09" not in months  # the October-2025-style gap
    assert body["count"] == 39


def test_unknown_series_is_404(client, db):
    assert client.get("/indicators", params={"series": "bitcoin"}).status_code == 404


def test_bad_month_is_422_and_reversed_range_is_400(client, db):
    assert client.get("/indicators", params={"series": "gs10", "start": "2020-13"}).status_code == 422
    assert client.get("/indicators", params={"series": "gs10", "start": "January"}).status_code == 422
    reversed_range = client.get("/indicators", params={"series": "gs10", "start": "2021-05", "end": "2021-01"})
    assert reversed_range.status_code == 400


def test_empty_database_returns_no_points(client, empty_db):
    body = client.get("/indicators", params={"series": "gs10"}).json()
    assert body["count"] == 0 and body["points"] == []
    catalog = client.get("/indicator-catalog").json()
    assert all(item["first_month"] is None for item in catalog)
