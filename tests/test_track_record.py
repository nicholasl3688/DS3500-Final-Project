import pytest
from fastapi.testclient import TestClient

import main
from src.database import initialize_database, save_new_model
from src.routers.lab import get_db_path
from src.track_record import build_track_record


def make_rows():
    # 6 months: 4 right, 2 wrong. The worst miss is 2020-05 (said 0.9, went down)
    data = [
        ("2020-01", 0.8, 1), ("2020-02", 0.7, 1), ("2020-03", 0.2, 0),
        ("2020-04", 0.3, 0), ("2020-05", 0.9, 0), ("2020-06", 0.4, 1),
    ]
    return [
        {"month": m, "prob_up": p, "actual_up": a, "brier": (p - a) ** 2}
        for m, p, a in data
    ]


def test_summary_numbers():
    out = build_track_record(make_rows())
    s = out["summary"]
    assert s["months"] == 6 and s["hits"] == 4 and s["misses"] == 2
    assert s["accuracy"] == pytest.approx(0.6667, abs=1e-4)
    assert s["baseline_accuracy"] == 0.5
    assert s["worst_miss"]["month"] == "2020-05"


def test_series_is_sorted_and_flags_correct():
    rows = list(reversed(make_rows()))
    series = build_track_record(rows)["series"]
    assert [p["month"] for p in series][0] == "2020-01"
    assert [p["correct"] for p in series] == [True, True, True, True, False, False]
    assert series[0]["rolling_accuracy"] is None  # under 12 months


def test_calibration_bands_cover_every_month():
    cal = build_track_record(make_rows())["calibration"]
    assert sum(b["months"] for b in cal) == 6
    empty = [b for b in cal if b["months"] == 0]
    assert all(b["avg_prob_up"] is None for b in empty)


def test_no_rows():
    out = build_track_record([])
    assert out == {"summary": None, "series": [], "calibration": []}


@pytest.fixture
def api(tmp_path):
    db = str(tmp_path / "t.db")
    initialize_database(db)
    info = {
        "name": "t", "bond": "gs10", "model_type": "logreg", "features": ["curve_slope"],
        "train_start": 1976, "train_end": 2014, "move_cutoff": 0.1,
        "predictions": make_rows(),
    }
    model_id = save_new_model(info, db_path=db)
    main.app.dependency_overrides[get_db_path] = lambda: db
    with TestClient(main.app) as c:
        yield c, model_id
    main.app.dependency_overrides.clear()


def test_endpoint_ok(api):
    c, mid = api
    r = c.get(f"/models/{mid}/track-record")
    assert r.status_code == 200
    body = r.json()
    assert body["model"]["id"] == mid
    assert body["summary"]["months"] == 6


def test_endpoint_date_filter(api):
    c, mid = api
    r = c.get(f"/models/{mid}/track-record", params={"start": "2020-03", "end": "2020-05"})
    assert r.json()["summary"]["months"] == 3


def test_endpoint_errors(api):
    c, mid = api
    assert c.get("/models/999/track-record").status_code == 404
    assert c.get(f"/models/{mid}/track-record", params={"start": "2021-01", "end": "2020-01"}).status_code == 400
    assert c.get(f"/models/{mid}/track-record", params={"start": "bad"}).status_code == 422


def test_error_is_distance_from_what_happened():
    series = build_track_record(make_rows())["series"]
    assert series[0]["error"] == pytest.approx(0.2)   # said 0.8, rose
    assert series[4]["error"] == pytest.approx(0.9)   # said 0.9, fell
    assert series[0]["rolling_error"] is None         # under 12 months
