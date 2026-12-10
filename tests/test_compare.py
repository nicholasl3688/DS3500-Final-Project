import pytest
from fastapi.testclient import TestClient

import main
from src.database import initialize_database, save_new_model
from src.routers.lab import get_db_path


def rows(probs, months):
    actual = [1, 0, 1, 1]
    return [
        {"month": m, "prob_up": p, "actual_up": a, "brier": (p - a) ** 2}
        for m, p, a in zip(months, probs, actual)
    ]


def info(name, predictions):
    return {
        "name": name, "bond": "gs10", "model_type": "logreg", "features": ["curve_slope"],
        "train_start": 1976, "train_end": 2014, "move_cutoff": 0.1, "predictions": predictions,
    }


@pytest.fixture
def api(tmp_path):
    db = str(tmp_path / "c.db")
    initialize_database(db)
    months = ["2020-01", "2020-02", "2020-03", "2020-04"]
    good = save_new_model(info("good", rows([0.9, 0.1, 0.8, 0.7], months)), db_path=db)
    bad = save_new_model(info("bad", rows([0.4, 0.6, 0.4, 0.4], months)), db_path=db)
    short = save_new_model(info("short", rows([0.9, 0.1], months[2:])[:2]), db_path=db)
    main.app.dependency_overrides[get_db_path] = lambda: db
    with TestClient(main.app) as c:
        yield c, good, bad, short
    main.app.dependency_overrides.clear()


def test_compare_two(api):
    c, good, bad, _ = api
    r = c.get("/compare-models", params={"ids": [good, bad]})
    assert r.status_code == 200
    body = r.json()
    assert body["months_compared"] == 4
    assert body["best_brier_id"] == good
    scores = {s["model_id"]: s for s in body["scores"]}
    assert scores[good]["accuracy"] == 1.0 and scores[bad]["accuracy"] == 0.0
    assert set(body["series"][0]["probs"]) == {str(good), str(bad)}


def test_only_shared_months_are_compared(api):
    c, good, _, short = api
    body = c.get("/compare-models", params={"ids": [good, short]}).json()
    assert body["months_compared"] == 2


def test_errors(api):
    c, good, bad, _ = api
    assert c.get("/compare-models", params={"ids": [good]}).status_code == 400
    assert c.get("/compare-models", params={"ids": [good, good]}).status_code == 400
    assert c.get("/compare-models", params={"ids": [good, 999]}).status_code == 404
    assert c.get("/compare-models").status_code == 422


def test_different_bonds_rejected(api):
    c, good, _, _ = api
    from src.routers.lab import get_db_path as dep
    db = main.app.dependency_overrides[dep]()
    other = save_new_model({**info("gs2 model", rows([0.5] * 4, ["2020-01", "2020-02", "2020-03", "2020-04"])), "bond": "gs2"}, db_path=db)
    r = c.get("/compare-models", params={"ids": [good, other]})
    assert r.status_code == 400
