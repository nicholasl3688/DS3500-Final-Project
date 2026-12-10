# Predict feature: POST /predict on a temp database, with the model swapped for a fake one
import pytest
from fastapi.testclient import TestClient

import main
from src.database import get_connection, initialize_database
from src.predictor import load_model
from src.routers import predict
from src.routers.predict import get_db_path


def fake_prediction(bond, month=None, what_if=None, db_path=None, model_dir=None):
    """Stands in for make_prediction so the test doesn't need real data or a model file."""
    return {
        "bond": bond,
        "month": month or "2026-11",
        "probability_up": 0.6,
        "leaning": "up",
        "actual_up": None,
        "features": {"curve_slope": 0.3},
        "model_version": f"default_{bond}",
    }


@pytest.fixture
def predict_client(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)
    monkeypatch.setattr(predict, "make_prediction", fake_prediction)
    main.app.dependency_overrides[get_db_path] = lambda: db_path
    with TestClient(main.app) as client:
        yield client, db_path
    main.app.dependency_overrides.clear()


def test_good_input_returns_probability_and_saves_it(predict_client):
    client, db_path = predict_client

    response = client.post("/predict", json={"bond": "gs5", "month": "2024-03"})

    assert response.status_code == 200
    assert 0 <= response.json()["probability_up"] <= 1
    conn = get_connection(db_path)
    rows = conn.execute("SELECT * FROM predictions").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0]["model_version"] == "default_gs5"


def test_bad_bond_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"bond": "baa"}).status_code == 422


def test_bad_month_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"month": "March 2024"}).status_code == 422


def test_bad_slider_name_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"what_if": {"not_a_feature": 1.0}}).status_code == 422


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("gs10", model_dir=tmp_path)