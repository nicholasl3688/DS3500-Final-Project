# Predict feature: POST /predict on a temp database, with the model swapped for a fake one
import pytest
from fastapi.testclient import TestClient

import main
from src.database import get_connection, initialize_database, save_new_model
from src.predictor import load_model
from src.routers import predict
from src.routers.predict import get_db_path

LAB_ID = 10  # a Model Lab model (not one of the defaults 1-3)


def fake_model(name):
    """A saved_models row like the Model Lab makes."""
    return {
        "name": name,
        "bond": "gs5",
        "model_type": "logreg",
        "features": ["curve_slope", "own_change_1m"],
        "train_start": 1976,
        "train_end": 2014,
        "move_cutoff": 0.10,
    }


def fake_prediction(model_info, month=None, what_if=None, db_path=None, model_dir=None):
    """Stands in for make_prediction so the test doesn't need real data or a model file."""
    return {
        "model_id": model_info["id"],
        "model_name": model_info["name"],
        "bond": model_info["bond"],
        "month": month or "2026-11",
        "probability_up": 0.6,
        "leaning": "up",
        "actual_up": None,
        "features": {"curve_slope": 0.3, "own_change_1m": -0.1},
        "model_version": f"model_{model_info['id']}",
    }


@pytest.fixture
def predict_client(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)
    save_new_model(fake_model("my lab model"), model_id=LAB_ID, db_path=db_path)
    monkeypatch.setattr(predict, "make_prediction", fake_prediction)
    main.app.dependency_overrides[get_db_path] = lambda: db_path
    with TestClient(main.app) as client:
        yield client, db_path
    main.app.dependency_overrides.clear()


def test_good_input_returns_probability_and_saves_it(predict_client):
    client, db_path = predict_client

    response = client.post("/predict", json={"model_id": LAB_ID, "month": "2024-03"})

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability_up"] <= 1
    assert body["bond"] == "gs5"  # the bond comes from the model
    conn = get_connection(db_path)
    rows = conn.execute("SELECT * FROM predictions").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0]["model_version"] == f"model_{LAB_ID}"


def test_unknown_model_returns_404(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"model_id": 999}).status_code == 404


def test_bad_model_id_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"model_id": "ten"}).status_code == 422


def test_bad_month_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"month": "March 2024"}).status_code == 422


def test_bad_slider_name_returns_422(predict_client):
    client, _ = predict_client
    assert client.post("/predict", json={"what_if": {"not_a_feature": 1.0}}).status_code == 422


def test_missing_default_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model({"id": 1, "bond": "gs10"}, model_dir=tmp_path)
        