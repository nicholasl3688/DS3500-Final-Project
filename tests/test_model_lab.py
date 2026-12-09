# Model Lab: deleting saved models (the Discard button) on a temp database
import pytest
from fastapi.testclient import TestClient

import main
from src.database import initialize_database, save_new_model
from src.routers.lab import get_db_path

LAB_ID = 10  # any id that isn't one of the defaults (1-3)


def fake_model(name="test model"):
    return {
        "name": name,
        "bond": "gs10",
        "model_type": "logreg",
        "features": ["curve_slope"],
        "train_start": 1976,
        "train_end": 2014,
        "move_cutoff": 0.10,
        "accuracy": 0.6,
        "brier": 0.24,
        "predictions": [
            {"month": "2015-01", "prob_up": 0.7, "actual_up": 1, "brier": 0.09},
            {"month": "2015-02", "prob_up": 0.4, "actual_up": 1, "brier": 0.36},
        ],
    }


@pytest.fixture
def lab_client(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)
    save_new_model(fake_model("default"), model_id=1, db_path=db_path)
    save_new_model(fake_model(), model_id=LAB_ID, db_path=db_path)
    main.app.dependency_overrides[get_db_path] = lambda: db_path
    with TestClient(main.app) as client:
        yield client
    main.app.dependency_overrides.clear()


def test_delete_removes_model_and_its_predictions(lab_client):
    assert lab_client.get(f"/models/{LAB_ID}/predictions").json()["predictions"]

    response = lab_client.delete(f"/models/{LAB_ID}")

    assert response.status_code == 204
    assert lab_client.get(f"/models/{LAB_ID}").status_code == 404
    assert lab_client.get(f"/models/{LAB_ID}/predictions").status_code == 404


def test_delete_unknown_model_is_404(lab_client):
    assert lab_client.delete("/models/999").status_code == 404


def test_default_model_cannot_be_deleted(lab_client):
    response = lab_client.delete("/models/1")

    assert response.status_code == 403
    assert lab_client.get("/models/1").status_code == 200
