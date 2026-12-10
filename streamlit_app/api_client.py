# all the calls to our API go through here (shows an error if the API is down)
import os

import requests

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """Raised when the API cannot be reached or returns an error."""


def _error_message(response):
    """Pull FastAPI's reason out of an error response ("detail"), as plain text."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return f"API error {response.status_code}"
    if isinstance(detail, list):  # 422s list every bad field
        detail = "; ".join(item.get("msg", str(item)) for item in detail)
    return f"API error {response.status_code}: {detail}"


def _request(method, path, timeout=10, **kwargs):
    """Send one request. Returns the JSON body (or None if there isn't one)."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(f"Could not reach the API at {API_URL}. Is it running? ({exc})") from exc
    if response.status_code >= 400:
        raise ApiError(_error_message(response))
    return response.json() if response.content else None


def _get(path, params=None):
    return _request("GET", path, params=params)


def _post(path, body):
    return _request("POST", path, json=body, timeout=120)  # training can take a few seconds


def _delete(path):
    return _request("DELETE", path)


# Model Lab
def get_lab_options():
    return _get("/lab/options")


def train_model(settings):
    return _post("/train", settings)


def get_models(sort_by="id"):
    return _get("/models", {"sort_by": sort_by, "limit": 100})


def get_model(model_id):
    return _get(f"/models/{model_id}")


def delete_model(model_id):
    return _delete(f"/models/{model_id}")


def predict(body):
    return _post("/predict", body)


# Compare Models
def compare_models(model_ids):
    return _get("/compare-models", {"ids": list(model_ids)})


# Track Record
def get_track_record(model_id, start=None, end=None):
    params = {k: v for k, v in {"start": start, "end": end}.items() if v}
    return _get(f"/models/{model_id}/track-record", params)
