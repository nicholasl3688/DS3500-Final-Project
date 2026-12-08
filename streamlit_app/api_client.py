# all the calls to our API go through here (shows an error if the API is down)
import os

import requests

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """Raised when the API cannot be reached or returns an error."""


def _get(path, params=None):
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise ApiError(f"Could not get {path} from the API at {API_URL}: {exc}") from exc


def get_indicator_catalog():
    return _get("/indicator-catalog")


def get_indicator_history(series, start=None, end=None):
    params = {"series": series}
    if start:
        params["start"] = start
    if end:
        params["end"] = end
    return _get("/indicators", params)
