import logging

from fastapi import FastAPI

from src.database import initialize_database
from src.middleware import log_requests
from src.models import HealthResponse
from src.routers import indicators
from src.utils import setup_logging

setup_logging(verbose=True)
logger = logging.getLogger(__name__)

app = FastAPI(title="Treasury Yield Prediction API", version="1.0.0")
app.middleware("http")(log_requests)
initialize_database()
app.include_router(indicators.router)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Return the application status and version."""
    return {"status": "ok", "version": "1.0.0"}