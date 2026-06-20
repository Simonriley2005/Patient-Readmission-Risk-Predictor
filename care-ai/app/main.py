"""
CARE-AI FastAPI application entry point.
"""

from dotenv import load_dotenv
load_dotenv()  # loads care-ai/.env if present; no-op if file doesn't exist

from fastapi import FastAPI
from app.routers.prediction import router

app = FastAPI(
    title="CARE-AI",
    description=(
        "Explainable hospital readmission risk prediction and "
        "clinical decision support system."
    ),
    version="1.0.0",
)

app.include_router(router)
