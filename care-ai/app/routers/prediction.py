"""
Prediction router — thin HTTP layer only.
All business and ML logic lives in services/ and ml/.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.ml.risk_model import _load_artifacts as _load_risk_artifacts
from app.ml.survival_model import _load_survival_artifacts
from app.schemas.patient import PatientInput, RiskPredictionResponse
from app.services.prediction_service import run_prediction

router = APIRouter(prefix="/api/v1", tags=["prediction"])


# ---------------------------------------------------------------------------
# Dependency-injected singletons
# The lru_cache functions serve as singletons; Depends() calls them once per
# request but the cache ensures actual loading only happens on first call.
# ---------------------------------------------------------------------------

def get_risk_model():
    """Dependency: ensures risk model artifacts are loaded."""
    return _load_risk_artifacts()


def get_survival_model():
    """Dependency: ensures survival model artifacts are loaded."""
    return _load_survival_artifacts()


@router.post("/predict", response_model=RiskPredictionResponse)
def predict(
    patient: PatientInput,
    _risk=Depends(get_risk_model),
    _survival=Depends(get_survival_model),
) -> RiskPredictionResponse:
    """
    Predict 30-day readmission risk for a patient.

    Returns readmission probability, risk tier, top SHAP factors,
    a clinical recommendation, and (for MODERATE/HIGH) an estimated
    days-to-readmission and a narrative clinical summary.
    """
    try:
        return run_prediction(patient)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction pipeline error: {type(exc).__name__}: {exc}",
        ) from exc


@router.get("/health")
def health_check(
    _risk=Depends(get_risk_model),
    _survival=Depends(get_survival_model),
) -> dict:
    """
    Health check — verifies model artifacts are loaded and accessible.
    Returns 200 if the service is ready to serve predictions.
    Returns 500 if model loading fails.
    """
    try:
        model, encoders, feature_names, explainer = _load_risk_artifacts()
        cph, survival_encoders, survival_features = _load_survival_artifacts()
        return {
            "status": "ok",
            "risk_model_features": len(feature_names),
            "survival_model_features": len(survival_features),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model loading error: {type(exc).__name__}: {exc}",
        ) from exc
