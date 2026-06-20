"""
Prediction service — orchestrates the full CARE-AI pipeline.
No FastAPI imports. All HTTP-specific code lives in the router.
"""

from __future__ import annotations

from app.ml.narrative_generator import generate_narrative
from app.ml.risk_model import predict_risk
from app.ml.survival_model import predict_survival
from app.schemas.patient import PatientInput, RiskPredictionResponse
from app.services.recommendation import get_recommendation


def run_prediction(patient: PatientInput) -> RiskPredictionResponse:
    """
    Full prediction pipeline:
      1. XGBoost risk classifier -> probability + risk tier + SHAP factors
      2. Recommendation lookup (deterministic, keyed by top SHAP feature)
      3. [MODERATE/HIGH only] Cox PH survival model -> estimated days to readmission
      4. [MODERATE/HIGH only] Groq narrative -> clinical summary prose

    Steps 3 and 4 are gated on risk tier to conserve Groq free-tier quota
    and to avoid meaningless survival estimates for genuinely low-risk patients.
    """
    patient_dict = patient.to_flat_dict()

    # Step 1: Risk classification + SHAP attribution
    risk_result = predict_risk(patient_dict)
    probability = risk_result["readmission_probability"]
    risk_tier = risk_result["risk_tier"]
    top_risk_factors = risk_result["top_risk_factors"]
    top_protective_factors = risk_result["top_protective_factors"]

    # Step 2: Deterministic recommendation from top SHAP feature
    top_feature = top_risk_factors[0]["feature"] if top_risk_factors else ""
    recommendation = get_recommendation(top_feature)

    # Steps 3 & 4: Only for MODERATE or HIGH risk
    estimated_days: float | None = None
    clinical_summary: str | None = None

    survival_curve = None
    peak_hazard_day = None

    if risk_tier in ("MODERATE", "HIGH"):
        # Step 3: Survival model
        survival_result = predict_survival(patient_dict)
        estimated_days = survival_result["estimated_days_to_readmission"]
        survival_curve = survival_result.get("survival_curve")
        peak_hazard_day = survival_result.get("peak_hazard_day")

        # Step 4: Narrative (gracefully returns fallback string on any error)
        clinical_summary = generate_narrative(
            probability=probability,
            risk_tier=risk_tier,
            top_risk_factors=top_risk_factors,
            top_protective_factors=top_protective_factors,
            recommendation=recommendation,
            estimated_days=estimated_days,
        )

    return RiskPredictionResponse(
        readmission_probability=probability,
        risk_tier=risk_tier,
        top_risk_factors=top_risk_factors,
        top_protective_factors=top_protective_factors,
        recommendation=recommendation,
        estimated_days_to_readmission=estimated_days,
        survival_curve=survival_curve,
        peak_hazard_day=peak_hazard_day,
        clinical_summary=clinical_summary,
    )
