"""
SHAP-backed XGBoost inference wrapper.
Loaded once via lru_cache; never reloaded per request.

Feature engineering here must stay in sync with data/train_model.py.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


@functools.lru_cache(maxsize=1)
def _load_artifacts() -> tuple[Any, dict, list[str], shap.TreeExplainer]:
    model = joblib.load(MODELS_DIR / "xgb_readmission.joblib")
    encoders = joblib.load(MODELS_DIR / "label_encoders.joblib")
    feature_names: list[str] = joblib.load(MODELS_DIR / "feature_names.joblib")
    explainer = shap.TreeExplainer(model)
    return model, encoders, feature_names, explainer


# ------------------------------------------------------------------
# ICD-9 disease-category mapping
# Must match data/train_model.py exactly.
# ------------------------------------------------------------------
def _icd9_category(code: str) -> str:
    code = str(code).strip().upper()
    if code in ("?", "", "NAN", "NONE", "UNKNOWN"):
        return "Other"
    if code.startswith("V"):
        return "Supplementary"
    if code.startswith("E"):
        return "External"
    try:
        num = float(code)
    except ValueError:
        return "Other"

    if num < 1:        return "Other"
    elif num < 140:    return "Infectious"
    elif num < 240:    return "Neoplasm"
    elif num < 250:    return "Endocrine"
    elif num < 251:    return "Diabetes"
    elif num < 280:    return "Endocrine"
    elif num < 290:    return "Blood"
    elif num < 320:    return "Mental"
    elif num < 390:    return "Nervous"
    elif num < 460:    return "Circulatory"
    elif num < 520:    return "Respiratory"
    elif num < 580:    return "Digestive"
    elif num < 630:    return "Genitourinary"
    elif num < 680:    return "Pregnancy"
    elif num < 710:    return "Skin"
    elif num < 740:    return "Musculoskeletal"
    elif num < 760:    return "Congenital"
    elif num < 800:    return "Symptoms"
    else:              return "Injury"


# ------------------------------------------------------------------
# Feature engineering
# Mirrors engineer_features() in data/train_model.py exactly.
# ------------------------------------------------------------------
def _engineer(patient_dict: dict) -> dict:
    """Add derived features to a raw patient dict and return an enriched copy."""
    d = dict(patient_dict)

    # ICD-9 → disease category
    for col in ("diag_1", "diag_2", "diag_3"):
        d[f"{col}_cat"] = _icd9_category(str(d.get(col, "?")))

    # Total prior utilization
    out = float(d.get("number_outpatient", 0) or 0)
    em  = float(d.get("number_emergency",  0) or 0)
    inp = float(d.get("number_inpatient",  0) or 0)
    d["service_utilization"]  = out + em + inp
    d["had_prior_emergency"]  = 1.0 if em  > 0 else 0.0
    d["had_prior_inpatient"]  = 1.0 if inp > 0 else 0.0

    # Poly-pharmacy flag
    meds = float(d.get("num_medications", 0) or 0)
    d["polypharmacy"] = 1.0 if meds >= 10 else 0.0

    # Diabetes as primary diagnosis
    diag1 = str(d.get("diag_1", ""))
    d["diabetes_as_primary"] = 1.0 if diag1.startswith("250") else 0.0

    return d


def _safe_encode(value: Any, encoder) -> int:
    str_val = str(value)
    if str_val in encoder.classes_:
        return int(encoder.transform([str_val])[0])
    return 0   # fallback to most-frequent class


def _build_feature_row(patient_dict: dict) -> pd.DataFrame:
    """Convert a raw patient dict to a model-ready single-row DataFrame."""
    _, encoders, feature_names, _ = _load_artifacts()

    # Apply the same feature engineering that was used during training
    enriched = _engineer(patient_dict)

    row: dict[str, Any] = {}
    for feat in feature_names:
        raw_val = enriched.get(feat, None)
        if feat in encoders:
            if raw_val is None:
                raw_val = "Unknown"
            row[feat] = _safe_encode(raw_val, encoders[feat])
        else:
            row[feat] = float(raw_val) if raw_val is not None else 0.0

    return pd.DataFrame([row], columns=feature_names)


def predict_risk(patient_dict: dict) -> dict:
    """
    Run XGBoost inference + SHAP attribution for one patient.

    Returns:
        readmission_probability: float in [0, 1]
        risk_tier: 'LOW' | 'MODERATE' | 'HIGH'
        top_risk_factors: top 5 SHAP-positive features
        top_protective_factors: top 5 SHAP-negative features
    """
    model, _, feature_names, explainer = _load_artifacts()

    X = _build_feature_row(patient_dict)

    prob = float(model.predict_proba(X)[0, 1])

    if prob < 0.30:
        risk_tier = "LOW"
    elif prob < 0.55:
        risk_tier = "MODERATE"
    else:
        risk_tier = "HIGH"

    # SHAP values for the positive class
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    feature_impacts = sorted(
        zip(feature_names, sv.tolist()), key=lambda x: x[1], reverse=True
    )

    top_risk_factors = [
        {"feature": f, "shap_value": round(v, 4)}
        for f, v in feature_impacts[:5]
        if v > 0
    ]
    top_protective_factors = [
        {"feature": f, "shap_value": round(v, 4)}
        for f, v in reversed(feature_impacts[-5:])
        if v < 0
    ]

    return {
        "readmission_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "top_risk_factors": top_risk_factors,
        "top_protective_factors": top_protective_factors,
    }
