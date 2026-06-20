"""
Cox PH survival model inference wrapper.
Loaded once via lru_cache; returns median survival time and survival curve.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[2]  # care-ai/
MODELS_DIR = ROOT / "models"


@functools.lru_cache(maxsize=1)
def _load_survival_artifacts():
    """Load Cox model, encoders, and feature list exactly once."""
    cph = joblib.load(MODELS_DIR / "cox_survival.joblib")
    encoders = joblib.load(MODELS_DIR / "survival_encoders.joblib")
    feature_names: list[str] = joblib.load(MODELS_DIR / "survival_features.joblib")
    return cph, encoders, feature_names


def _build_survival_row(patient_dict: dict) -> pd.DataFrame:
    """Prepare a single-row DataFrame aligned to survival model features."""
    _, encoders, feature_names = _load_survival_artifacts()

    row: dict[str, Any] = {}
    for feat in feature_names:
        raw_val = patient_dict.get(feat, None)

        if feat in encoders:
            le = encoders[feat]
            str_val = str(raw_val) if raw_val is not None else "Unknown"
            if str_val in le.classes_:
                row[feat] = int(le.transform([str_val])[0])
            else:
                row[feat] = 0  # safe fallback for unseen labels
        else:
            row[feat] = float(raw_val) if raw_val is not None else 0.0

    return pd.DataFrame([row], columns=feature_names)


def predict_survival(patient_dict: dict) -> dict:
    """
    Run Cox PH inference for one patient.

    Returns:
        estimated_days_to_readmission: median survival time (float)
        survival_curve: 61-point daily series [{time, survival_probability, cumulative_incidence}]
        peak_hazard_day: day with highest instantaneous readmission hazard
    """
    cph, _, _ = _load_survival_artifacts()
    X = _build_survival_row(patient_dict)

    # Evaluate at daily resolution (0–60 days) for a smooth chart
    times_daily = np.linspace(0, 60, 61)
    sf = cph.predict_survival_function(X, times=times_daily)
    probs = sf.iloc[:, 0].tolist()

    # Median survival: first day where S(t) <= 0.5
    median_days: float = 60.0
    for t, p in zip(times_daily, probs):
        if p <= 0.5:
            median_days = float(t)
            break

    # Build daily curve with cumulative incidence (1 - S(t))
    curve = [
        {
            "time": int(t),
            "survival_probability": round(float(p), 4),
            "cumulative_incidence": round(float(1.0 - p), 4),
        }
        for t, p in zip(times_daily, probs)
    ]

    # Peak hazard day: where cumulative incidence rises fastest (max Δ between consecutive days)
    max_delta, peak_hazard_day = 0.0, 15
    for i in range(1, len(curve)):
        delta = curve[i]["cumulative_incidence"] - curve[i - 1]["cumulative_incidence"]
        if delta > max_delta:
            max_delta = delta
            peak_hazard_day = curve[i]["time"]

    return {
        "estimated_days_to_readmission": round(median_days, 1),
        "survival_curve": curve,
        "peak_hazard_day": peak_hazard_day,
    }
