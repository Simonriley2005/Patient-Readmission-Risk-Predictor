"""
Cox Proportional Hazards survival model for time-to-readmission.

Censoring scheme:
  - event=1 (observed readmission): readmitted == '<30'
  - event=0 (censored): readmitted == '>30' or 'NO'
    Patients not readmitted within 30 days are right-censored at their
    last known follow-up; we assign a nominal duration of 30 days for
    the '>30' group and 60 days for 'NO' (no readmission observed in
    the study window). Patients discharged to hospice/expired are
    excluded entirely — they cannot be readmitted and would bias
    the hazard estimates.

Feature set rationale:
  Cox PH models are sensitive to multicollinearity; using all 40+
  classifier features leads to unstable hazard ratios and inflated
  standard errors. We select a small, clinically interpretable set
  of features with low pairwise correlation.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Small, clinically interpretable feature set for Cox model.
# Chosen for low pairwise correlation and clinical relevance.
SURVIVAL_FEATURES = [
    "age",
    "time_in_hospital",
    "num_medications",
    "num_lab_procedures",
    "number_diagnoses",
    "insulin",
    "diabetesMed",
    "discharge_disposition_id",
    "admission_source_id",
]

# Hospice/expired discharge codes — exclude from survival analysis
EXCLUDE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}


def load_and_prepare() -> pd.DataFrame:
    print("Fetching UCI Diabetes 130-US Hospitals dataset...")
    dataset = fetch_ucirepo(id=296)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)
    df.replace("?", np.nan, inplace=True)

    # Exclude hospice/expired — these patients cannot be readmitted
    if "discharge_disposition_id" in df.columns:
        df["discharge_disposition_id"] = pd.to_numeric(
            df["discharge_disposition_id"], errors="coerce"
        )
        df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISPOSITIONS)]

    print(f"After exclusion: {df.shape[0]} rows")
    return df


def build_survival_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct right-censored (duration, event) columns.

    duration_days:
      '<30'  -> 15  (midpoint approximation; actual days unknown)
      '>30'  -> 30  (right-censored at study window boundary)
      'NO'   -> 60  (right-censored; no readmission in study period)

    event (1 = readmission observed, 0 = censored):
      '<30'  -> 1
      '>30'  -> 0   (censored: readmitted but after 30-day window)
      'NO'   -> 0   (censored: not readmitted during study)
    """
    readmitted = df["readmitted"].astype(str).str.strip()

    df = df.copy()
    df["duration_days"] = readmitted.map({"<30": 15, ">30": 30, "NO": 60})
    df["event"] = (readmitted == "<30").astype(int)

    # Drop rows where duration could not be mapped
    df = df.dropna(subset=["duration_days"])
    print(f"Survival events: {df['event'].sum()} readmitted, "
          f"{(df['event'] == 0).sum()} censored")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    encoders = {}
    cat_features = ["age", "insulin", "diabetesMed"]
    for col in cat_features:
        if col not in df.columns:
            continue
        df[col] = df[col].fillna("Unknown").astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders


def train_cox(df: pd.DataFrame) -> CoxPHFitter:
    cols = SURVIVAL_FEATURES + ["duration_days", "event"]
    sub = df[cols].copy()

    # Fill remaining numeric NaN with median
    for col in SURVIVAL_FEATURES:
        if sub[col].dtype in [np.float64, np.int64, float, int]:
            sub[col] = sub[col].fillna(sub[col].median())

    cph = CoxPHFitter(penalizer=0.1)  # L2 regularization for stability
    print("\nFitting Cox Proportional Hazards model...")
    cph.fit(sub, duration_col="duration_days", event_col="event")

    print("\n" + "=" * 60)
    print("COX PH MODEL SUMMARY")
    print("=" * 60)
    cph.print_summary()

    # Concordance index
    c_index = cph.concordance_index_
    print(f"\nConcordance Index: {c_index:.4f}")
    print("=" * 60)

    return cph, c_index


def save_artifacts(cph: CoxPHFitter, encoders: dict, c_index: float):
    joblib.dump(cph, MODELS_DIR / "cox_survival.joblib")
    joblib.dump(encoders, MODELS_DIR / "survival_encoders.joblib")
    joblib.dump(SURVIVAL_FEATURES, MODELS_DIR / "survival_features.joblib")

    summary_df = cph.summary
    hazard_ratios = {
        col: round(float(summary_df.loc[col, "exp(coef)"]), 4)
        for col in summary_df.index
        if col in SURVIVAL_FEATURES
    }
    meta = {"concordance_index": round(c_index, 4), "hazard_ratios": hazard_ratios}
    with open(MODELS_DIR / "survival_metrics.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nArtifacts saved to {MODELS_DIR}/")
    print("  cox_survival.joblib")
    print("  survival_encoders.joblib")
    print("  survival_features.joblib")
    print("  survival_metrics.json")


if __name__ == "__main__":
    df = load_and_prepare()
    df = build_survival_target(df)
    df, encoders = encode_categoricals(df)
    cph, c_index = train_cox(df)
    save_artifacts(cph, encoders, c_index)
    print("\nSurvival model training complete.")
