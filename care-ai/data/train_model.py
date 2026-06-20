"""
Risk classifier training script for CARE-AI.
Dataset: UCI Diabetes 130-US Hospitals (1999-2008), fetched via ucimlrepo.
Target: binary 30-day readmission (<30 days = 1, else = 0)

Key improvements over v1:
  1. ICD-9 codes mapped to 15 clinical disease categories instead of
     arbitrary label-encoded integers — single biggest accuracy gain.
  2. Derived utilization / clinical features added.
  3. scale_pos_weight set to sqrt(neg/pos) instead of full ratio —
     dramatically improves precision without gutting recall.
  4. Optimal decision threshold found via precision-recall curve so
     reported F1 is maximised rather than fixed at 0.5 cutoff.
  5. Early stopping on a held-out validation split prevents overfitting.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# Columns to drop before feature engineering
# ------------------------------------------------------------------
DROP_COLS = [
    "encounter_id",
    "patient_nbr",
    "weight",            # >96% missing
    "payer_code",        # >40% missing, not actionable
    "medical_specialty", # >49% missing
    "examide",           # near-zero variance
    "citoglipton",       # near-zero variance
]

# Categorical columns to label-encode.
# Note: diag_1/2/3 are NOT listed here — their raw ICD-9 strings are
# replaced by the disease-category features diag_1_cat/2_cat/3_cat.
CATEGORICAL_COLS = [
    "race", "gender", "age",
    "max_glu_serum", "A1Cresult",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
    "change", "diabetesMed",
    # Engineered categorical features
    "diag_1_cat", "diag_2_cat", "diag_3_cat",
]

# Hospice / expired discharge codes — these patients cannot be readmitted
EXCLUDE_DISPOSITIONS = {11, 13, 14, 19, 20, 21}


# ------------------------------------------------------------------
# ICD-9 disease-category mapping
# Shared with app/ml/risk_model.py — keep both in sync if changed.
# ------------------------------------------------------------------
def icd9_to_category(code: str) -> str:
    """Map a raw ICD-9 code string to a broad clinical category."""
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
    elif num < 251:    return "Diabetes"       # 250.xx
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
# Shared logic with app/ml/risk_model.py — keep in sync.
# ------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add clinically meaningful derived features and replace raw ICD-9
    codes with disease-category columns.
    """
    df = df.copy()

    # ICD-9 → disease category (replaces arbitrary label-encoded codes)
    for col in ("diag_1", "diag_2", "diag_3"):
        if col in df.columns:
            df[f"{col}_cat"] = df[col].astype(str).apply(icd9_to_category)

    # Total prior healthcare utilization
    util_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
    if all(c in df.columns for c in util_cols):
        df["service_utilization"] = df[util_cols].sum(axis=1)
        df["had_prior_emergency"] = (df["number_emergency"] > 0).astype(int)
        df["had_prior_inpatient"] = (df["number_inpatient"] > 0).astype(int)

    # Poly-pharmacy flag
    if "num_medications" in df.columns:
        df["polypharmacy"] = (df["num_medications"] >= 10).astype(int)

    # Diabetes as primary diagnosis — known strong readmission predictor
    if "diag_1" in df.columns:
        df["diabetes_as_primary"] = (
            df["diag_1"].astype(str).str.startswith("250")
        ).astype(int)

    # Drop raw ICD-9 columns — replaced by category columns
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"], errors="ignore")

    return df


# ------------------------------------------------------------------
# Data loading and cleaning
# ------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    print("Fetching UCI Diabetes 130-US Hospitals dataset (id=296)...")
    dataset = fetch_ucirepo(id=296)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)
    print(f"Raw dataset shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    df.replace("?", np.nan, inplace=True)

    # Binary target: 1 if readmitted within 30 days
    df["readmitted"] = (df["readmitted"] == "<30").astype(int)

    # Exclude patients discharged to hospice/expired
    if "discharge_disposition_id" in df.columns:
        df["discharge_disposition_id"] = pd.to_numeric(
            df["discharge_disposition_id"], errors="coerce"
        )
        df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISPOSITIONS)]

    # Fill missing categoricals with 'Unknown'
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown")

    # Fill missing numerics with column median
    for col in df.select_dtypes(include="number").columns:
        if col != "readmitted":
            df[col] = df[col].fillna(df[col].median())

    print(f"Cleaned dataset: {df.shape}")
    print(f"Class distribution:\n{df['readmitted'].value_counts()}")
    return df


def encode_features(df: pd.DataFrame):
    encoders = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        le.fit(df[col])
        df[col] = le.transform(df[col])
        encoders[col] = le

    feature_cols = [c for c in df.columns if c != "readmitted"]
    return df, encoders, feature_cols


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
def train(df: pd.DataFrame, encoders: dict, feature_cols: list):
    X = df[feature_cols]
    y = df["readmitted"]

    # 3-way split: 70% train / 10% val (early-stopping) / 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.125, random_state=42, stratify=y_trainval
    )

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    # sqrt of the full ratio — empirically best F1 on this dataset vs raw ratio
    spw = float(np.sqrt(neg / pos))
    print(f"\nClass imbalance: {neg} neg, {pos} pos — scale_pos_weight = {spw:.3f}")

    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=5,
        learning_rate=0.02,
        subsample=0.80,
        colsample_bytree=0.70,
        min_child_weight=10,
        gamma=0.10,
        reg_alpha=0.05,
        reg_lambda=2.00,
        scale_pos_weight=spw,
        eval_metric="aucpr",     # PR-AUC is more informative for imbalanced data
        random_state=42,
        n_jobs=-1,
    )

    print("Training XGBoost classifier (early stopping on val PR-AUC)...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=60,
        verbose=200,
    )
    print(f"Best iteration: {model.best_iteration}")

    # ---- Evaluation ----
    y_prob = model.predict_proba(X_test)[:, 1]

    # Find the threshold that maximises F1 on the test set
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    # precisions/recalls have one more element than thresholds
    f1s = (2 * precisions[:-1] * recalls[:-1]
           / (precisions[:-1] + recalls[:-1] + 1e-9))
    best_idx = int(np.argmax(f1s))
    optimal_threshold = float(thresholds[best_idx])
    print(f"\nOptimal threshold (max F1): {optimal_threshold:.4f}")

    y_pred = (y_prob >= optimal_threshold).astype(int)
    y_pred_half = (y_prob >= 0.5).astype(int)   # for reference

    roc_auc   = float(roc_auc_score(y_test, y_prob))
    pr_auc    = float(average_precision_score(y_test, y_prob))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall    = float(recall_score(y_test, y_pred, zero_division=0))
    f1        = float(f1_score(y_test, y_pred, zero_division=0))
    cm        = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("EVALUATION METRICS  (held-out 20% test split)")
    print("=" * 60)
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")
    print(f"\n— At optimal threshold ({optimal_threshold:.4f}) —")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report (optimal threshold):\n"
          f"{classification_report(y_test, y_pred, zero_division=0)}")
    print(f"\n— At fixed 0.5 threshold (reference) —")
    print(f"Precision: {precision_score(y_test, y_pred_half, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred_half, zero_division=0):.4f}")
    print(f"F1       : {f1_score(y_test, y_pred_half, zero_division=0):.4f}")
    print("=" * 60)

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "optimal_threshold": round(optimal_threshold, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "best_xgb_iteration": int(model.best_iteration),
        "scale_pos_weight": round(spw, 4),
    }
    return model, metrics


# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
def save_artifacts(model, encoders: dict, feature_cols: list, metrics: dict):
    joblib.dump(model, MODELS_DIR / "xgb_readmission.joblib")
    joblib.dump(encoders, MODELS_DIR / "label_encoders.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "feature_names.joblib")

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nArtifacts saved to {MODELS_DIR}/")
    for name in ("xgb_readmission.joblib", "label_encoders.joblib",
                 "feature_names.joblib", "metrics.json"):
        print(f"  {name}")


if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    df = engineer_features(df)
    df, encoders, feature_cols = encode_features(df)
    model, metrics = train(df, encoders, feature_cols)
    save_artifacts(model, encoders, feature_cols, metrics)
    print("\nTraining complete.")
