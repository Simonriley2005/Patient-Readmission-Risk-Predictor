# CARE-AI Architecture Overview

## Table of Contents

- [System Diagram](#system-diagram)
- [Components](#components)
- [End-to-End Request Trace](#end-to-end-request-trace)
- [Final Response Shape](#final-response-shape)

---

## System Diagram

```
POST /api/v1/predict
        |
        v
  [FastAPI Router]
        |
        v
  [PredictionService]  <-- orchestrates all ML calls, no HTTP awareness
        |
        +---> [XGBoost Classifier] --> risk_probability, risk_tier
        |
        +---> [SHAP Explainer]     --> top_5_risk_factors, top_5_protective
        |
        +---> [Recommendation Engine] --> recommendation (always)
        |
        +---> (MODERATE / HIGH only)
        |         |
        |         +---> [Cox PH Survival Model] --> estimated_days, survival_curve
        |         |
        |         +---> [Groq LLM Narrative]    --> clinical_narrative (try/except)
        |
        v
  JSON Response
```

---

## Components

| Component | Model / Method | Key Specs | Output |
|---|---|---|---|
| Risk Classifier | XGBoost | 42 features, 400 trees, scale_pos_weight=7.78 | probability, risk_tier |
| SHAP Explainability | TreeExplainer (exact) | lru_cache singleton, O(TLD) | top 5 risk + top 5 protective features |
| Survival Model | Cox PH | 9 features, C-index=0.5787 | estimated_days_to_readmission, survival_curve |
| Recommendation Engine | Deterministic rule lookup | 19 rules + fallback | recommendation string |
| Narrative Generator | Groq llama-3.3-70b-versatile | temp=0.3, max_tokens=300 | clinical_narrative string |

**Risk tier thresholds:** LOW < 0.30 | MODERATE 0.30–0.55 | HIGH >= 0.55

**Classifier evaluation:** ROC-AUC 0.6673, F1 0.2762 (positive class), Recall 0.5068

**Survival model top hazard ratios:** number_diagnoses HR=1.04, diabetesMed HR=1.09, discharge_disposition_id HR=1.02

---

## End-to-End Request Trace

**1. Request arrives.**
`POST /api/v1/predict` receives a patient JSON body. The router validates it against `PatientInput` (Pydantic schema, 42 fields) and passes the model object to `PredictionService.predict()`. No ML logic runs in the router.

**2. XGBoost classification.**
`PredictionService` calls the risk classifier with the 42-feature vector. XGBoost (400 trees, scale_pos_weight=7.78) returns a scalar `risk_probability`. Example default patient: `0.1921`. The tier is assigned: < 0.30 → `LOW`, 0.30–0.55 → `MODERATE`, >= 0.55 → `HIGH`.

**3. SHAP explanation.**
The SHAP TreeExplainer singleton (loaded once via `lru_cache`) computes exact Shapley values for the same 42-feature vector. The service selects the top 5 positive-SHAP features (`risk_factors`) and top 5 negative-SHAP features (`protective_factors`) and attaches them to the result.

**4. Recommendation lookup.**
The recommendation engine performs a deterministic rule lookup keyed on the top SHAP feature name. One of 19 specific rules is returned, or the guaranteed fallback fires. This step always runs regardless of risk tier.

**5. MODERATE/HIGH gate.**
If `risk_tier` is LOW, steps 6 and 7 are skipped. Their fields are `null` in the response.

**6. Cox PH survival estimate** (MODERATE/HIGH only).
The survival model receives 9 features extracted from the patient input. It returns `estimated_days_to_readmission` (median survival time) and a `survival_curve` array. Concordance index: 0.5787.

**7. Groq narrative generation** (MODERATE/HIGH only).
The narrative generator receives only the already-computed numbers (probability, tier, top features, recommendation, estimated days) — never raw patient data. It calls `llama-3.3-70b-versatile` (temperature=0.3, max_tokens=300) via the Groq API. The entire call is wrapped in `try/except`; if it fails, `clinical_narrative` is `null` and the rest of the response is unaffected.

**8. Response assembled and returned.**
`PredictionService` returns a `RiskPredictionResponse` object. The router serializes it to JSON. A LOW-tier response omits survival and narrative fields. A HIGH-tier response includes all fields.

---

## Final Response Shape

```json
{
  "risk_probability": 0.1921,
  "risk_tier": "LOW",
  "risk_factors": ["feature_a", "feature_b", "..."],
  "protective_factors": ["feature_x", "feature_y", "..."],
  "recommendation": "...",
  "estimated_days_to_readmission": null,
  "survival_curve": null,
  "clinical_narrative": null
}
```

For MODERATE/HIGH patients, `estimated_days_to_readmission`, `survival_curve`, and `clinical_narrative` are populated.
