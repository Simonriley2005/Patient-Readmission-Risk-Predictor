---
name: Survival Model Documentation
description: Key facts about the Cox PH survival model — what was built, real metrics, censoring scheme, and doc location
type: project
---

A Cox Proportional Hazards time-to-readmission model was documented in `docs/survival-model.md`.

Key facts to carry forward:
- Training script: `care-ai/data/train_survival_model.py`
- Inference wrapper: `care-ai/app/ml/survival_model.py`
- Dataset: 99,343 rows (UCI Diabetes 130-US Hospitals, ID 296), after excluding hospice/expired discharge codes {11,13,14,19,20,21}
- Events: 11,314 (event=1), 88,029 censored (event=0)
- Concordance Index: 0.5787 — modest, directional only
- Partial AIC: 258,552.08
- Censoring: `<30` → 15 days / event=1; `>30` → 30 days / event=0; `NO` → 60 days / event=0
- 9 features used (not 40+) to avoid multicollinearity instability
- `diabetesMed` HR=1.09 is the strongest significant predictor; `insulin` and `admission_source_id` not significant
- Inference: `predict_survival()` returns `estimated_days_to_readmission` (median survival) + `survival_curve`; lru_cache singleton
- Artifacts in `care-ai/models/`: cox_survival.joblib, survival_encoders.joblib, survival_features.joblib, survival_metrics.json

**Why:** Survival model added to complement the binary XGBoost risk classifier — provides a time dimension to readmission risk.
**How to apply:** When documenting or discussing readmission model outputs, distinguish the classifier (probability label) from the survival model (time-to-event estimate). Note the C-index limitation clearly — the model is directional, not precise.
