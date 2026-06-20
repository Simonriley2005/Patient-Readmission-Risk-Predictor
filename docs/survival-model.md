# Survival Model: Cox Proportional Hazards Time-to-Readmission

## Table of Contents

- [Overview](#overview)
- [Why Cox PH](#why-cox-ph)
- [Dataset and Exclusions](#dataset-and-exclusions)
- [Censoring Scheme](#censoring-scheme)
- [Feature Selection](#feature-selection)
- [Training](#training)
- [Model Performance](#model-performance)
- [Hazard Ratios](#hazard-ratios)
- [Inference](#inference)
- [Artifacts](#artifacts)
- [Known Limitations](#known-limitations)

---

## Overview

The survival model estimates **time-to-readmission** for individual patients using a Cox Proportional Hazards (Cox PH) model trained on the UCI Diabetes 130-US Hospitals dataset. Rather than outputting a binary readmission label, it outputs a **median survival time** (in days) and a **survival curve** — the probability that a patient has not been readmitted by a given point in time.

| File | Role |
|---|---|
| `care-ai/data/train_survival_model.py` | Training script — data prep, censoring, Cox PH fit, artifact export |
| `care-ai/app/ml/survival_model.py` | Inference wrapper — loads artifacts once, runs per-patient prediction |

---

## Why Cox PH

Several alternatives were considered and rejected:

| Approach | Reason rejected |
|---|---|
| Weibull / Exponential (parametric) | Requires assuming a specific shape for the baseline hazard. That assumption is unverifiable here and can badly misfit the data. |
| Kaplan-Meier | Non-parametric and accurate for population-level curves, but accepts no covariates — cannot produce patient-level predictions. |
| DeepHit / deep survival models | Require far larger datasets to generalize and produce opaque predictions with no interpretable coefficients. |

Cox PH is **semi-parametric**: it makes no assumption about the baseline hazard shape, yet still produces interpretable per-covariate hazard ratios. It is the standard baseline for clinical survival analysis.

---

## Dataset and Exclusions

**Source:** UCI Diabetes 130-US Hospitals dataset (UCI repository ID 296), fetched via `ucimlrepo`.

| Metric | Value |
|---|---|
| Rows after exclusions | 99,343 |
| Observed events (readmitted within 30 days) | 11,314 |
| Right-censored observations | 88,029 |

**Exclusion rule:** patients with the following `discharge_disposition_id` codes are removed entirely before training. These patients died in hospital or were discharged to hospice — they cannot be readmitted and their inclusion would bias hazard estimates downward.

| Code | Meaning |
|---|---|
| 11 | Expired |
| 13 | Hospice / medical facility |
| 14 | Hospice / home |
| 19 | Expired at home (Medicaid only) |
| 20 | Expired in a medical facility (Medicaid only) |
| 21 | Expired — place unknown |

---

## Censoring Scheme

The raw dataset records readmission as one of three string values: `<30`, `>30`, or `NO`. Because the dataset does not contain actual discharge-to-readmission day counts, durations are approximated as follows:

| `readmitted` value | `duration_days` | `event` | Interpretation |
|---|---|---|---|
| `<30` | 15 | 1 | Readmission observed. Duration set to 15 days (midpoint of the 0–30 day window — actual day unknown). |
| `>30` | 30 | 0 | Readmission occurred but outside the 30-day window. Right-censored at the window boundary. |
| `NO` | 60 | 0 | No readmission observed in the study period. Right-censored at 60 days. |

> **Right-censoring** means we know the patient had not been readmitted up to the censoring point, but we have no information after that. Cox PH handles censored observations natively — they still contribute to the likelihood.

The 15-day midpoint for `<30` events is a deliberate approximation. It introduces imprecision in the absolute duration estimates but does not invalidate the direction or ranking of hazard ratios.

---

## Feature Selection

Only 9 of the 40+ available dataset features are used. Cox PH models are sensitive to multicollinearity: including many correlated covariates inflates standard errors and can reverse coefficient signs, making the model uninterpretable and unstable.

Features were selected for **low pairwise correlation** and **clinical interpretability**:

| Feature | Type | Encoding |
|---|---|---|
| `age` | Categorical (age bands) | Label-encoded to integer |
| `time_in_hospital` | Numeric | Used as-is (median imputation for missing) |
| `num_medications` | Numeric | Used as-is |
| `num_lab_procedures` | Numeric | Used as-is |
| `number_diagnoses` | Numeric | Used as-is |
| `insulin` | Categorical | Label-encoded to integer |
| `diabetesMed` | Categorical | Label-encoded to integer |
| `discharge_disposition_id` | Numeric | Used as-is |
| `admission_source_id` | Numeric | Used as-is |

Remaining numeric features are median-imputed for any missing values. Categorical features default to `"Unknown"` for missing values before label encoding.

---

## Training

The model is trained with `lifelines.CoxPHFitter` using L2 regularization (`penalizer=0.1`) to further suppress coefficient instability from residual correlations.

```python
cph = CoxPHFitter(penalizer=0.1)
cph.fit(df, duration_col="duration_days", event_col="event")
```

To retrain from scratch:

```bash
cd "C:/Patient Readmission Model/care-ai"
python data/train_survival_model.py
```

The script fetches the UCI dataset, applies exclusions, encodes categoricals, fits the Cox model, prints the full summary, and saves artifacts to `care-ai/models/`.

---

## Model Performance

| Metric | Value |
|---|---|
| Concordance Index (C-index) | 0.5787 |
| Partial AIC | 258,552.08 |
| Training rows | 99,343 |
| Event rate | 11.39% (11,314 / 99,343) |

The **concordance index** measures the fraction of patient pairs where the model correctly ranks which patient will be readmitted sooner. A value of 0.5 is chance; 1.0 is perfect. A C-index of 0.58 indicates the model has a modest but real discriminative signal — it ranks patients better than chance, but the margin is narrow. See [Known Limitations](#known-limitations).

---

## Hazard Ratios

The hazard ratio `exp(coef)` for a feature represents the multiplicative change in the instantaneous readmission hazard for a one-unit increase in that feature, holding all other features constant. A value above 1.0 increases hazard (sooner readmission); below 1.0 decreases hazard.

These are the exact values from `cph.print_summary()` on the training run:

| Feature | Hazard Ratio `exp(coef)` | p-value | Significant? |
|---|---|---|---|
| `age` | 1.01 | 0.01 | Yes |
| `time_in_hospital` | 1.01 | < 0.005 | Yes |
| `num_medications` | 1.00 | < 0.005 | Yes |
| `num_lab_procedures` | 1.00 | 0.01 | Yes |
| `number_diagnoses` | 1.04 | < 0.005 | Yes |
| `insulin` | 1.00 | 0.76 | No |
| `diabetesMed` | 1.09 | < 0.005 | Yes |
| `discharge_disposition_id` | 1.02 | < 0.005 | Yes |
| `admission_source_id` | 1.00 | 0.16 | No |

**Notable observations:**

- `diabetesMed` (HR = 1.09) is the strongest significant predictor — patients on diabetes medication have ~9% higher hazard, likely a proxy for disease severity.
- `number_diagnoses` (HR = 1.04) shows that each additional diagnosis meaningfully compounds readmission risk.
- `insulin` and `admission_source_id` are not statistically significant and contribute negligibly to predictions. They remain in the feature set because removing them does not materially change the other coefficients and they may carry signal on edge-case patient profiles.
- All significant hazard ratios are close to 1.0. This is consistent with the modest C-index: the model captures real signal, but no single feature dominates.

---

## Inference

**Entry point:** `care-ai/app/ml/survival_model.py`, function `predict_survival`.

```python
from app.ml.survival_model import predict_survival

result = predict_survival({
    "age": "[70-80)",
    "time_in_hospital": 5,
    "num_medications": 12,
    "num_lab_procedures": 40,
    "number_diagnoses": 7,
    "insulin": "No",
    "diabetesMed": "Yes",
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
})
```

**Return value:**

```json
{
  "estimated_days_to_readmission": 60.0,
  "survival_curve": [
    {"time": 15.0, "survival_probability": 0.9012},
    {"time": 20.0, "survival_probability": 0.8843},
    ...
    {"time": 60.0, "survival_probability": 0.4971}
  ]
}
```

| Field | Type | Description |
|---|---|---|
| `estimated_days_to_readmission` | `float` | Median survival time: the first time `t` where `S(t) <= 0.5`. If survival never reaches 0.5 within the observed time range, the last observed time point is returned. |
| `survival_curve` | `list[dict]` | Sampled survival curve — up to ~20 checkpoints spaced evenly across the time axis. Each entry has `time` (days) and `survival_probability` (0–1). |

**Loading behavior:** artifacts are loaded from disk exactly once per process via `functools.lru_cache(maxsize=1)`. Subsequent calls within the same process hit the in-memory cache. The model is never reloaded per request.

**Unseen categorical labels:** if a categorical feature value was not present in training, the encoder falls back to integer `0` — a safe no-crash default. This may slightly misrepresent the patient but will not raise an exception.

---

## Artifacts

Training saves four files to `care-ai/models/`:

| File | Contents |
|---|---|
| `cox_survival.joblib` | Fitted `CoxPHFitter` object |
| `survival_encoders.joblib` | `dict` of `LabelEncoder` instances keyed by feature name (`age`, `insulin`, `diabetesMed`) |
| `survival_features.joblib` | Ordered `list[str]` of the 9 feature names |
| `survival_metrics.json` | `concordance_index` and `hazard_ratios` dict — human-readable summary of the training run |

Example `survival_metrics.json`:

```json
{
  "concordance_index": 0.5787,
  "hazard_ratios": {
    "age": 1.01,
    "time_in_hospital": 1.01,
    "num_medications": 1.0,
    "num_lab_procedures": 1.0,
    "number_diagnoses": 1.04,
    "insulin": 1.0,
    "diabetesMed": 1.09,
    "discharge_disposition_id": 1.02,
    "admission_source_id": 1.0
  }
}
```

---

## Known Limitations

1. **Modest discriminative power.** A C-index of 0.58 is only slightly above chance (0.5). The model reliably ranks patients better than random, but the margin is not large enough to use as a standalone clinical decision tool. Treat predictions as **directional signals**, not precise forecasts.

2. **Imprecise duration values.** The dataset does not record actual days between discharge and readmission. The 15-day midpoint for `<30` events is an approximation. The absolute `estimated_days_to_readmission` value should not be interpreted as a precise day count — it is a relative risk ranking tool.

3. **Coarse censoring.** All non-`<30` patients are lumped into two censoring buckets (30 days or 60 days). Patients who were readmitted on day 45 and patients never readmitted at all receive the same `event=0` treatment within their respective groups. This compresses the variance the model can learn from.

4. **Label encoding of ordinal categories.** Age bands (e.g., `[70-80)`) are label-encoded to integers, which imposes an arbitrary ordinal mapping. The direction of the age hazard ratio (1.01) is clinically plausible, but the encoded integer distances between bands do not correspond to equal year intervals.

5. **Static model.** The model is trained once on a fixed dataset snapshot. It does not update as new patient data arrives. Periodic retraining is recommended if the patient population or clinical practices shift significantly.
