# Prediction Service

**File:** `care-ai/app/services/prediction_service.py`

The prediction service is the single orchestration point for the CARE-AI pipeline. It accepts a validated patient record, coordinates all ML and language model components in sequence, and returns a fully populated response. It contains no FastAPI imports — it is pure Python and can be called and tested independently of the web server.

## Table of Contents

- [Function Signature](#function-signature)
- [Orchestration Pipeline](#orchestration-pipeline)
  - [Step 1 — Schema Flattening](#step-1--schema-flattening)
  - [Step 2 — Risk Classification and SHAP Attribution](#step-2--risk-classification-and-shap-attribution)
  - [Step 3 — Recommendation Lookup](#step-3--recommendation-lookup)
  - [Step 4 — Survival Estimation (MODERATE/HIGH only)](#step-4--survival-estimation-moderatehigh-only)
  - [Step 5 — Narrative Generation (MODERATE/HIGH only)](#step-5--narrative-generation-moderatehigh-only)
  - [Step 6 — Response Construction](#step-6--response-construction)
- [Risk-Tier Gating](#risk-tier-gating)
- [Return Type](#return-type)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)
- [Testing Without the Web Server](#testing-without-the-web-server)

---

## Function Signature

```python
def run_prediction(patient: PatientInput) -> RiskPredictionResponse
```

| Parameter | Type           | Description                                      |
|-----------|----------------|--------------------------------------------------|
| `patient` | `PatientInput` | Validated Pydantic model of patient feature data |

**Returns:** `RiskPredictionResponse` — always fully populated; `estimated_days_to_readmission` and `clinical_summary` are `None` for LOW risk.

---

## Orchestration Pipeline

The function executes six steps in sequence. Steps 4 and 5 are conditional on the risk tier produced by Step 2.

```
PatientInput
     │
     ▼
[1] to_flat_dict()           — Pydantic → hyphenated-key dict
     │
     ▼
[2] predict_risk()           — XGBoost inference + SHAP attribution
     │
     ├── probability
     ├── risk_tier            ──────────────────────────────┐
     ├── top_risk_factors                                   │
     └── top_protective_factors                             │
                                                            │
     ▼                                                      │
[3] get_recommendation()     — deterministic rule lookup    │
     │                                                      │
     ▼                                                      │
[4] predict_survival()  ◄── MODERATE or HIGH only ─────────┤
     │                                                      │
     ▼                                                      │
[5] generate_narrative() ◄── MODERATE or HIGH only ─────────┘
     │
     ▼
[6] RiskPredictionResponse
```

---

### Step 1 — Schema Flattening

```python
patient_dict = patient.to_flat_dict()
```

`PatientInput.to_flat_dict()` calls `model_dump(by_alias=True)` and then renames the five combination-drug fields from their Python-safe underscore aliases back to the original hyphenated column names used during model training:

| Python attribute            | Dict key                      |
|-----------------------------|-------------------------------|
| `glyburide_metformin`       | `glyburide-metformin`         |
| `glipizide_metformin`       | `glipizide-metformin`         |
| `glimepiride_pioglitazone`  | `glimepiride-pioglitazone`    |
| `metformin_rosiglitazone`   | `metformin-rosiglitazone`     |
| `metformin_pioglitazone`    | `metformin-pioglitazone`      |

The resulting `patient_dict` matches the UCI Diabetes 130-US Hospitals column naming scheme exactly, which is what all downstream ML functions expect.

---

### Step 2 — Risk Classification and SHAP Attribution

```python
risk_result = predict_risk(patient_dict)
```

`predict_risk` (in `app/ml/risk_model.py`) runs XGBoost inference and SHAP attribution in a single call. It returns four values extracted immediately after the call:

| Key                      | Type              | Description                                           |
|--------------------------|-------------------|-------------------------------------------------------|
| `readmission_probability`| `float`           | Predicted probability in [0, 1], rounded to 4 d.p.   |
| `risk_tier`              | `str`             | `LOW` (< 0.30), `MODERATE` (0.30–0.54), `HIGH` (≥ 0.55) |
| `top_risk_factors`       | `list[SHAPFactor]`| Up to 5 features with the largest positive SHAP values |
| `top_protective_factors` | `list[SHAPFactor]`| Up to 5 features with the largest negative SHAP values |

Artifacts (model, encoders, feature list, SHAP explainer) are loaded once per process via `lru_cache` and reused across all requests.

---

### Step 3 — Recommendation Lookup

```python
top_feature = top_risk_factors[0]["feature"] if top_risk_factors else ""
recommendation = get_recommendation(top_feature)
```

`get_recommendation` (in `app/services/recommendation.py`) performs a dictionary lookup against a static table of 20 clinically authored rules. The lookup key is the `feature` name of the highest-ranked SHAP risk factor.

Key properties:

- **Deterministic** — same input always produces the same output; no randomness, no external calls.
- **Never raises** — unknown feature names fall through to a generic safe-discharge recommendation via `dict.get(..., _DEFAULT_RECOMMENDATION)`.
- **Executed unconditionally** — recommendation is computed for all risk tiers, including LOW.

---

### Step 4 — Survival Estimation (MODERATE/HIGH only)

```python
if risk_tier in ("MODERATE", "HIGH"):
    survival_result = predict_survival(patient_dict)
    estimated_days = survival_result["estimated_days_to_readmission"]
```

`predict_survival` (in `app/ml/survival_model.py`) runs a Cox Proportional Hazards model and returns the median estimated days until readmission. This step is skipped entirely for LOW-risk patients for two reasons:

1. Survival estimates for low-risk patients carry high uncertainty and low clinical utility.
2. The Cox model is computationally heavier than the XGBoost classifier; skipping it for LOW conserves latency.

When skipped, `estimated_days` remains `None` and is passed through to the response as-is.

---

### Step 5 — Narrative Generation (MODERATE/HIGH only)

```python
clinical_summary = generate_narrative(
    probability=probability,
    risk_tier=risk_tier,
    top_risk_factors=top_risk_factors,
    top_protective_factors=top_protective_factors,
    recommendation=recommendation,
    estimated_days=estimated_days,
)
```

`generate_narrative` (in `app/ml/narrative_generator.py`) calls the Groq LLM API (`llama-3.3-70b-versatile`) to produce a three-sentence plain-language clinical handoff summary. It is gated on `MODERATE` or `HIGH` risk to conserve Groq free-tier quota (~14,400 requests/day).

**This function never raises.** It wraps every failure path in a broad `except Exception` block and returns a static fallback string instead:

```
"Clinical summary unavailable (narrative service offline or rate-limited).
Please refer to the structured risk factors and recommendation above."
```

Failure conditions that return the fallback string include:

- `GROQ_API_KEY` environment variable is absent or empty
- HTTP 429 rate-limit response from Groq
- Any network error or connection timeout
- `groq` package import failure
- Empty string returned by the model

The LLM receives only pre-computed numbers and feature names — never raw patient data — so it narrates the prediction but makes no independent clinical decision.

When skipped (LOW risk), `clinical_summary` remains `None`.

---

### Step 6 — Response Construction

```python
return RiskPredictionResponse(
    readmission_probability=probability,
    risk_tier=risk_tier,
    top_risk_factors=top_risk_factors,
    top_protective_factors=top_protective_factors,
    recommendation=recommendation,
    estimated_days_to_readmission=estimated_days,
    clinical_summary=clinical_summary,
)
```

The `RiskPredictionResponse` Pydantic model is constructed directly from the accumulated local variables. Pydantic validates all field types at construction time, so a malformed value from any upstream step will surface here as a `ValidationError` rather than propagating silently.

---

## Risk-Tier Gating

The table below summarises which fields are populated for each risk tier:

| Field                          | LOW      | MODERATE | HIGH     |
|--------------------------------|----------|----------|----------|
| `readmission_probability`      | always   | always   | always   |
| `risk_tier`                    | always   | always   | always   |
| `top_risk_factors`             | always   | always   | always   |
| `top_protective_factors`       | always   | always   | always   |
| `recommendation`               | always   | always   | always   |
| `estimated_days_to_readmission`| `None`   | float    | float    |
| `clinical_summary`             | `None`   | string   | string   |

---

## Return Type

`RiskPredictionResponse` fields:

| Field                          | Type                  | Description                                               |
|--------------------------------|-----------------------|-----------------------------------------------------------|
| `readmission_probability`      | `float`               | Predicted probability of 30-day readmission [0, 1]        |
| `risk_tier`                    | `str`                 | `LOW`, `MODERATE`, or `HIGH`                              |
| `top_risk_factors`             | `list[SHAPFactor]`    | Up to 5 features increasing readmission risk              |
| `top_protective_factors`       | `list[SHAPFactor]`    | Up to 5 features decreasing readmission risk              |
| `recommendation`               | `str`                 | Evidence-based clinical action string                     |
| `estimated_days_to_readmission`| `float \| None`       | Median days to readmission from Cox PH model; `None` if LOW|
| `clinical_summary`             | `str \| None`         | Groq-generated narrative; `None` if LOW or Groq is down   |

`SHAPFactor` fields:

| Field        | Type    | Description                                       |
|--------------|---------|---------------------------------------------------|
| `feature`    | `str`   | Feature name as it appears in the training dataset |
| `shap_value` | `float` | SHAP value rounded to 4 decimal places            |

---

## Design Decisions

**No FastAPI imports.** The service layer is deliberately decoupled from the HTTP framework. All routing, request parsing, and HTTP response serialisation live in the router (`app/routers/`). This means `run_prediction` can be imported and called in a unit test, a script, or a batch job without starting the web server.

**Fully typed end-to-end.** Every parameter and return value carries a type annotation. `PatientInput` and `RiskPredictionResponse` are Pydantic models; `predict_risk`, `predict_survival`, and `generate_narrative` all carry return-type annotations. Type errors surface at call boundaries rather than at serialisation time.

**Narrative failure is not a pipeline failure.** `generate_narrative` returns a fallback string on every exception, including Groq being down or rate-limited. The caller (`run_prediction`) therefore never needs to guard against a narrative exception. The response is always structurally complete.

**Gating conserves quota and latency.** Running the survival model and the LLM only for `MODERATE` and `HIGH` risk keeps p50 latency low for the majority of LOW-risk requests and avoids burning Groq free-tier quota on cases where a narrative adds little clinical value.

---

## Known Limitations

**Sequential execution.** Steps 4 (`predict_survival`) and 5 (`generate_narrative`) are independent of each other and could run in parallel. The current implementation runs them sequentially (step 4 → step 5). For the current latency budget this is acceptable, but a future version could parallelise them with `asyncio.gather` if either step becomes a bottleneck. The added complexity is not justified at this time.

**No request-level caching.** Identical patient inputs will repeat the full pipeline. If caching becomes necessary, it should be introduced at the router layer using a hash of the `PatientInput` fields, keeping this service layer stateless.

---

## Testing Without the Web Server

Because `run_prediction` has no HTTP dependencies, it can be called directly in tests:

```python
from app.schemas.patient import PatientInput
from app.services.prediction_service import run_prediction

def test_low_risk_patient_has_no_survival_estimate():
    patient = PatientInput(
        time_in_hospital=1,
        num_medications=3,
        number_inpatient=0,
        number_emergency=0,
    )
    response = run_prediction(patient)

    assert response.risk_tier == "LOW"
    assert response.estimated_days_to_readmission is None
    assert response.clinical_summary is None
    assert isinstance(response.recommendation, str)
    assert len(response.recommendation) > 0


def test_response_is_always_complete_even_when_groq_is_down(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    patient = PatientInput(number_inpatient=5, number_emergency=3)
    response = run_prediction(patient)

    # clinical_summary must be a non-None string for MODERATE/HIGH,
    # never a raised exception
    if response.risk_tier in ("MODERATE", "HIGH"):
        assert isinstance(response.clinical_summary, str)
```

> No `TestClient`, no `app` fixture, and no mock HTTP layer required.
