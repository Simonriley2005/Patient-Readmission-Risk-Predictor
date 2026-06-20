# Prediction Router

**File:** `care-ai/app/routers/prediction.py`

The prediction router is the HTTP boundary of CARE-AI. It handles request parsing, response serialisation, and error translation. All ML inference, business rules, and orchestration logic live in `services/` and `ml/`; the router calls exactly one function — `run_prediction()` — and translates its outcome into an HTTP response.

## Table of Contents

- [Router Registration](#router-registration)
- [Dependency Injection and Model Loading](#dependency-injection-and-model-loading)
- [POST /api/v1/predict](#post-apiv1predict)
  - [Request](#request)
  - [Response](#response)
  - [Error Handling](#error-handling)
  - [Status Codes](#status-codes)
  - [Example](#example)
- [GET /api/v1/health](#get-apiv1health)
  - [Response](#response-1)
  - [Status Codes](#status-codes-1)
  - [Example](#example-1)
- [Design Principles](#design-principles)
- [Known Limitations](#known-limitations)

---

## Router Registration

```python
router = APIRouter(prefix="/api/v1", tags=["prediction"])
```

The `/api/v1` prefix is set once at the router level. Individual endpoint decorators use only the suffix path (`/predict`, `/health`). This means adding a new versioned endpoint never requires repeating the prefix, and changing the API version requires editing one line.

The router is mounted in the main FastAPI application factory and appears under the `prediction` tag in the auto-generated OpenAPI docs at `/docs`.

---

## Dependency Injection and Model Loading

Both endpoints declare two FastAPI dependencies:

```python
_risk     = Depends(get_risk_model)
_survival = Depends(get_survival_model)
```

Each dependency function calls an `lru_cache`-wrapped loader:

| Dependency function  | Loader called               | Artifacts returned                                    |
|----------------------|-----------------------------|-------------------------------------------------------|
| `get_risk_model()`   | `_load_risk_artifacts()`    | XGBoost model, encoders, feature names, SHAP explainer |
| `get_survival_model()` | `_load_survival_artifacts()` | Cox PH model, survival encoders, survival feature names |

The `lru_cache` decorators on the loader functions act as process-level singletons. FastAPI calls the dependency function on every request, but the underlying loaders only deserialise model artifacts from disk on the very first call. All subsequent requests reuse the cached objects from memory.

Declaring the same dependencies on the health endpoint means the first call to `GET /api/v1/health` (typically at startup) pre-warms both models before any prediction request arrives.

> The `_risk` and `_survival` parameters are prefixed with an underscore to signal that the endpoint handler does not use their return values directly. The sole purpose of declaring them is to trigger the `lru_cache` side-effect of loading the models.

---

## POST /api/v1/predict

Predict 30-day readmission risk for a single patient.

### Request

| Property     | Value                  |
|--------------|------------------------|
| Method       | `POST`                 |
| Path         | `/api/v1/predict`      |
| Content-Type | `application/json`     |
| Body         | `PatientInput` (JSON)  |
| Auth         | None                   |

The request body is a `PatientInput` Pydantic model with 39 fields. Every field has a default value, so a minimal request body of `{}` is valid. Field names, types, constraints, and defaults are documented in full in [Schemas](schemas.md).

```json
{
  "time_in_hospital": 5,
  "num_medications": 12,
  "number_inpatient": 2,
  "number_emergency": 1,
  "age": "[50-60)",
  "insulin": "Up",
  "metformin": "Steady"
}
```

Fields omitted from the request body take their Pydantic defaults. No field is required.

### Response

On success, the response is a `RiskPredictionResponse` JSON object. The full schema is documented in [Schemas](schemas.md). Key top-level fields:

| Field                           | Type              | Always present | Description                                                  |
|---------------------------------|-------------------|----------------|--------------------------------------------------------------|
| `readmission_probability`       | `float`           | Yes            | Predicted probability of 30-day readmission, in [0, 1]       |
| `risk_tier`                     | `string`          | Yes            | `LOW`, `MODERATE`, or `HIGH`                                 |
| `top_risk_factors`              | `array[SHAPFactor]` | Yes          | Up to 5 features increasing readmission risk                 |
| `top_protective_factors`        | `array[SHAPFactor]` | Yes          | Up to 5 features decreasing readmission risk                 |
| `recommendation`                | `string`          | Yes            | Evidence-based clinical action string                        |
| `estimated_days_to_readmission` | `float \| null`   | No             | Median days to readmission from Cox PH model; `null` if LOW  |
| `clinical_summary`              | `string \| null`  | No             | Groq-generated narrative; `null` if LOW or Groq is offline   |

### Error Handling

The endpoint wraps `run_prediction()` in a `try/except`:

```python
try:
    return run_prediction(patient)
except Exception as exc:
    raise HTTPException(
        status_code=500,
        detail=f"Prediction pipeline error: {type(exc).__name__}: {exc}",
    ) from exc
```

Any unhandled exception from the pipeline is caught here, re-raised as a structured `HTTPException`, and returned to the caller as a JSON `detail` string containing the exception class name and message. A raw Python traceback is never exposed to the client.

### Status Codes

| Code | Condition                                                                 |
|------|---------------------------------------------------------------------------|
| 200  | Prediction completed successfully                                         |
| 422  | Request body failed Pydantic validation (malformed types, out-of-range values) |
| 500  | Unhandled exception raised inside `run_prediction()`                     |

### Example

**Request**

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "time_in_hospital": 7,
    "num_medications": 18,
    "number_inpatient": 3,
    "number_emergency": 2,
    "age": "[70-80)",
    "insulin": "Up",
    "diabetesMed": "Yes"
  }'
```

**Response (200)**

```json
{
  "readmission_probability": 0.7312,
  "risk_tier": "HIGH",
  "top_risk_factors": [
    {"feature": "number_inpatient", "shap_value": 0.4821},
    {"feature": "time_in_hospital", "shap_value": 0.2134}
  ],
  "top_protective_factors": [
    {"feature": "metformin", "shap_value": -0.1053}
  ],
  "recommendation": "Schedule follow-up within 7 days and arrange care coordination.",
  "estimated_days_to_readmission": 11.4,
  "clinical_summary": "This patient presents a HIGH readmission risk of 73%. Prior inpatient utilisation and extended hospitalisation are the primary drivers. Recommend urgent post-discharge follow-up within one week."
}
```

**Response (422 — validation error)**

```json
{
  "detail": [
    {
      "loc": ["body", "time_in_hospital"],
      "msg": "value is not a valid integer",
      "type": "type_error.integer"
    }
  ]
}
```

**Response (500 — pipeline error)**

```json
{
  "detail": "Prediction pipeline error: FileNotFoundError: Model artifact not found at path /models/risk_model.pkl"
}
```

---

## GET /api/v1/health

Verify that model artifacts are loaded and the service is ready to serve predictions.

| Property | Value             |
|----------|-------------------|
| Method   | `GET`             |
| Path     | `/api/v1/health`  |
| Auth     | None              |

### Response

On success, the endpoint unpacks both cached artifact tuples and returns a JSON object with feature counts:

| Field                     | Type      | Description                                              |
|---------------------------|-----------|----------------------------------------------------------|
| `status`                  | `string`  | Always `"ok"` on a 200 response                          |
| `risk_model_features`     | `integer` | Number of features the XGBoost risk classifier expects   |
| `survival_model_features` | `integer` | Number of features the Cox PH survival model expects     |

If model loading raises any exception, the endpoint returns HTTP 500 with a `detail` string following the same `"Model loading error: <ExcType>: <message>"` pattern used by the predict endpoint.

### Status Codes

| Code | Condition                                          |
|------|----------------------------------------------------|
| 200  | Both models loaded and feature counts retrieved    |
| 500  | Model artifacts could not be loaded                |

### Example

**Request**

```bash
curl http://localhost:8000/api/v1/health
```

**Response (200)**

```json
{
  "status": "ok",
  "risk_model_features": 42,
  "survival_model_features": 9
}
```

**Response (500 — artifacts missing)**

```json
{
  "detail": "Model loading error: FileNotFoundError: No such file or directory: '/models/risk_model.pkl'"
}
```

---

## Design Principles

**The router is thin.** It contains zero ML logic, zero business rules, and zero direct model calls. The only ML-touching code in the file is the `Depends()` declarations used for pre-warming, and the call to `run_prediction()`. Every decision about what to compute, in what order, and what to return is made inside `prediction_service.py`.

**No per-request model loading.** Declaring `Depends(get_risk_model)` and `Depends(get_survival_model)` on every endpoint means FastAPI invokes the dependency functions on each request, but the `lru_cache` inside each loader ensures that disk I/O and deserialisation happen exactly once per process lifetime regardless of concurrency.

**Clean 500 responses.** The `try/except` block in `predict` catches every unhandled exception and re-raises it as a structured `HTTPException`. Callers receive a JSON object with a `detail` string containing the exception type and message. A raw Python traceback is never included in the response body.

**Single prefix declaration.** All routing paths are assembled from the `prefix="/api/v1"` on the router and a short suffix on each endpoint decorator. No endpoint path embeds the version prefix directly.

---

## Known Limitations

**No authentication.** The router has no API key validation, JWT verification, or session checks. In production, add authentication at the API gateway or via FastAPI middleware before requests reach this router.

**No rate limiting.** Concurrent predict requests are bounded only by the web server's worker configuration. For production deployments, add rate limiting at the API gateway or using a middleware library such as `slowapi`.

**Health check is not a readiness probe.** The health endpoint verifies that model artifacts can be loaded, but it does not check downstream dependencies such as the Groq API or filesystem write access. For Kubernetes deployments, consider a separate `/readyz` endpoint that performs deeper dependency checks.
