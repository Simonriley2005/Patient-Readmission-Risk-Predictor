# SHAP Explainability — TreeExplainer Wrapper

## Table of Contents

- [Overview](#overview)
- [Why TreeExplainer](#why-treeexplainer)
- [Risk Tier Thresholds](#risk-tier-thresholds)
- [Singleton Loading via lru_cache](#singleton-loading-via-lru_cache)
- [Unseen-Label Handling](#unseen-label-handling)
- [predict_risk() Output Contract](#predict_risk-output-contract)
- [Known Limitations](#known-limitations)

---

## Overview

`care-ai/app/ml/risk_model.py` is the inference layer that sits between raw patient data and the API response. It encodes patient features, runs XGBoost `predict_proba`, computes exact SHAP attributions via `shap.TreeExplainer`, and returns a structured result containing a readmission probability, a risk tier, and ranked feature contributions. All artifacts — model weights, label encoders, feature metadata, and the explainer — are loaded from disk exactly once per process and held in memory for the lifetime of the server.

---

## Why TreeExplainer

SHAP offers several explainer backends. This project uses `shap.TreeExplainer` rather than `shap.KernelExplainer` for four reasons:

### Exactness

TreeExplainer computes **true Shapley values** by exploiting the tree structure of gradient-boosted models. The values it produces are not approximations — they satisfy the full set of Shapley axioms (efficiency, symmetry, dummy, linearity) exactly.

KernelExplainer, by contrast, estimates Shapley values by sampling a background dataset and fitting a weighted linear model. It is model-agnostic precisely because it treats the model as a black box, which means its estimates depend on background sample size and can vary between runs.

### Runtime

TreeExplainer's complexity is **O(T &times; L &times; D)** per sample, where:

| Symbol | Meaning | Value for this model |
|--------|---------|----------------------|
| T | Number of trees | 400 |
| L | Maximum leaves per tree | varies by `max_leaves` |
| D | Maximum tree depth | typically 6 |

In practice this resolves to **single-digit milliseconds per patient record**, making it compatible with synchronous API calls. KernelExplainer on the same model with a representative background dataset of 100 samples runs approximately 100&times; slower — on the order of seconds per call, which would dominate request latency.

### Model-native paths

TreeExplainer traces the **actual decision paths** that the model followed. It does not use a surrogate. Every SHAP value it returns corresponds to a real split in a real tree, which makes the attributions directly auditable against the model structure.

### No background dataset required

KernelExplainer requires a background (reference) dataset at construction time to form the expectation baseline. This introduces a distribution choice that can subtly shift attribution values. TreeExplainer derives its baseline from the model's own leaf statistics — no external dataset needed.

---

## Risk Tier Thresholds

`predict_risk()` maps the XGBoost `predict_proba` output to a categorical tier:

| Probability range | Risk tier |
|-------------------|-----------|
| < 0.30 | `LOW` |
| 0.30 to < 0.55 | `MODERATE` |
| >= 0.55 | `HIGH` |

These thresholds were set during model validation and are hardcoded in `predict_risk()`. Changing them requires a code change, not a configuration update.

---

## Singleton Loading via lru_cache

`_load_artifacts()` is decorated with `@functools.lru_cache(maxsize=1)`:

```python
@functools.lru_cache(maxsize=1)
def _load_artifacts() -> tuple[Any, dict, list[str], shap.TreeExplainer]:
    model     = joblib.load(MODELS_DIR / "xgb_readmission.joblib")
    encoders  = joblib.load(MODELS_DIR / "label_encoders.joblib")
    feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
    explainer = shap.TreeExplainer(model)
    return model, encoders, feature_names, explainer
```

Every call to `_load_artifacts()` after the first returns the cached tuple immediately — no disk I/O, no deserialization, no re-instantiation of the explainer.

### Why this matters

| Concern | Without singleton | With singleton |
|---------|------------------|----------------|
| Disk I/O per request | ~200–400 ms (joblib + SHAP init) | 0 ms |
| Memory footprint under concurrency | One ~50 MB model copy per worker thread | One copy shared across all calls |
| OOM risk under concurrent load | High — each concurrent request loads a fresh copy | Eliminated — load happens once at first request |
| Explainer state consistency | Each request could see a different explainer instance | All requests share the same validated instance |

The tradeoff is that the model cannot be hot-swapped without restarting the process. If you need to reload a new model version, restart the server — do not attempt to invalidate the cache at runtime.

---

## Unseen-Label Handling

Label encoders are fit on the training distribution and do not know about values that appear only at inference time. `_safe_encode()` handles this defensively:

```python
def _safe_encode(value: Any, encoder, col_name: str) -> int:
    str_val = str(value)
    if str_val in encoder.classes_:
        return int(encoder.transform([str_val])[0])
    # Fallback: treat unknown as class 0 (most frequent after fit)
    return 0
```

`LabelEncoder` fits classes in sorted order after the training data is seen. Class index 0 corresponds to the most frequent class after alphabetical sorting — in practice, this is typically the majority category for that feature.

This prevents the inference path from raising a `KeyError` or `ValueError` when a novel label appears in production data (for example, a new hospital code or an unlisted diagnosis category).

The implications of this fallback are discussed in [Known Limitations](#known-limitations).

---

## predict_risk() Output Contract

```python
result = predict_risk(patient_dict)
```

### Input

`patient_dict` — a plain Python `dict` keyed by feature name. Any feature absent from the dict is filled with `"Unknown"` (categoricals) or `0.0` (numerics) by `_build_feature_row()`. Extra keys are ignored.

### Output

```json
{
  "readmission_probability": 0.6123,
  "risk_tier": "HIGH",
  "top_risk_factors": [
    {"feature": "num_prior_admissions", "shap_value": 0.3812},
    {"feature": "discharge_disposition", "shap_value": 0.2140},
    {"feature": "length_of_stay", "shap_value": 0.1903},
    {"feature": "age_group", "shap_value": 0.0871},
    {"feature": "primary_diagnosis", "shap_value": 0.0554}
  ],
  "top_protective_factors": [
    {"feature": "insurance_type", "shap_value": -0.1204},
    {"feature": "num_medications", "shap_value": -0.0873}
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `readmission_probability` | `float` in [0, 1] | Predicted probability of 30-day readmission, rounded to 4 decimal places |
| `risk_tier` | `"LOW"` \| `"MODERATE"` \| `"HIGH"` | Categorical tier derived from probability thresholds |
| `top_risk_factors` | `list[dict]` | Up to 5 features with positive SHAP values, sorted descending by contribution |
| `top_protective_factors` | `list[dict]` | Up to 5 features with negative SHAP values, sorted ascending by contribution |

> Note: either list may contain fewer than 5 entries if fewer than 5 features have contributions in the respective direction.

---

## Known Limitations

### SHAP values are local explanations, not causal claims

SHAP values quantify how much each feature shifted the model's prediction for this specific patient relative to the model's average prediction. A high SHAP value for `num_prior_admissions` means that feature pushed this patient's score upward — it does not mean prior admissions causally increase readmission risk at the population level. Communicating these values to clinicians requires care to avoid implying causation.

### Silent substitution of unknown categoricals may distort explanations

When `_safe_encode()` falls back to class index 0, it substitutes a real class (the index-0 training category) for the novel value. The model and explainer both see this substitute without any indication that the original value was unknown. Consequences:

- The predicted probability may be misleading for patients whose true value was novel.
- The SHAP attribution for the affected feature will reflect the substitute's model behavior, not the patient's actual value.
- There is no warning in the API response that substitution occurred.

If your use case regularly surfaces novel categorical values (for example, newly added facility codes), monitor substitution frequency and consider expanding the training vocabulary rather than relying on the fallback.

### Model cannot be reloaded without a process restart

`lru_cache` holds a reference to the loaded artifacts for the lifetime of the interpreter. Updating model files on disk has no effect on a running server. Deploy a new model by restarting the process or recycling the worker.

### SHAP version compatibility

The code handles both the older SHAP API (where `shap_values` returns a list of arrays, one per class) and the newer API (where it returns a single 2D array for binary classification). If you upgrade the `shap` package, verify that `explainer.shap_values(X)` still returns values aligned to the positive class.
