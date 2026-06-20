# Narrative Generator

**File:** `care-ai/app/ml/narrative_generator.py`

## Table of Contents

- [Overview](#overview)
- [Model Configuration](#model-configuration)
- [Safety Architecture](#safety-architecture)
- [API Reference](#api-reference)
- [Prompt Design](#prompt-design)
- [Graceful Degradation](#graceful-degradation)
- [Rate Limits and Capacity](#rate-limits-and-capacity)
- [Environment Variables](#environment-variables)
- [Known Limitations](#known-limitations)

---

## Overview

The narrative generator produces a short plain-language clinical summary for MODERATE and HIGH risk patients. It passes already-computed prediction outputs — probability, risk tier, SHAP factor names and values, and recommendation text — to a hosted LLM via the Groq API and receives a 3-sentence prose summary in return.

The summary is intended as a handoff note aid, not a clinical decision. The LLM never sees raw patient data and is explicitly instructed not to make diagnoses or recommend medications.

LOW risk patients receive no narrative. This is an intentional design choice that conserves free-tier quota for cases where a prose summary adds meaningful value.

---

## Model Configuration

| Parameter | Value |
|---|---|
| Provider | Groq (free tier) |
| Model | `llama-3.3-70b-versatile` |
| Temperature | `0.3` |
| Max tokens | `300` |
| Output length | 3 sentences (enforced by prompt instruction) |

Temperature is set low (0.3) to minimize variation across repeated calls on equivalent inputs and reduce the likelihood of the model introducing language that overstates certainty or invents detail.

---

## Safety Architecture

The narrative generator is built around five safety constraints:

**1. LLM sees only derived numbers, never raw patient data.**
The prompt is assembled from the already-computed outputs of the risk classifier, SHAP explainer, survival model, and recommendation engine. No demographics, diagnoses, lab values, or identifiers are passed to the Groq API.

**2. The prompt explicitly prohibits clinical overreach.**
The system instruction in the prompt states:

> Do not invent information. Do not mention the patient by name. Do not make diagnoses. Do not recommend specific medications.

**3. All exceptions are caught and swallowed.**
`generate_narrative()` wraps the entire Groq call in a broad `except Exception` block. API errors, HTTP 429 rate limit responses, network failures, and even `ImportError` (if the `groq` package is not installed) are all caught. The function returns the `_FALLBACK` string in every failure case.

**4. A narrative failure never breaks the prediction response.**
The calling code receives either a narrative string or the fallback string — it never receives an exception. The core prediction payload (probability, risk tier, SHAP features, recommendation) is constructed independently and is not blocked by narrative generation.

**5. Called only for MODERATE and HIGH risk tiers.**
LOW risk predictions skip `generate_narrative()` entirely. This reduces quota consumption and limits LLM exposure to the cases where a prose summary has the most clinical utility.

---

## API Reference

### `generate_narrative()`

```python
def generate_narrative(
    probability: float,
    risk_tier: str,
    top_risk_factors: list[dict],
    top_protective_factors: list[dict],
    recommendation: str,
    estimated_days: float | None = None,
) -> str:
```

Returns a 3-sentence clinical narrative string, or the `_FALLBACK` constant on any failure. Never raises.

**Parameters**

| Name | Type | Required | Description |
|---|---|---|---|
| `probability` | `float` | Yes | Readmission probability in [0, 1], e.g. `0.74` |
| `risk_tier` | `str` | Yes | One of `"LOW"`, `"MODERATE"`, `"HIGH"` |
| `top_risk_factors` | `list[dict]` | Yes | SHAP-derived risk-increasing features. Each dict must contain `"feature"` (str) and `"shap_value"` (float, positive) |
| `top_protective_factors` | `list[dict]` | Yes | SHAP-derived protective features. Each dict must contain `"feature"` (str) and `"shap_value"` (float, negative). Pass an empty list if none |
| `recommendation` | `str` | Yes | Plain-text recommendation string from the recommendation engine |
| `estimated_days` | `float \| None` | No | Median days-to-readmission from the survival model. Pass `None` if not computed for this tier |

**Return value**

A non-empty string. Either the LLM-generated narrative or the fallback message:

```
Clinical summary unavailable (narrative service offline or rate-limited).
Please refer to the structured risk factors and recommendation above.
```

**Example call**

```python
from app.ml.narrative_generator import generate_narrative

narrative = generate_narrative(
    probability=0.74,
    risk_tier="HIGH",
    top_risk_factors=[
        {"feature": "prior_admissions_12m", "shap_value": 0.3821},
        {"feature": "length_of_stay", "shap_value": 0.2104},
    ],
    top_protective_factors=[
        {"feature": "discharge_disposition_home", "shap_value": -0.1532},
    ],
    recommendation="Arrange 48-hour post-discharge follow-up call and review medication reconciliation.",
    estimated_days=11.3,
)
```

**Example output**

```
This patient presents with a high readmission probability of 74%, driven primarily
by a history of multiple prior admissions within the past year and an extended
length of stay during the current encounter. A protective factor of home discharge
disposition was noted. Close post-discharge follow-up within 48 hours is recommended,
along with thorough medication reconciliation prior to discharge.
```

---

### `_build_prompt()` (internal)

```python
def _build_prompt(
    probability: float,
    risk_tier: str,
    top_risk_factors: list[dict],
    top_protective_factors: list[dict],
    recommendation: str,
    estimated_days: float | None,
) -> str:
```

Assembles the user-turn prompt string. Not part of the public interface; documented here for auditability.

The prompt uses a `--- STRUCTURED DATA --- / --- END DATA ---` delimiter block to clearly separate factual inputs from the instruction preamble. SHAP values are formatted as signed floats to 4 decimal places (`+0.3821`, `-0.1532`).

---

## Prompt Design

The full prompt structure passed to the model on every call:

```
You are a clinical documentation assistant. Your job is to write a concise,
professional clinical summary based ONLY on the structured data provided below.
Do not invent information. Do not mention the patient by name. Do not make diagnoses.
Do not recommend specific medications. Write in plain clinical language suitable for
a handoff note. Maximum 3 sentences.

--- STRUCTURED DATA ---
Readmission probability: {probability}
Risk tier: {risk_tier}
Estimated days to readmission (median): {estimated_days}

Top risk-increasing factors:
  - {feature} (impact: {shap_value})
  ...

Top protective factors:
  - {feature} (impact: {shap_value})
  ...

Recommended action:
{recommendation}
--- END DATA ---

Write the 3-sentence clinical summary now:
```

If `estimated_days` is `None`, the line reads:

```
Time-to-readmission estimate: not computed for this risk tier
```

If no protective factors are identified, that section renders as:

```
Top protective factors:
  - None identified
```

---

## Graceful Degradation

The following conditions all produce the fallback string without raising an exception:

| Condition | Handling |
|---|---|
| `GROQ_API_KEY` not set in environment | Early return before any import or network call |
| `groq` package not installed | `ImportError` caught by `except Exception` |
| Groq API returns HTTP 429 (rate limit) | Caught by `except Exception` |
| Groq API returns any other HTTP error | Caught by `except Exception` |
| Network timeout or DNS failure | Caught by `except Exception` |
| Model returns an empty string | Explicit check; returns `_FALLBACK` |
| Any other unexpected exception | Caught by `except Exception` |

The `groq` package is imported lazily inside the `try` block. This means the module loads successfully and all non-narrative functionality remains available even if `groq` is not present in the environment.

---

## Rate Limits and Capacity

Groq free-tier constraints assumed at time of writing:

| Limit | Value |
|---|---|
| Requests per day | ~14,400 |
| Tokens per minute | 6,000 |
| Max tokens per call | 300 (configured) |

At 300 max tokens per call, the token-per-minute ceiling allows approximately **1,200 calls per hour** before the rate limit is reached. Under load exceeding this threshold, calls will fail silently and return the fallback string.

Because `generate_narrative()` is only called for MODERATE and HIGH risk patients, the effective daily call volume depends on case mix. In a deployment where fewer than 30% of predictions are MODERATE or HIGH, the 14,400 request-per-day limit is unlikely to be the binding constraint in typical usage.

> **Note:** These limits reflect the Groq free tier as of the time this system was designed and may change. Monitor fallback rates in production logs to detect quota exhaustion.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes (for live narratives) | API key for the Groq service. If absent, `generate_narrative()` returns the fallback string immediately without attempting a call. Obtain from [console.groq.com](https://console.groq.com). |

The key is read via `os.environ.get("GROQ_API_KEY", "")` on each call. There is no module-level caching of the key value.

---

## Known Limitations

**Rate limit causes silent fallback under moderate load.**
The Groq free tier token-rate ceiling will be exceeded during bursts. Affected calls return the fallback string with no error surfaced to the caller. Monitor the proportion of responses containing the fallback message to detect sustained quota exhaustion.

**LLM output is not clinically validated.**
The narrative is a prose restatement of deterministic, model-computed numbers. It has not been reviewed or validated against clinical standards. It must not be used as a substitute for clinical judgment or presented as a clinical recommendation.

**Third-party model dependency.**
`llama-3.3-70b-versatile` is hosted and operated by a third party (Groq / Meta). Its availability, behavior, and output are outside the control of this codebase. Any model update or deprecation on the provider side may alter output characteristics without notice.

**3-sentence cap may truncate complex cases.**
The prompt instructs the model to write a maximum of 3 sentences. For patients with many contributing risk factors, the narrative will not capture all of them. The structured SHAP output in the main prediction response is the authoritative source for factor detail.

**No retry logic.**
Failed calls are not retried. A single 429 or transient network error immediately returns the fallback. This is intentional — retrying inside the prediction request path would introduce latency.
