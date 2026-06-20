# Recommendation Engine

## Table of Contents

- [Overview](#overview)
- [Why a Rules Layer, Not a Trained Model](#why-a-rules-layer-not-a-trained-model)
- [Why Not Another LLM Call](#why-not-another-llm-call)
- [Fallback Guarantee](#fallback-guarantee)
- [Covered Clinical Features](#covered-clinical-features)
- [Known Limitations](#known-limitations)

---

## Overview

`get_recommendation` is a deterministic lookup function that maps the top SHAP feature
from the risk classifier to a short, actionable clinical recommendation string. It reads
from a static dictionary (`_RULES`) keyed by feature name and returns a fallback
structured-discharge checklist for any feature not in the table. The function never
calls a model, never calls an external API, and is guaranteed never to raise a
`KeyError`.

**Module:** `care-ai/app/services/recommendation.py`
**Public interface:**

```python
def get_recommendation(top_shap_feature: str) -> str:
    ...
```

| Parameter | Type | Required | Description |
|---|---|---|---|
| `top_shap_feature` | `str` | Yes | The name of the feature with the highest absolute SHAP value for a given patient prediction |

**Returns:** A non-empty `str` containing a clinical recommendation. Never raises an
exception.

---

## Why a Rules Layer, Not a Trained Model

A supervised model requires a labeled dataset of `(feature, correct_recommendation)`
pairs. No such dataset exists for this problem — there is no ground truth for what
the "correct" clinical recommendation is for a given SHAP driver. Training a classifier
on proxy labels would amount to fitting noise, and the resulting model would carry an
illusion of learned precision.

The SHAP feature is already computed and trusted by the time it reaches this function.
Given a reliable input signal, a rule lookup is strictly preferable to a trained model
for three reasons:

1. **Determinism.** The same top feature always produces the same recommendation.
   There is no sampling variance, temperature, or random seed to reason about.
2. **Auditability.** Every rule is a plain English string in a Python dictionary.
   A clinician, auditor, or regulator can read, annotate, and sign off on the entire
   rule table in minutes.
3. **No retraining cycle.** When clinical guidelines change, the affected rule string
   is updated directly. There is no dataset to collect, no model to retrain, and no
   evaluation benchmark to rerun.

---

## Why Not Another LLM Call

The narrative generation layer already calls Groq to produce free-text prose for the
patient report. Adding a second LLM call to generate the recommendation would introduce
non-determinism into a high-stakes clinical decision: the same SHAP feature could yield
different recommendations across calls depending on model version, prompt sensitivity,
or sampling parameters.

The rule table is the single source of truth for recommendations. It is version-controlled
alongside the code, so every recommendation change is traceable via git history. An LLM
response is not version-controlled and cannot be audited after the fact.

---

## Fallback Guarantee

If `top_shap_feature` is not present in `_RULES`, the function returns
`_DEFAULT_RECOMMENDATION` — a structured transition-of-care checklist that is clinically
appropriate for any patient being discharged:

```
Ensure a structured transition-of-care plan before discharge: provide written
discharge instructions in plain language, confirm medication list accuracy,
schedule a follow-up appointment within 7 days, and give the patient a direct
contact number for post-discharge questions.
```

This guarantee is enforced by the implementation itself:

```python
return _RULES.get(top_shap_feature, _DEFAULT_RECOMMENDATION)
```

`dict.get()` with a default argument is atomic — `KeyError` is impossible by
construction, regardless of what string is passed in. There is no `try/except` block to
maintain and no sentinel value to check.

---

## Covered Clinical Features

The lookup table covers the following 19 unique feature keys. Note that `num_lab_procedures`
appears twice in the source file; Python silently uses the second definition, so the
effective rule count is 19, not 20. The duplicate should be resolved in a future update.

| Feature key | Clinical domain |
|---|---|
| `discharge_disposition_id` | Discharge planning and transition of care |
| `number_diagnoses` | Comorbidity burden |
| `num_medications` | Medication complexity and polypharmacy |
| `time_in_hospital` | Inpatient length of stay |
| `num_lab_procedures` | Diagnostic workup volume (duplicate key — effective rule is the second definition) |
| `insulin` | Insulin management and diabetes education |
| `diabetesMed` | Diabetes medication regimen changes |
| `age` | Age-related frailty and social support |
| `admission_source_id` | Acute or emergency presentation context |
| `admission_type_id` | Emergency or urgent admission type |
| `race` | Social determinants of health and health equity |
| `A1Cresult` | Glycemic control (HbA1c) |
| `diag_1` | Primary diagnosis |
| `diag_2` | Secondary diagnosis |
| `diag_3` | Tertiary diagnosis |
| `number_inpatient` | Prior inpatient utilization |
| `number_emergency` | Prior emergency department utilization |
| `number_outpatient` | Outpatient care engagement pattern |
| `change` | In-hospital medication changes |
| `max_glu_serum` | Serum glucose level |

> **Note on `num_lab_procedures` duplicate:** The source dictionary defines this key
> twice (lines 38 and 69 of `recommendation.py`). Python dictionaries preserve only
> the last assignment, so the first rule (confirming critical lab findings and arranging
> repeat labs) is silently discarded. The effective rule is the second definition (reviewing
> all results before discharge and communicating outstanding results to the follow-up
> provider). The duplicate key should be removed to make the intent explicit.

---

## Known Limitations

### Rules are not clinically certified

The rules in `_RULES` were written by the engineering team based on general clinical
knowledge. They have not been reviewed, validated, or signed off by licensed clinicians
or a clinical governance body. **These rules must be reviewed by a qualified clinical
team and formally approved before the system is used in any production or patient-facing
context.**

### Top SHAP feature is a proxy, not a clinical priority ranking

`get_recommendation` receives the feature with the highest absolute SHAP value for a
single prediction. SHAP importance reflects the model's learned statistical association
between a feature value and the predicted readmission probability — it is not a direct
measure of clinical priority.

Consequences to be aware of:

- A feature may rank first in SHAP importance for reasons specific to the training
  distribution that do not generalise to the patient in front of a clinician.
- Two patients with the same top SHAP feature may have very different clinical pictures.
  The recommendation is keyed only by feature name, not by feature value or patient
  context.
- A clinician's assessment of what the most pressing intervention is for a given patient
  may legitimately differ from the recommendation surfaced here. The output of this
  function should be treated as a decision-support prompt, not a clinical directive.
