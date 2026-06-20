# Schemas

Pydantic request and response contracts for the CARE-AI prediction API.
Source: `care-ai/app/schemas/patient.py`

## Table of Contents

- [PatientInput](#patientinput)
  - [Demographic Fields](#demographic-fields)
  - [Admission Metadata](#admission-metadata)
  - [In-Hospital Utilization](#in-hospital-utilization)
  - [Prior Utilization](#prior-utilization)
  - [Diagnoses](#diagnoses)
  - [Lab Results](#lab-results)
  - [Medication Fields](#medication-fields)
  - [Treatment Change](#treatment-change)
  - [Alias Handling for Hyphenated Fields](#alias-handling-for-hyphenated-fields)
- [SHAPFactor](#shapfactor)
- [RiskPredictionResponse](#riskpredictionresponse)
- [Full Example](#full-example)
- [Known Limitations](#known-limitations)

---

## PatientInput

Request body for `POST /predict`. Field names match the UCI Diabetes 130-US Hospitals dataset raw column names exactly. All 39 fields carry defaults, so partial requests are accepted — but omitting fields that the model was trained on will reduce prediction accuracy.

### Demographic Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `race` | `str` | `"Unknown"` | Patient race. Common values: `Caucasian`, `AfricanAmerican`, `Hispanic`, `Asian`, `Other`, `Unknown` |
| `gender` | `str` | `"Unknown"` | Patient gender: `Male`, `Female`, or `Unknown` |
| `age` | `str` | `"[50-60)"` | Age bracket in 10-year intervals, e.g. `[70-80)` |

### Admission Metadata

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `admission_type_id` | `int` | `1` | Admission type code (1–8). 1 = Emergency, 2 = Urgent, 3 = Elective |
| `discharge_disposition_id` | `int` | `1` | Discharge disposition code. 1 = Discharged to home, 3 = SNF, 11 = Expired |
| `admission_source_id` | `int` | `7` | Admission source code. 7 = Emergency room, 1 = Physician referral |

### In-Hospital Utilization

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `time_in_hospital` | `int` | `3` | Number of days spent in hospital (1–14) |
| `num_lab_procedures` | `int` | `40` | Number of lab tests performed |
| `num_procedures` | `int` | `1` | Number of non-lab procedures performed |
| `num_medications` | `int` | `15` | Number of distinct medications administered |

### Prior Utilization

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `number_outpatient` | `int` | `0` | Outpatient visits in the year before admission |
| `number_emergency` | `int` | `0` | Emergency visits in the year before admission |
| `number_inpatient` | `int` | `0` | Inpatient visits in the year before admission |

### Diagnoses

ICD-9 codes are passed as strings to preserve codes with decimal precision (e.g. `"250.02"`).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `diag_1` | `str` | `"250.02"` | Primary diagnosis ICD-9 code |
| `diag_2` | `str` | `"250"` | Secondary diagnosis ICD-9 code |
| `diag_3` | `str` | `"250"` | Tertiary diagnosis ICD-9 code |
| `number_diagnoses` | `int` | `9` | Total number of diagnoses entered for the encounter |

### Lab Results

| Field | Type | Default | Allowed Values | Description |
|-------|------|---------|----------------|-------------|
| `max_glu_serum` | `str` | `"None"` | `"None"`, `"Norm"`, `">200"`, `">300"` | Maximum glucose serum result during stay |
| `A1Cresult` | `str` | `"None"` | `"None"`, `"Norm"`, `">7"`, `">8"` | HbA1c test result |

### Medication Fields

All 16 medication fields are strings representing whether the drug was prescribed and, if so, whether the dose was changed during the encounter.

Allowed values: `"No"` (not prescribed), `"Steady"` (prescribed, no dose change), `"Up"` (dose increased), `"Down"` (dose decreased).

| Field | JSON key | Default |
|-------|----------|---------|
| `metformin` | `metformin` | `"No"` |
| `repaglinide` | `repaglinide` | `"No"` |
| `nateglinide` | `nateglinide` | `"No"` |
| `chlorpropamide` | `chlorpropamide` | `"No"` |
| `glimepiride` | `glimepiride` | `"No"` |
| `acetohexamide` | `acetohexamide` | `"No"` |
| `glipizide` | `glipizide` | `"No"` |
| `glyburide` | `glyburide` | `"No"` |
| `tolbutamide` | `tolbutamide` | `"No"` |
| `pioglitazone` | `pioglitazone` | `"No"` |
| `rosiglitazone` | `rosiglitazone` | `"No"` |
| `acarbose` | `acarbose` | `"No"` |
| `miglitol` | `miglitol` | `"No"` |
| `troglitazone` | `troglitazone` | `"No"` |
| `tolazamide` | `tolazamide` | `"No"` |
| `insulin` | `insulin` | `"No"` |
| `glyburide_metformin` | `glyburide-metformin` | `"No"` |
| `glipizide_metformin` | `glipizide-metformin` | `"No"` |
| `glimepiride_pioglitazone` | `glimepiride-pioglitazone` | `"No"` |
| `metformin_rosiglitazone` | `metformin-rosiglitazone` | `"No"` |
| `metformin_pioglitazone` | `metformin-pioglitazone` | `"No"` |

### Treatment Change

| Field | Type | Default | Allowed Values | Description |
|-------|------|---------|----------------|-------------|
| `change` | `str` | `"No"` | `"No"`, `"Ch"` | Whether any diabetes medication was changed during the encounter |
| `diabetesMed` | `str` | `"Yes"` | `"No"`, `"Yes"` | Whether any diabetes medication was prescribed |

### Alias Handling for Hyphenated Fields

The UCI dataset uses hyphenated column names (`glyburide-metformin`, etc.) that are not valid Python identifiers. The schema resolves this with Pydantic field aliases:

- The **JSON request** uses the original hyphenated names (e.g. `"glyburide-metformin"`).
- Pydantic stores the value under the underscore attribute name (e.g. `glyburide_metformin`).
- Before the dict is passed to the model, `to_flat_dict()` renames the keys back to their hyphenated forms so they match the feature names the XGBoost model was trained on.

```python
# to_flat_dict() is called by the prediction endpoint before inference
flat = patient_input.to_flat_dict()
# flat["glyburide-metformin"] == "No"  ✓
```

`model_config = {"populate_by_name": True}` allows the schema to accept both the alias (`"glyburide-metformin"`) and the Python attribute name (`"glyburide_metformin"`) in incoming JSON.

---

## SHAPFactor

An intermediate schema embedded in `RiskPredictionResponse`. Represents a single feature's SHAP contribution to the readmission prediction.

| Field | Type | Description |
|-------|------|-------------|
| `feature` | `str` | Feature name as used by the trained XGBoost model |
| `shap_value` | `float` | SHAP value for this feature. Positive values increase predicted risk; negative values decrease it |

---

## RiskPredictionResponse

Response body returned by `POST /predict`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `readmission_probability` | `float` | Yes | Predicted probability of 30-day readmission, in the range `[0, 1]` |
| `risk_tier` | `str` | Yes | Risk classification: `LOW`, `MODERATE`, or `HIGH` |
| `top_risk_factors` | `list[SHAPFactor]` | Yes | Up to 5 features with the highest positive SHAP values, ordered descending |
| `top_protective_factors` | `list[SHAPFactor]` | Yes | Up to 5 features with the most negative SHAP values, ordered ascending |
| `recommendation` | `str` | Yes | Evidence-based clinical action recommendation string from the rule engine |
| `estimated_days_to_readmission` | `float \| null` | No | Median days to readmission estimated by the Cox PH survival model. `null` for `LOW` risk |
| `clinical_summary` | `str \| null` | No | Plain-language narrative generated by the Groq LLM. `null` for `LOW` risk |

> **Note:** `estimated_days_to_readmission` and `clinical_summary` are only populated for `MODERATE` and `HIGH` risk tiers. For `LOW` risk patients both fields are returned as `null`.

---

## Full Example

### Request

```json
{
  "race": "Caucasian",
  "gender": "Female",
  "age": "[70-80)",
  "admission_type_id": 1,
  "discharge_disposition_id": 3,
  "admission_source_id": 7,
  "time_in_hospital": 8,
  "num_lab_procedures": 52,
  "num_procedures": 2,
  "num_medications": 21,
  "number_outpatient": 0,
  "number_emergency": 1,
  "number_inpatient": 2,
  "diag_1": "250.02",
  "diag_2": "428",
  "diag_3": "276",
  "number_diagnoses": 9,
  "max_glu_serum": "None",
  "A1Cresult": ">7",
  "metformin": "No",
  "repaglinide": "No",
  "nateglinide": "No",
  "chlorpropamide": "No",
  "glimepiride": "No",
  "acetohexamide": "No",
  "glipizide": "No",
  "glyburide": "No",
  "tolbutamide": "No",
  "pioglitazone": "No",
  "rosiglitazone": "No",
  "acarbose": "No",
  "miglitol": "No",
  "troglitazone": "No",
  "tolazamide": "No",
  "insulin": "Up",
  "glyburide-metformin": "No",
  "glipizide-metformin": "No",
  "glimepiride-pioglitazone": "No",
  "metformin-rosiglitazone": "No",
  "metformin-pioglitazone": "No",
  "change": "Ch",
  "diabetesMed": "Yes"
}
```

Reading the key clinical signals in this request:

- `discharge_disposition_id: 3` — discharge to a skilled nursing facility, a strong readmission predictor
- `number_inpatient: 2` — two prior inpatient visits in the preceding year
- `number_emergency: 1` — one prior ED visit
- `time_in_hospital: 8` — extended stay
- `insulin: "Up"` with `change: "Ch"` — insulin dose was increased during this encounter
- `diag_1: "250.02"` — Type 2 diabetes with hyperosmolarity (uncontrolled), `diag_2: "428"` — heart failure

### Response

```json
{
  "readmission_probability": 0.6312,
  "risk_tier": "HIGH",
  "top_risk_factors": [
    {"feature": "discharge_disposition_id", "shap_value": 0.4821},
    {"feature": "number_diagnoses", "shap_value": 0.2103},
    {"feature": "number_inpatient", "shap_value": 0.1876},
    {"feature": "time_in_hospital", "shap_value": 0.1534},
    {"feature": "num_medications", "shap_value": 0.0982}
  ],
  "top_protective_factors": [
    {"feature": "age", "shap_value": -0.0431},
    {"feature": "num_lab_procedures", "shap_value": -0.0312}
  ],
  "recommendation": "Review discharge disposition carefully. Patients discharged to skilled nursing facilities or with incomplete transition plans have elevated readmission risk. Ensure a structured discharge checklist and a 48-hour post-discharge phone follow-up.",
  "estimated_days_to_readmission": 15.0,
  "clinical_summary": "This HIGH-risk patient presents with a 63.1% predicted probability of 30-day readmission, driven primarily by discharge disposition and high comorbidity burden. Prior inpatient utilization and extended hospital stay further compound the risk. Immediate care management enrolment and a 48-hour post-discharge follow-up call are recommended."
}
```

---

## Known Limitations

**Hyphenated field aliases must be sent correctly.** The five combination-drug fields (`glyburide-metformin`, `glipizide-metformin`, `glimepiride-pioglitazone`, `metformin-rosiglitazone`, `metformin-pioglitazone`) must be sent with their hyphenated names in the JSON body. Sending them with underscores is also accepted due to `populate_by_name = True`, but the hyphenated form is the canonical alias and should be preferred for clarity.

**All fields are optional with defaults.** The schema will accept a request body with any subset of fields and silently substitute defaults for the rest. There is no validation warning when fields are missing. Callers that omit features the model considers important (e.g. `number_inpatient`, `discharge_disposition_id`) will receive a prediction based on population-average defaults, which may not reflect the actual patient's risk.
