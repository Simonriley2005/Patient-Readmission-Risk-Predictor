"""
Pydantic request/response schemas for the CARE-AI prediction API.
PatientInput field names match the UCI dataset's raw column names exactly.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    """Raw patient features matching UCI Diabetes 130-US Hospitals column names."""

    race: str = Field(default="Unknown", description="Patient race")
    gender: str = Field(default="Unknown", description="Patient gender")
    age: str = Field(default="[50-60)", description="Age bracket, e.g. '[50-60)'")
    admission_type_id: int = Field(default=1, description="Admission type code (1-8)")
    discharge_disposition_id: int = Field(default=1, description="Discharge disposition code")
    admission_source_id: int = Field(default=7, description="Admission source code")
    time_in_hospital: int = Field(default=3, description="Days spent in hospital")
    num_lab_procedures: int = Field(default=40, description="Number of lab procedures")
    num_procedures: int = Field(default=1, description="Number of non-lab procedures")
    num_medications: int = Field(default=15, description="Number of distinct medications")
    number_outpatient: int = Field(default=0, description="Outpatient visits in prior year")
    number_emergency: int = Field(default=0, description="Emergency visits in prior year")
    number_inpatient: int = Field(default=0, description="Inpatient visits in prior year")
    diag_1: str = Field(default="250.02", description="Primary diagnosis ICD-9 code")
    diag_2: str = Field(default="250", description="Secondary diagnosis ICD-9 code")
    diag_3: str = Field(default="250", description="Tertiary diagnosis ICD-9 code")
    number_diagnoses: int = Field(default=9, description="Number of diagnoses entered")
    max_glu_serum: str = Field(default="None", description="Max glucose serum result")
    A1Cresult: str = Field(default="None", description="HbA1c test result")
    metformin: str = Field(default="No", description="Metformin medication change")
    repaglinide: str = Field(default="No")
    nateglinide: str = Field(default="No")
    chlorpropamide: str = Field(default="No")
    glimepiride: str = Field(default="No")
    acetohexamide: str = Field(default="No")
    glipizide: str = Field(default="No")
    glyburide: str = Field(default="No")
    tolbutamide: str = Field(default="No")
    pioglitazone: str = Field(default="No")
    rosiglitazone: str = Field(default="No")
    acarbose: str = Field(default="No")
    miglitol: str = Field(default="No")
    troglitazone: str = Field(default="No")
    tolazamide: str = Field(default="No")
    insulin: str = Field(default="No", description="Insulin medication change")
    glyburide_metformin: str = Field(
        default="No", alias="glyburide-metformin"
    )
    glipizide_metformin: str = Field(
        default="No", alias="glipizide-metformin"
    )
    glimepiride_pioglitazone: str = Field(
        default="No", alias="glimepiride-pioglitazone"
    )
    metformin_rosiglitazone: str = Field(
        default="No", alias="metformin-rosiglitazone"
    )
    metformin_pioglitazone: str = Field(
        default="No", alias="metformin-pioglitazone"
    )
    change: str = Field(default="No", description="Was medication changed?")
    diabetesMed: str = Field(default="Yes", description="Any diabetes medication prescribed?")

    model_config = {"populate_by_name": True}

    def to_flat_dict(self) -> dict:
        """Return a dict using original hyphenated column names for model input."""
        d = self.model_dump(by_alias=True)
        # Rename underscore aliases back to hyphenated names used in training
        renames = {
            "glyburide_metformin": "glyburide-metformin",
            "glipizide_metformin": "glipizide-metformin",
            "glimepiride_pioglitazone": "glimepiride-pioglitazone",
            "metformin_rosiglitazone": "metformin-rosiglitazone",
            "metformin_pioglitazone": "metformin-pioglitazone",
        }
        for old, new in renames.items():
            if old in d:
                d[new] = d.pop(old)
        return d


class SHAPFactor(BaseModel):
    feature: str
    shap_value: float


class SurvivalPoint(BaseModel):
    time: int
    survival_probability: float
    cumulative_incidence: float


class RiskPredictionResponse(BaseModel):
    readmission_probability: float = Field(
        description="Predicted probability of 30-day readmission [0, 1]"
    )
    risk_tier: str = Field(
        description="Risk classification: LOW | MODERATE | HIGH"
    )
    top_risk_factors: list[SHAPFactor] = Field(
        description="Top 5 features increasing readmission risk (positive SHAP)"
    )
    top_protective_factors: list[SHAPFactor] = Field(
        description="Top 5 features decreasing readmission risk (negative SHAP)"
    )
    recommendation: str = Field(
        description="Evidence-based clinical action recommendation"
    )
    estimated_days_to_readmission: Optional[float] = Field(
        default=None,
        description="Median estimated days to readmission from Cox PH model (MODERATE/HIGH only)"
    )
    survival_curve: Optional[list[SurvivalPoint]] = Field(
        default=None,
        description="Daily survival and cumulative incidence series (MODERATE/HIGH only)"
    )
    peak_hazard_day: Optional[int] = Field(
        default=None,
        description="Day with highest instantaneous readmission hazard"
    )
    clinical_summary: Optional[str] = Field(
        default=None,
        description="Plain-language clinical narrative from LLM (MODERATE/HIGH only)"
    )
