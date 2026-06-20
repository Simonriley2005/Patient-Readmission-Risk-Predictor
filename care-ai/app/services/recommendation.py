"""
Deterministic rule-based recommendation engine.
Keyed by the top SHAP feature name — no model, no external call.
Must never KeyError regardless of input.
"""

from __future__ import annotations

# Lookup table: top SHAP feature -> clinical recommendation string.
# Rules are written by clinical knowledge, not learned from data.
# There is no labeled "correct recommendation" dataset to train on,
# so a trained classifier here would be fitting noise.
_RULES: dict[str, str] = {
    "discharge_disposition_id": (
        "Review discharge disposition carefully. Patients discharged to skilled nursing "
        "facilities or with incomplete transition plans have elevated readmission risk. "
        "Ensure a structured discharge checklist and a 48-hour post-discharge phone follow-up."
    ),
    "number_diagnoses": (
        "High comorbidity burden detected. Schedule a multidisciplinary care conference "
        "within 24 hours of discharge. Prioritize medication reconciliation across all "
        "active diagnoses and arrange outpatient follow-up within 7 days."
    ),
    "num_medications": (
        "Complex medication regimen identified. Conduct a pharmacist-led medication "
        "reconciliation before discharge. Provide simplified pill schedules and confirm "
        "patient understanding via teach-back. Flag for post-discharge pharmacy check-in."
    ),
    "time_in_hospital": (
        "Extended inpatient stay indicates clinical complexity. Coordinate with case "
        "management for a robust post-acute care plan. Ensure all pending results are "
        "communicated to the outpatient provider before discharge."
    ),
    "num_lab_procedures": (
        "Extensive diagnostic workup during admission. Confirm all critical lab findings "
        "have been addressed and communicated. Arrange repeat labs at the follow-up visit "
        "and flag any pending culture or pathology results."
    ),
    "insulin": (
        "Insulin use is a significant factor. Review insulin regimen for appropriateness "
        "at discharge dose. Provide diabetes education and ensure patient can self-administer "
        "correctly. Schedule endocrinology or diabetes educator follow-up within 2 weeks."
    ),
    "diabetesMed": (
        "Diabetes medication regimen change noted. Confirm the discharge medication matches "
        "the intended outpatient regimen. Educate patient on any new medications and schedule "
        "primary care follow-up within 7 days to monitor glycemic control."
    ),
    "age": (
        "Advanced age is associated with higher readmission risk. Conduct a frailty "
        "screening before discharge. Consider home health services, fall prevention "
        "assessment, and a caregiver involvement plan."
    ),
    "admission_source_id": (
        "Admission source suggests acute or emergency presentation. Identify and address "
        "the underlying precipitant to prevent recurrence. Ensure the patient has a "
        "clear point of contact for post-discharge concerns."
    ),
    "admission_type_id": (
        "Emergency or urgent admission type increases recurrence risk. Optimize chronic "
        "disease management before discharge and ensure an urgent care or ED follow-up "
        "pathway is in place if symptoms recur."
    ),
    "race": (
        "Ensure culturally appropriate patient education materials are provided. "
        "Address any social determinants of health including access to medications, "
        "transportation to follow-up, and language barriers."
    ),
    "A1Cresult": (
        "HbA1c result is a key driver. If A1C is elevated, intensify outpatient diabetes "
        "management. Schedule diabetes education and endocrinology referral if A1C > 9%."
    ),
    "diag_1": (
        "Primary diagnosis is the leading risk factor. Ensure diagnosis-specific discharge "
        "instructions are provided and that the outpatient provider has the complete "
        "inpatient summary within 24 hours of discharge."
    ),
    "diag_2": (
        "Secondary diagnosis contributing to risk. Address comorbidity management in the "
        "discharge plan and ensure medications for both primary and secondary conditions "
        "are reconciled and accessible."
    ),
    "diag_3": (
        "Tertiary diagnosis flagged. Review for interactions between all active conditions. "
        "Provide patient with a unified condition summary and single point of contact "
        "for post-discharge questions."
    ),
    "number_inpatient": (
        "Prior inpatient visits are a strong readmission predictor. Enroll patient in a "
        "high-risk care management programme. Schedule a care coordinator check-in call "
        "within 48 hours of discharge."
    ),
    "number_emergency": (
        "Recent emergency visits indicate unmet care needs. Review barriers to outpatient "
        "access and connect patient with a primary care provider before discharge. "
        "Provide a low-barrier urgent care contact."
    ),
    "number_outpatient": (
        "Pattern of outpatient engagement can inform care continuity. Reinforce the "
        "importance of keeping scheduled outpatient appointments and confirm the next "
        "appointment is booked before discharge."
    ),
    "change": (
        "Medication change during admission increases transitional risk. Conduct a "
        "pharmacist review of all medication changes. Provide written documentation of "
        "what changed, why, and what to monitor."
    ),
    "max_glu_serum": (
        "Glucose serum level is a significant factor. Optimise glycaemic management "
        "before discharge. If glucose remains uncontrolled, delay discharge until "
        "stable and arrange endocrine follow-up within one week."
    ),
}

_DEFAULT_RECOMMENDATION = (
    "Ensure a structured transition-of-care plan before discharge: provide written "
    "discharge instructions in plain language, confirm medication list accuracy, "
    "schedule a follow-up appointment within 7 days, and give the patient a direct "
    "contact number for post-discharge questions."
)


def get_recommendation(top_shap_feature: str) -> str:
    """
    Return a clinical recommendation string keyed by the top SHAP feature.

    Falls back to a generic safe-discharge recommendation if the feature
    is not in the lookup table. Never raises KeyError.
    """
    return _RULES.get(top_shap_feature, _DEFAULT_RECOMMENDATION)
