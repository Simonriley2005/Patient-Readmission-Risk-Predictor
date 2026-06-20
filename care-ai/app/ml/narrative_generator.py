"""
Clinical narrative generator using Groq's free-tier LLM.

Safety design:
  - The LLM narrates already-computed numbers only; it never sees raw patient data
    and never makes a clinical decision.
  - Every call is wrapped in try/except; failures return a plain fallback string.
  - A narrative failure NEVER raises or breaks the core prediction response.
  - This function is only called for MODERATE or HIGH risk tiers to conserve
    free-tier quota (Groq free tier: ~14,400 requests/day, 6,000 tokens/min).
"""

from __future__ import annotations

import os

_GROQ_MODEL = "llama-3.3-70b-versatile"
_TEMPERATURE = 0.3
_MAX_TOKENS = 300

_FALLBACK = (
    "Clinical summary unavailable (narrative service offline or rate-limited). "
    "Please refer to the structured risk factors and recommendation above."
)


def _build_prompt(
    probability: float,
    risk_tier: str,
    top_risk_factors: list[dict],
    top_protective_factors: list[dict],
    recommendation: str,
    estimated_days: float | None,
) -> str:
    risk_lines = "\n".join(
        f"  - {f['feature']} (impact: {f['shap_value']:+.4f})"
        for f in top_risk_factors
    )
    protect_lines = "\n".join(
        f"  - {f['feature']} (impact: {f['shap_value']:+.4f})"
        for f in top_protective_factors
    ) or "  - None identified"

    days_line = (
        f"Estimated days to readmission (median): {estimated_days:.1f}"
        if estimated_days is not None
        else "Time-to-readmission estimate: not computed for this risk tier"
    )

    return f"""You are a clinical documentation assistant. Your job is to write a concise,
professional clinical summary based ONLY on the structured data provided below.
Do not invent information. Do not mention the patient by name. Do not make diagnoses.
Do not recommend specific medications. Write in plain clinical language suitable for
a handoff note. Maximum 3 sentences.

--- STRUCTURED DATA ---
Readmission probability: {probability:.1%}
Risk tier: {risk_tier}
{days_line}

Top risk-increasing factors:
{risk_lines}

Top protective factors:
{protect_lines}

Recommended action:
{recommendation}
--- END DATA ---

Write the 3-sentence clinical summary now:"""


def generate_narrative(
    probability: float,
    risk_tier: str,
    top_risk_factors: list[dict],
    top_protective_factors: list[dict],
    recommendation: str,
    estimated_days: float | None = None,
) -> str:
    """
    Generate a plain-language clinical narrative summarising the prediction.

    Returns a fallback string on any failure — never raises.
    Only call this for MODERATE or HIGH risk tiers.
    """
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return _FALLBACK

    try:
        from groq import Groq  # lazy import — groq is optional at import time

        client = Groq(api_key=api_key)
        prompt = _build_prompt(
            probability, risk_tier, top_risk_factors,
            top_protective_factors, recommendation, estimated_days,
        )
        response = client.chat.completions.create(
            model=_GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=_TEMPERATURE,
            max_tokens=_MAX_TOKENS,
        )
        text = response.choices[0].message.content.strip()
        return text if text else _FALLBACK

    except Exception:
        # Catches: API errors, 429 rate limit, network failures, import errors.
        # We intentionally swallow all exceptions — narrative failure must never
        # propagate up and break the structured prediction response.
        return _FALLBACK
