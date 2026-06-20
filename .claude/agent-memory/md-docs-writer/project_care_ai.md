---
name: CARE-AI project context
description: Stack, layered architecture, and doc conventions for the CARE-AI patient readmission model project
type: project
---

CARE-AI is a FastAPI + XGBoost patient readmission prediction service structured in a strict four-layer architecture: routers (HTTP only), services (orchestration/business logic), ml/ (inference + SHAP + narratives, zero HTTP awareness), and core (config + DI).

Model artifacts (XGBoost, encoders, survival model) are saved as .joblib files in models/ — local-only for now; production intent is object storage (S3 or similar).

**Why:** Layers were explicitly designed so ML code is testable without starting FastAPI, and so transport can be swapped without touching ML.

**How to apply:** When writing or updating docs, reinforce the separation-of-concerns rationale. The "zero HTTP awareness" property of ml/ and the "thin routers" rule are the two most important architectural constraints to call out.

**ML inference layer (`care-ai/app/ml/risk_model.py`):** XGBoost `predict_proba` + `shap.TreeExplainer`. All artifacts loaded once via `@functools.lru_cache(maxsize=1)` — model is ~50 MB; reloading per request would add hundreds of ms latency and risk OOM under concurrent load. Risk tiers: < 0.30 = LOW, 0.30–0.55 = MODERATE, >= 0.55 = HIGH. `_safe_encode()` silently falls back to class index 0 for unseen categorical labels. TreeExplainer chosen over KernelExplainer: exact (not approximate), O(TLD) runtime, no background dataset required.

**Naming convention — hyphenated vs underscore keys:** PatientInput uses Python-safe underscore attributes internally but five combination-drug fields have Pydantic aliases with hyphens (e.g. `glyburide-metformin`). `to_flat_dict()` handles the rename so all downstream ML functions receive the original UCI column names.

**Prediction service orchestration (run_prediction):** Six steps — (1) to_flat_dict(), (2) predict_risk() XGBoost+SHAP, (3) get_recommendation() deterministic lookup on top SHAP feature, (4) predict_survival() Cox PH [MODERATE/HIGH only], (5) generate_narrative() Groq LLM [MODERATE/HIGH only, never raises], (6) construct RiskPredictionResponse. Steps 4+5 return None for LOW risk. generate_narrative() catches all exceptions and returns _FALLBACK string — response is always structurally complete.

**Recommendation engine:** 20 clinically authored rules keyed by SHAP feature name. Falls back to generic safe-discharge string. No ML, no external call, no KeyError possible.

**Groq narrative:** Model llama-3.3-70b-versatile, temperature 0.3, max_tokens 300. Receives only computed numbers/feature names — no raw patient data. Free-tier quota ~14,400 req/day; gating on MODERATE/HIGH conserves this.

**Deployment facts (verified from actual test run):**
- Training prerequisite: run `data/train_model.py` then `data/train_survival_model.py` before starting server or building image. Server will not start without models/ artifacts.
- Risk classifier: 42 features. Survival model: 9 features.
- Verified GET /api/v1/health: `{"status":"ok","risk_model_features":42,"survival_model_features":9}`
- Verified POST /api/v1/predict (empty body): `{"probability":0.1921,"risk_tier":"LOW"}`
- Docker base: python:3.11-slim. models/ is COPY'd at build time — retrain requires image rebuild.
- Production path: remove COPY models/ from Dockerfile, mount artifacts from S3/object storage at container startup.
- GROQ_API_KEY: optional at startup; if absent, clinical_summary always returns the static fallback string. Never bake into image.
- Swagger UI: http://localhost:8000/docs | ReDoc: http://localhost:8000/redoc

Docs live at: C:\Patient Readmission Model\docs\
- README.md — flat link index, no frontmatter
- project-structure.md — directory layout and layered architecture rationale
- risk-classifier.md — XGBoost training details
- shap-explainability.md — TreeExplainer wrapper, singleton loading, unseen-label handling
- survival-model.md — Cox PH time-to-readmission
- recommendation-engine.md — deterministic rule lookup
- narrative-generator.md — Groq LLM integration and graceful degradation
- schemas.md — PatientInput and RiskPredictionResponse contracts
- prediction-service.md — orchestration pipeline, risk-tier gating, no HTTP coupling
- deployment.md — local run, Docker, env vars, verified endpoint responses, known limitations
