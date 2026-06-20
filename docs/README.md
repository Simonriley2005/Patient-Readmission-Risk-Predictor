# CARE-AI Documentation

CARE-AI is an explainable hospital readmission risk prediction and clinical decision support system. It predicts 30-day readmission risk from structured patient data, explains predictions via SHAP, estimates time-to-readmission via Cox PH, and generates a plain-language clinical summary using a Groq-hosted LLM. Built on FastAPI with a strict layered architecture: routers stay thin, services orchestrate, ML code has zero HTTP awareness.

---

## Table of Contents

1. [Project Structure](project-structure.md) — directory layout and layered architecture rationale
2. [Risk Classifier](risk-classifier.md) — XGBoost training, class imbalance handling, real evaluation metrics
3. [SHAP Explainability](shap-explainability.md) — TreeExplainer wrapper, singleton loading, unseen-label handling
4. [Survival Model](survival-model.md) — Cox PH time-to-readmission, censoring scheme, real hazard ratios
5. [Recommendation Engine](recommendation-engine.md) — deterministic rule lookup, fallback guarantee, why not a trained model
6. [Narrative Generator](narrative-generator.md) — Groq LLM integration, safety isolation, graceful degradation
7. [Schemas](schemas.md) — PatientInput and RiskPredictionResponse contracts with full example
8. [Prediction Service](prediction-service.md) — orchestration pipeline, risk-tier gating, no HTTP coupling
9. [Router](router.md) — POST /api/v1/predict and GET /api/v1/health, error handling, dependency injection
10. [Deployment](deployment.md) — local run, Docker, environment variables, verified endpoint responses
11. [Architecture Overview](architecture-overview.md) — end-to-end request trace and system diagram
