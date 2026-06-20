# CARE-AI Project Structure

## Table of Contents

- [Directory Layout](#directory-layout)
- [Layer Responsibilities](#layer-responsibilities)
- [Why This Design](#why-this-design)
- [Known Limitations](#known-limitations)

---

## Directory Layout

```
care-ai/
  app/
    routers/       - FastAPI route handlers
    services/      - Orchestration and business logic
    schemas/       - Pydantic request/response models
    ml/            - ML inference, SHAP, and narrative generation
    core/          - App config, settings, and dependency injection
  models/          - Saved joblib model artifacts
  data/            - Training scripts and raw/processed data
```

---

## Layer Responsibilities

### `app/routers/`

Thin HTTP entry points. Each router parses the incoming request, delegates immediately to a service, and returns the service's result as an HTTP response. No business logic or model calls live here.

### `app/services/`

Orchestration layer. Services coordinate calls across `ml/`, validate preconditions, apply business rules, and compose the final result. This is the single place to change what happens when a prediction is requested.

### `app/schemas/`

Pydantic models that define the shape of every request body and response payload. They enforce type validation at the API boundary and serve as the contract between callers and the application.

### `app/ml/`

Self-contained ML layer responsible for loading models, running inference, computing SHAP explanations, and generating clinical narratives. This package has zero HTTP awareness — it imports no FastAPI or Starlette symbols.

### `app/core/`

Application-wide configuration, environment variable parsing, and dependency injection helpers. All other layers pull shared dependencies (settings, database handles, model references) from here rather than constructing them inline.

### `models/`

On-disk storage for serialized model artifacts: the XGBoost classifier, fitted encoders, and the survival model, all saved as `.joblib` files. Loaded once at startup via `app/core/`.

### `data/`

Training scripts and the raw and processed datasets used to produce the artifacts in `models/`. Not loaded at runtime.

---

## Why This Design

**Routers stay thin.**
The transport layer is fully isolated. Switching from REST to gRPC, WebSockets, or a CLI entrypoint requires changes only in `routers/` — the service and ML layers are untouched.

**Services are the single source of truth for business rules.**
All orchestration logic (sequencing, conditional branching, combining predictions with explanations) lives in one place. When a business rule changes, there is exactly one layer to edit, and that edit does not require understanding HTTP or ML internals.

**`ml/` has zero HTTP awareness.**
Because the ML package knows nothing about FastAPI, it can be imported and tested in a plain Python process — no server startup required. Unit tests for inference, SHAP computation, and narrative generation run in isolation with standard `pytest` and do not depend on the application lifecycle.

---

## Known Limitations

**Local model artifacts.** The `models/` directory holds `.joblib` files on the local filesystem. This works for development but does not scale to production deployments where multiple replicas must access the same artifact version. In production, model artifacts should be stored in object storage (for example, AWS S3 or Google Cloud Storage) and pulled at container startup or served via a dedicated model registry.
