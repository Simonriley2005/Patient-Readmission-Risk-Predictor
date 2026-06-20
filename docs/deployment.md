# Deployment

## Table of Contents

- [Prerequisites](#prerequisites)
- [Training the Models](#training-the-models)
- [Local Run (without Docker)](#local-run-without-docker)
- [Docker Run](#docker-run)
- [Environment Variables](#environment-variables)
- [API Documentation UI](#api-documentation-ui)
- [Verified Endpoints](#verified-endpoints)
- [Known Limitations](#known-limitations)

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | Matches the `python:3.11-slim` Docker base image |
| pip | Any current | Used to install pinned dependencies from `requirements.txt` |
| Docker | Any current | Required for the containerised run only |
| GROQ_API_KEY | — | Optional at startup; required for narrative generation |

The `models/` directory must exist and be populated **before** starting the server or building the Docker image. The training scripts create it automatically — see [Training the Models](#training-the-models).

---

## Training the Models

Two training scripts must be run in order. Both scripts write their artifacts into `care-ai/models/`.

```bash
cd care-ai
python data/train_model.py          # trains the XGBoost risk classifier (42 features)
python data/train_survival_model.py # trains the Cox PH survival model   (9 features)
```

Running them out of order or skipping either script will cause the server to fail at startup when it attempts to load the model artifacts.

---

## Local Run (without Docker)

```bash
# 1. Move into the application directory
cd care-ai

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Train both models (skip if models/ is already populated)
python data/train_model.py
python data/train_survival_model.py

# 4. Start the server
GROQ_API_KEY=gsk_... uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The server is ready when uvicorn prints:

```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

## Docker Run

The Docker image is built from `care-ai/Dockerfile`, which uses `python:3.11-slim` as its base, installs dependencies from `requirements.txt`, and copies both `app/` and `models/` into the image at build time.

> **Important:** The training scripts must run before `docker build` so that `models/` is populated on the host. Docker cannot run the training scripts during the build step — it only copies whatever is already on disk.

```bash
# Step 1 — populate models/ on the host (skip if already done)
cd care-ai
python data/train_model.py
python data/train_survival_model.py

# Step 2 — build the image
docker build -t care-ai .

# Step 3 — run the container
docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... care-ai
```

The server is accessible at `http://localhost:8000` once the container starts.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | No | `""` | API key for the Groq LLM used by the narrative generator. If absent or empty, `clinical_summary` in every prediction response falls back to a static fallback string instead of a generated narrative. |

> **Security:** Never bake `GROQ_API_KEY` into the Docker image. Always supply it at runtime via `-e GROQ_API_KEY=...` (Docker) or as a shell environment variable (local run). The Dockerfile sets `ENV GROQ_API_KEY=""` as a documented placeholder only.

---

## API Documentation UI

Once the server is running, the auto-generated interactive API docs are available at:

| UI | URL |
|---|---|
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

Both UIs are served by FastAPI from the OpenAPI schema and reflect the live API contract including all request/response shapes.

---

## Verified Endpoints

The following responses were captured from an actual test run against a locally running server.

### GET /api/v1/health

Confirms the server is up and that both models loaded successfully. The feature counts reflect the artifacts in `models/`.

**Request**

```bash
curl http://localhost:8000/api/v1/health
```

**Response — HTTP 200**

```json
{
  "status": "ok",
  "risk_model_features": 42,
  "survival_model_features": 9
}
```

### POST /api/v1/predict

Runs the full prediction pipeline: risk classification, SHAP explanation, survival analysis, recommendations, and narrative generation.

**Request — empty body (all fields use model defaults)**

```bash
curl -X POST http://localhost:8000/api/v1/predict \
     -H "Content-Type: application/json" \
     -d '{}'
```

**Response — HTTP 200 (excerpt)**

```json
{
  "probability": 0.1921,
  "risk_tier": "LOW"
}
```

A full request body with patient features will produce a richer response including SHAP feature attributions, a survival curve, care recommendations, and a `clinical_summary` narrative (requires `GROQ_API_KEY`).

---

## Known Limitations

**Models are baked into the Docker image at build time.**
The `COPY models/ ./models/` instruction in the Dockerfile snapshots the model artifacts at the moment `docker build` runs. If you retrain either model, you must rebuild the Docker image to pick up the new artifacts — a running container cannot reload models without a restart, and there is no hot-swap mechanism.

For a production deployment, the recommended approach is to remove the `COPY models/` line from the Dockerfile and instead mount model artifacts from an external object store (S3, GCS, Azure Blob Storage, or similar) at container startup. This decouples the model release cycle from the application release cycle and avoids bloating the image with binary artifacts.
