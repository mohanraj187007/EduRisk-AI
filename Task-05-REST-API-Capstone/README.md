# Task 05: Real-Time ML Inference REST API & Capstone

Production-style **FastAPI** microservice serving the serialized Task 03 Champion Pipeline (`champion_model_pipeline.joblib`), complete with Pydantic v2 validation, probability & confidence scoring, Responsible AI human-review triage flags, Streamlit REST integration, pytest suite, and Docker packaging.

---

## 1. System Architecture

```mermaid
graph LR
    A[Client / Streamlit Task 05 UI] -->|HTTP JSON| B[FastAPI Microservice :8000]
    B --> C[Pydantic v2 Schema Validation]
    C -->|Valid Payload| D[ChampionModelManager Singleton]
    C -->|Invalid / Missing Required| E[HTTP 422 JSON Error]
    D --> F[Task 02 DomainFeatureEngineer + ColumnTransformer]
    F --> G[Task 03 Tuned Champion Classifier]
    G --> H[Probability, Confidence & Human-Review Gate]
    H -->|HTTP 200| A
```

---

## 2. API Endpoints

| Method | Path | Description | Success Code | Error Codes |
| :--- | :--- | :--- | :---: | :---: |
| `GET` | `/health` | Service liveness & model load status (`healthy` / `degraded`) | `200` | `500` |
| `GET` | `/model/info` | Champion metadata, best hyperparameters, CV/test metrics, expected features | `200` | `503`, `500` |
| `POST` | `/predict` | Single-record real-time prediction with confidence & human-review flag | `200` | `422`, `503`, `500` |
| `POST` | `/predict/batch` | Batch scoring (`1`–`500` records) with total latency & review count | `200` | `422`, `503`, `500` |
| `GET` | `/docs` | Interactive Swagger UI documentation | `200` | — |
| `GET` | `/openapi.json` | Machine-readable OpenAPI 3.x specification | `200` | — |

---

## 3. JSON Request & Response Examples

### `POST /predict` Request

```json
{
  "applicant_id": "APP_1001",
  "checking_status": "<0",
  "duration": 24.0,
  "credit_history": "existing paid",
  "purpose": "radio/tv",
  "credit_amount": 3250.0,
  "savings_status": "<100",
  "employment": "1<=X<4",
  "installment_commitment": 3.0,
  "personal_status": "male single",
  "other_parties": "none",
  "residence_since": 2.0,
  "property_magnitude": "car",
  "age": 32.0,
  "other_payment_plans": "none",
  "housing": "own",
  "existing_credits": 1.0,
  "job": "skilled",
  "num_dependents": 1.0,
  "own_telephone": "yes",
  "foreign_worker": "yes"
}
```

### `POST /predict` Response Schema (`200 OK`)

```json
{
  "applicant_id": "APP_1001",
  "predicted_class": 0,
  "predicted_label": "Low Risk (0)",
  "probabilities": {
    "low_risk": 0.7812,
    "high_risk": 0.2188
  },
  "confidence": 0.7812,
  "human_review_required": false,
  "human_review_reason": "High-confidence automated triage (outside uncertainty review band).",
  "missing_features_imputed": 0,
  "model_version": "task03-champion-v1.0.0",
  "champion_model": "<Loaded Task 03 Champion Name>",
  "latency_ms": 4.21
}
```

---

## 4. Model Details & Startup Loading
- **Source Artifact:** `../Task-03-Supervised-Modeling/artifacts/champion_model_pipeline.joblib`
- **Metadata:** `../Task-03-Supervised-Modeling/reports/modeling_summary.json`
- **Startup Behavior:** Loaded **once** inside FastAPI's `lifespan` context manager (`ChampionModelManager.load()`). Does **not** retrain at API startup. If the Task 03 artifact has not been generated yet, `/health` reports `degraded` and inference endpoints return `503 Service Unavailable`.

---

## 5. Native Execution (Before Docker)

```powershell
# 1. Ensure Task 03 champion artifact exists
cd "c:\Users\mohan\Downloads\AI ML Intern\Task-03-Supervised-Modeling"
..\.venv\Scripts\python.exe -m src.run_modeling

# 2. Launch FastAPI microservice on port 8000
cd "c:\Users\mohan\Downloads\AI ML Intern\Task-05-REST-API-Capstone"
..\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# 3. Run Task 05 unit & integration tests (from repo root)
cd "c:\Users\mohan\Downloads\AI ML Intern"
.\.venv\Scripts\python.exe -m pytest -v Task-05-REST-API-Capstone\tests
```

- **API Base URL:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`

---

## 6. Docker Deployment

Run from the **repository root** (`c:\Users\mohan\Downloads\AI ML Intern`) so the build context includes `Task-02-Feature-Engineering/src/preprocessing.py` and `Task-03-Supervised-Modeling/artifacts/`:

```powershell
# Build lean non-root Docker image
docker build -f Task-05-REST-API-Capstone/Dockerfile -t edurisk-ai-api:1.0.0 .

# Run container on port 8000 (1 GB memory cap)
docker run -d --name edurisk-api -p 8000:8000 --memory=1g edurisk-ai-api:1.0.0

# Or via Docker Compose
cd Task-05-REST-API-Capstone
docker compose up --build -d
```

If Docker Desktop is not installed on Windows, download it from https://www.docker.com/products/docker-desktop/ or run the native Uvicorn command above.

---

## 7. Responsible AI Limitations
- **Decision-Support Only:** Predictions and probabilities must never trigger automated punitive sanctions, credit denial without human oversight, or permanent transcript flags.
- **Human-Review Routing:** Any prediction whose high-risk probability lies within `[0.40, 0.60]` or whose record has `> 5` imputed optional fields automatically sets `human_review_required: true`.
- **Distribution Shift:** Production feature drift should be monitored periodically using Task 01's KS-test `DistributionShiftDetector` and re-evaluated before retraining.
