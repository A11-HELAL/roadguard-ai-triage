# 🚦 RoadGuard AI — Road Accident Severity Triage

Full-stack, Dockerized ML web service and interactive triage UI that classifies road traffic accidents into **Slight Injury**, **Serious Injury**, or **Fatal Injury** using crash-scene, driver, vehicle, road, and environmental report inputs.

---

## Problem Framing & Dataset

Emergency dispatchers need rapid severity estimates at report time without waiting for post-accident clinical outcomes. RoadGuard AI frames severity triage as a 3-class supervised classification task over pre-triage crash attributes, excluding post-accident `Casualty_*` leakage fields and `>20%` sparse attributes.

- **Dataset**: `data/RTA_Dataset.csv` — `12,316` records, `32` raw columns.
- **Target Distribution (`Accident_severity`)**:
  - `Slight Injury` (`0`): `10,415` (`84.56%`)
  - `Serious Injury` (`1`): `1,743` (`14.15%`)
  - `Fatal Injury` (`2`): `158` (`1.28%`)
- **Primary Metric — Macro F1-Score**: Because `Slight Injury` accounts for `84.56%` of all rows, raw accuracy rewards predicting the majority class. Macro F1 weights all three severity tiers equally so rare `Serious Injury` and `Fatal Injury` performance determines the winning model.

---

## Architecture & Engineering Highlights (v2.0)

- **FastAPI REST API & Swagger UI**: Strict Pydantic v2 request validation (`CrashReportInput`, `BatchPredictRequest` for 1–100 items), readiness probe (`GET /health`), metadata & demo presets (`GET /api/v1/options`), single/batch inference (`POST /api/v1/predict`, `POST /api/v1/predict/batch`), live telemetry (`GET /api/v1/stats`), and interactive OpenAPI docs at `/docs`.
- **Single-Pass Inference & Build-Time Baking (`src/model_service.py`)**: Computes class predictions and probabilities in one `predict_proba` pass, derives Top-5 per-request active risk factors from `RandomForestClassifier` feature importances, tracks thread-safe telemetry, and bakes `models/roadguard_pipeline.joblib` at Docker build time via `python -m src.model_service` (eliminating `scikit-learn` pickle drift and container cold-start training).
- **Zero-CDN Light-Mode Web UI (`frontend/`)**: Responsive HTML/CSS/vanilla JS interface served directly by FastAPI at `/`, featuring a 4-step crash report wizard, 2 one-click Quick Demo presets, animated class probability bars, Top-5 Risk Factors chips, and live API telemetry.
- **Zero Train-Serve Skew & Automated Tests**: Reuses stateless `src/preprocessing.py` verbatim across training ([notebooks/roadguard_eda_and_modeling.ipynb](notebooks/roadguard_eda_and_modeling.ipynb)) and production inference, backed by `78` passing `pytest` tests (`51` preprocessing + `27` API/service tests).

---

## Verified Model Benchmark

Evaluated with 5-fold `StratifiedKFold` CV on `X_train` (`9,852` rows) and verified on the held-out `X_test` split (`2,464` rows):

| Model | CV Macro F1 (5-Fold) | Test Macro F1 | Test Weighted F1 | Test Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| **Random Forest (Balanced)** *(Champion)* | **0.5281** | **0.5383** | **0.8095** | **0.8149** |
| XGBoost (Balanced Weights) | 0.4879 | 0.5044 | 0.7914 | 0.7833 |

---

## Repository Structure

```text
roadguard-ai/
├── .dockerignore
├── .gitignore
├── data/
│   └── RTA_Dataset.csv
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── models/
│   └── ui_options.json
├── notebooks/
│   └── roadguard_eda_and_modeling.ipynb
├── specs/
│   └── roadguard_v2_fullstack.md
├── src/
│   ├── __init__.py
│   ├── model_service.py
│   ├── preprocessing.py
│   └── api/
│       ├── __init__.py
│       ├── main.py
│       └── schemas.py
├── tests/
│   ├── test_api.py
│   └── test_preprocessing.py
├── Dockerfile
├── README.md
├── docker-compose.yml
├── render.yaml
├── requirements-prod.txt
└── requirements.txt
```

---

## Quickstart

### Option 1 — Local Python Virtual Environment
```bash
# 1. Create & activate a virtual environment (Python 3.12+ recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install full development & test dependencies
pip install -r requirements.txt

# 3. Run all unit, service, and API integration tests
pytest -q

# 4. Launch FastAPI + Web UI locally
uvicorn src.api.main:app --reload
```
Open `http://127.0.0.1:8000` for the Web UI or `http://127.0.0.1:8000/docs` for Swagger API docs.

### Option 2 — Local Docker Compose
```bash
docker compose up --build
```
Serves the multi-stage container on `http://localhost:8000` with built-in `/health` checks and lean runtime dependencies from `requirements-prod.txt`.

---

## Render Free Docker Deployment

1. Connect the GitHub repository (`roadguard-ai-triage`) in [Render](https://render.com/) using **New → Blueprint** (reads `render.yaml` automatically).
2. Render builds the 2-stage `Dockerfile` (`python:3.12-slim`), bakes `models/roadguard_pipeline.joblib` inside the builder stage, copies only runtime artifacts into the non-root `appuser` image, and monitors `/health`.
3. `uvicorn` binds automatically to `0.0.0.0:${PORT:-8000}`.

---

## Team Members

- Ahmed Saad Helal
- Mohamed Abo El-Hagag
- Sherif Abdel-Moaty
- Mostafa Mahmoud
- Sameh Essam
- Hassan Abdel-Magid
