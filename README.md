# 🚦 RoadGuard AI — Road Accident Severity Triage

Full-stack, Dockerized ML web service and interactive triage UI that classifies road traffic accidents into **Slight Injury**, **Serious Injury**, or **Fatal Injury** using crash-scene, driver, vehicle, road, and environmental report inputs.

## Live Production Deployment (SnapDeploy)

- **Live Web UI**: https://roadguard-ai-triage-0ccc1.containers.snapdeploy.app
- **Interactive Swagger OpenAPI Docs**: https://roadguard-ai-triage-0ccc1.containers.snapdeploy.app/docs
- **Health Check**: https://roadguard-ai-triage-0ccc1.containers.snapdeploy.app/health

> **Free-Tier Wake Note**: Hosted on SnapDeploy Free Container Hosting. The container sleeps after 15 minutes of inactivity and typically wakes in ~60–90 seconds on the first request.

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

- **FastAPI `0.115.12` + Uvicorn + Pydantic v2 REST API (`src/api/`)**: Enforces strict schema validation (`CrashReportInput`, `BatchPredictRequest` for 1–100 items) across `GET /health`, `GET /api/v1/options`, `POST /api/v1/predict`, `POST /api/v1/predict/batch`, `GET /api/v1/stats`, and OpenAPI docs at `/docs`.
- **Stateless Preprocessing & Model Service (`src/preprocessing.py` + `src/model_service.py`)**: Serves a `7.53 MB` balanced `RandomForestClassifier` pipeline (Test Macro F1 `0.5383`, Test Accuracy `0.8149`) in a single `predict_proba` pass with `n_jobs=1`, derives Top-5 per-request active risk factors from classifier feature importances, and bakes `models/roadguard_pipeline.joblib` during Docker build (`python -m src.model_service`) — measured at `~20 ms` live single-report inference and `225 MB` container RAM on SnapDeploy.
- **Zero-CDN Light-Mode Web UI (`frontend/`)**: Vanilla HTML5/CSS/JS frontend served by FastAPI at `/` and `/static`, featuring a 4-step triage wizard, two one-click crash presets (`low_risk`, `high_risk`), class probability bars, Top-5 active risk factor chips, and live `/health` + `/api/v1/stats` status pills.
- **2-Stage Non-Root Docker Build & Automated Verification (`Dockerfile`)**: Multi-stage `python:3.12-slim` image installs pinned `requirements-prod.txt` (`fastapi==0.115.12`), runs as non-root `appuser` without the raw CSV, caps OpenBLAS/loky thread counts, and is verified locally by `78` passing `pytest` checks (`51` in `tests/test_preprocessing.py` + `27` in `tests/test_api.py`).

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
├── Dockerfile
├── EGM.md
├── README.md
├── data/
│   └── RTA_Dataset.csv
├── docker-compose.yml
├── frontend/
│   ├── EGM.md
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── models/
│   └── ui_options.json
├── notebooks/
│   └── roadguard_eda_and_modeling.ipynb
├── render.yaml
├── requirements-prod.txt
├── requirements.txt
├── specs/
│   └── roadguard_v2_fullstack.md
├── src/
│   ├── EGM.md
│   ├── __init__.py
│   ├── model_service.py
│   ├── preprocessing.py
│   └── api/
│       ├── EGM.md
│       ├── __init__.py
│       ├── main.py
│       └── schemas.py
└── tests/
    ├── test_api.py
    └── test_preprocessing.py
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
Serves the multi-stage container on `http://localhost:8000` with `/health` checks and runtime dependencies from `requirements-prod.txt`.

---

## Production Docker Deployment (SnapDeploy)

- Auto-deployed from `main` on **SnapDeploy Free Container Hosting** using the 2-stage non-root `Dockerfile` (`python:3.12-slim`), baking `models/roadguard_pipeline.joblib` (`7.53 MB`) during build time via `/opt/venv/bin/python -m src.model_service` and binding `uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`.
- Runtime footprint: `225 MB` RAM and `~20 ms` live single-report inference with single-thread BLAS/loky caps (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`).
- Free-tier containers sleep after `15` minutes without incoming traffic and wake in `~60–90` seconds on the next request (`render.yaml` is also retained for Render Blueprint deployments).

---

## Team Members

- Ahmed Saad Helal
- Mohamed Abo El-Hagag
- Sherif Abdel-Moaty
- Mostafa Mahmoud
- Sameh Essam
- Hassan Abdel-Magid
