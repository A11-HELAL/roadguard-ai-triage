# RoadGuard AI Blueprint

## System Overview
Single-container Dockerized machine learning service for post-crash road accident severity triage (`Slight Injury`, `Serious Injury`, `Fatal Injury`). A 2-stage `python:3.12-slim` `Dockerfile` installs lean runtime dependencies (`requirements-prod.txt`), bakes the class-balanced `RandomForestClassifier` + `ColumnTransformer` pipeline at image build time (`python -m src.model_service`), and runs `uvicorn src.api.main:app` as non-root `appuser`, serving both the REST API and static Light-Mode Web UI.

## Local Interface & Invariants
- `[Dockerfile]` — 2-stage build: `builder` creates `/opt/venv`, installs `requirements-prod.txt`, copies `src/` + `data/RTA_Dataset.csv`, and bakes `models/roadguard_pipeline.joblib`; `runtime` copies `/opt/venv`, `src/`, `frontend/`, `models/ui_options.json`, and the baked `.joblib` (excluding `data/`), switches to `appuser`, exposes `8000`, defines `/health` `HEALTHCHECK`, and executes `uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`.
- `[docker-compose.yml]` — Defines `roadguard-api` service mapping `8000:8000` with `PORT=8000`.
- `[render.yaml]` — Defines Render Free Docker web service `roadguard-ai-triage` with `healthCheckPath: /health` and `autoDeploy: true`.
- `[requirements-prod.txt]` and `[requirements.txt]` — Separate minimal runtime serving dependencies from full dev/training/test dependencies.
- `[.dockerignore]` — Excludes `.git/`, `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ipynb_checkpoints/`, `notebooks/`, `tests/`, `specs/`, `models/*.joblib`, and `*.md` from the Docker build context.

## Subdirectories & System Boundaries
- `src/`: [Core ML & Preprocessing Package](./src/EGM.md) — Shared stateless preprocessing (`src/preprocessing.py`), build-time baking & single-pass `ModelService` (`src/model_service.py`), and FastAPI REST boundary (`./src/api/EGM.md`).
- `frontend/`: [Light-Mode Web UI](./frontend/EGM.md) — Static HTML/CSS/vanilla JS 4-step triage wizard, demo presets, risk-factor chips, and live telemetry display.

## Global Invariants
- Training (`notebooks/roadguard_eda_and_modeling.ipynb`, `ModelService.bake_model()`) and inference (`ModelService.predict_one()`, `ModelService.predict_batch()`) must both route raw inputs through `src/preprocessing.py` (`prepare_training_data`, `prepare_single_input`).
- `models/*.joblib` remains gitignored (`models/ui_options.json` and `data/RTA_Dataset.csv` remain tracked); the Docker `builder` stage or `ModelService.load_or_train()` fallback generates the `.joblib` artifact natively for the target `scikit-learn` runtime.
- API schema validation (`CrashReportInput`, `BatchPredictRequest`) executes at the FastAPI boundary before `ModelService` preprocessing.

## Global Side Effects
- Running `python -m src.model_service` (or Docker `builder` stage) reads `data/RTA_Dataset.csv` and writes `models/roadguard_pipeline.joblib`.
- Running `uvicorn src.api.main:app` reads `models/roadguard_pipeline.joblib` (or `data/RTA_Dataset.csv`) and `models/ui_options.json`, binds port `${PORT:-8000}`, and maintains in-memory telemetry under `threading.Lock`.

## System Verification
- Run: `.venv\Scripts\python.exe -m pytest -q`
