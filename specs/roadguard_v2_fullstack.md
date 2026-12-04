# RoadGuard AI v2.0 — Full-Stack Dockerized FastAPI & Web UI Spec

## 1. System Overview

RoadGuard AI v2.0 upgrades the road accident severity triage system from a Streamlit prototype into a single-container, production-grade Dockerized ML web service targeting **Render Free Docker Hosting** (`512 MB RAM`, dynamic `$PORT`, non-root container execution, and automated HTTP health checks).

- **Runtime Base**: `python:3.12-slim` multi-stage Docker build with zero Streamlit dependency.
- **Single-Origin Serving**: FastAPI (`src/api/main.py`) serves both the versioned JSON REST API (`/api/v1/*`, `/health`, `/docs`) and the static Light-Mode Web UI (`frontend/` mounted at `/`).
- **Zero Train-Serve Skew**: Reuses `src/preprocessing.py` verbatim (`prepare_training_data`, `prepare_single_input`, `MODEL_FEATURES`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `TARGET_LABELS`). All 51 existing tests in `tests/test_preprocessing.py` must remain green.

### Target Repository Layout (v2.0)

```text
roadguard-ai/
├── data/
│   └── RTA_Dataset.csv
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── models/
│   └── ui_options.json          # (models/*.joblib remains gitignored)
├── notebooks/
│   └── roadguard_eda_and_modeling.ipynb
├── specs/
│   └── roadguard_v2_fullstack.md
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model_service.py
│   └── api/
│       ├── __init__.py
│       ├── main.py
│       └── schemas.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── render.yaml
├── requirements.txt
├── requirements-prod.txt
└── README.md
```

---

## 2. ML Service Contract (`src/model_service.py`)

### 2.1 Lifecycle, Build-Time Baking & Bundle Loading

`ModelService.bake_model()` (`python -m src.model_service`) trains the champion pipeline during Docker image build and persists it to `models/roadguard_pipeline.joblib` (`compress=3`). At FastAPI application startup (`lifespan`), `ModelService.load_or_train()` loads or trains the bundle once and keeps it in memory:

1. If `models/roadguard_pipeline.joblib` exists on disk (baked at Docker build time or present locally), load it via `joblib.load`.
2. Otherwise (or if loading fails), fall back to training the exact champion pipeline on `data/RTA_Dataset.csv`:
   - Transform raw data with `prepare_training_data(df_raw)` from `src/preprocessing.py`.
   - Perform an 80/20 stratified split (`train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)`).
   - Construct the leak-free `ColumnTransformer`:
     - `num`: `SimpleImputer(strategy="median")` on `NUMERIC_FEATURES`.
     - `cat`: `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(min_frequency=0.02, handle_unknown="infrequent_if_exist", sparse_output=False))])` on `CATEGORICAL_FEATURES`.
     - `remainder="drop"`.
   - Fit `Pipeline([("preprocessor", preprocessor), ("classifier", RandomForestClassifier(n_estimators=250, max_depth=18, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))])` on `(X_train, y_train)`.
   - Evaluate held-out `test_macro_f1` and `test_accuracy` on `(X_test, y_test)`.
   - Cache the bundle dict (`model_name`, `pipeline`, `test_macro_f1`, `test_accuracy`, `n_train_rows`, `n_test_rows`, `target_labels`).

### 2.2 Inference & Explainability Methods

- **`predict_one(payload: dict) -> dict`**:
  - Transforms `payload` into a 1-row DataFrame via `prepare_single_input(payload)`.
  - Calls `pipeline.predict_proba(X)` once and derives `predicted_class` directly from `pipeline.classes_` and `np.argmax` (avoiding duplicate tree traversal).
  - Extracts **`risk_factors`**: top **5** active input features ranked descending by `RandomForestClassifier.feature_importances_` mapped back from transformed `ColumnTransformer` feature names (`num__<col>` or active `cat__<col>_<val>` where encoded indicator `== 1.0`, aggregated/deduplicated by source feature name) to human-readable `(feature, value, importance)` entries.
  - Records latency (`time.perf_counter()`) and updates the thread-safe telemetry tracker.
  - Returns:
    - `predicted_class`: `int` (`0`, `1`, or `2`)
    - `severity_label`: `str` (`"Slight Injury"`, `"Serious Injury"`, or `"Fatal Injury"`)
    - `probabilities`: `dict[str, float]` with keys `"Slight Injury"`, `"Serious Injury"`, `"Fatal Injury"` (rounded floats summing to ~`1.0`)
    - `risk_factors`: `list[dict]` (up to 5 items: `{"feature": str, "value": str, "importance": float}`)
    - `latency_ms`: `float`
    - `model_version`: `"2.0.0"`

- **`predict_batch(payloads: list[dict]) -> dict`**:
  - Validates `1 <= len(payloads) <= 100`; raises `ValueError` if empty or `> 100`.
  - Preprocesses and predicts across the batch, returning `{"count": int, "total_latency_ms": float, "predictions": list[dict]}` (each prediction matching `predict_one`) and updating telemetry.

### 2.3 Thread-Safe Telemetry Tracker

Protected by `threading.Lock`, tracking:
- `total_predictions: int`
- `class_counts: dict[str, int]` (`{"Slight Injury": 0, "Serious Injury": 0, "Fatal Injury": 0}` initially)
- `avg_latency_ms: float`
- `uptime_seconds: float`
- `model_name: str`
- `test_macro_f1: float`
- `test_accuracy: float`

---

## 3. REST API Contract (`src/api/schemas.py` & `src/api/main.py`)

### 3.1 Request Validation (`CrashReportInput`)

Strict Pydantic v2 `BaseModel` with `model_config = ConfigDict(extra="forbid")`. Rejects missing required fields, blank/whitespace-only strings, out-of-range numbers, wrong types, or unexpected extra keys with `422 Unprocessable Entity`:

- **Bounded Integer Fields**:
  - `Hour: int` (`ge=0, le=23`)
  - `Number_of_vehicles_involved: int` (`ge=1, le=20`)
  - `Number_of_casualties: int` (`ge=1, le=20`)
- **Non-Empty String Fields** (trimmed, `min_length=1` after strip):
  - `Day_of_week`, `Sex_of_driver`, `Educational_level`, `Vehicle_driver_relation`, `Driving_experience`, `Age_band_of_driver`, `Type_of_vehicle`, `Owner_of_vehicle`, `Area_accident_occured`, `Lanes_or_Medians`, `Road_allignment`, `Types_of_Junction`, `Road_surface_type`, `Road_surface_conditions`, `Light_conditions`, `Weather_conditions`, `Type_of_collision`, `Vehicle_movement`, `Pedestrian_movement`, `Cause_of_accident`.

### 3.2 Endpoints

| Method & Path | Request Schema | Response Schema (`200 OK`) | Error Behavior |
| :--- | :--- | :--- | :--- |
| `GET /health` | — | `{status: "ok", model_loaded: true, model_name, model_version, test_macro_f1, uptime_seconds}` | `503` if model bundle is not loaded |
| `GET /api/v1/options` | — | `{options: <ui_options.json>, demo_presets: {low_risk: <CrashReportInput>, high_risk: <CrashReportInput>}, team_members: [<6 names>]}` | `500` only on missing `ui_options.json` |
| `POST /api/v1/predict` | `CrashReportInput` | `PredictionResponse` (`predicted_class`, `severity_label`, `probabilities`, `risk_factors`, `latency_ms`, `model_version`) | `422` on schema/range/extra-field violations |
| `POST /api/v1/predict/batch` | `{items: list[CrashReportInput]}` (`1..100`) | `{count: int, total_latency_ms: float, predictions: list[PredictionResponse]}` | `422` if `items` is empty, `>100`, or invalid |
| `GET /api/v1/stats` | — | `StatsResponse` (`total_predictions`, `class_counts`, `avg_latency_ms`, `uptime_seconds`, `model_name`, `test_macro_f1`, `test_accuracy`) | — |
| `GET /` (+ `/static/*`) | — | Serves `frontend/index.html` and static assets (`/static/styles.css`, `/static/app.js`) | Does not shadow `/api/*`, `/health`, `/docs`, `/openapi.json` |

---

## 4. Frontend Contract (`frontend/`)

- **Visual Theme**: Bright, clean light-mode triage UI (`#F8FAFC` canvas, `#FFFFFF` cards with `1px solid #E2E8F0`, `#2563EB` primary accent, `#0F172A` primary text, `#475569`/`#64748B` muted text — zero gloomy dark neon).
- **4-Step Triage Wizard**:
  1. `Time & Location` (`Day_of_week`, `Hour` slider `0..23`, `Area_accident_occured`)
  2. `Driver & Vehicle` (`Age_band_of_driver`, `Sex_of_driver`, `Educational_level`, `Driving_experience`, `Vehicle_driver_relation`, `Type_of_vehicle`, `Owner_of_vehicle`)
  3. `Road & Weather` (`Lanes_or_Medians`, `Road_allignment`, `Types_of_Junction`, `Road_surface_type`, `Road_surface_conditions`, `Light_conditions`, `Weather_conditions`)
  4. `Crash Details` (`Type_of_collision`, `Vehicle_movement`, `Pedestrian_movement`, `Cause_of_accident`, `Number_of_vehicles_involved` slider, `Number_of_casualties` slider)
  - All dropdown options populated dynamically from `GET /api/v1/options`.
- **Quick Demo Presets**: Two 1-click buttons (`Low-Risk Urban Crash` and `High-Risk Night Rollover`) populated from `demo_presets` in `GET /api/v1/options` that submit directly to `POST /api/v1/predict` and display the Result view.
- **Result View**:
  - Semantic severity card & badge (`Slight Injury`: emerald `#10B981`, `Serious Injury`: amber `#D97706`, `Fatal Injury`: red `#DC2626`).
  - Animated horizontal class probability bars (`Slight Injury`, `Serious Injury`, `Fatal Injury`).
  - **Top 5 Risk Factors** chips showing feature name, submitted value, and relative importance score.
  - Inference latency badge (`ms`).
- **Telemetry & Docs Navigation**: Live API telemetry pill fed by `GET /api/v1/stats` plus direct link to `/docs` (FastAPI Swagger UI).
- **Team Members** (displayed in sidebar/footer):
  - Ahmed Saad Helal
  - Mohamed Abo El-Hagag
  - Sherif Abdel-Moaty
  - Mostafa Mahmoud
  - Sameh Essam
  - Hassan Abdel-Magid

---

## 5. Docker & Render Deployment Contract

- **`Dockerfile`**:
  - Multi-stage build starting from `python:3.12-slim`.
  - Builder stage installs lean runtime Python dependencies from `requirements-prod.txt` into `/opt/venv` and runs `/opt/venv/bin/python -m src.model_service` on `data/RTA_Dataset.csv` to bake `models/roadguard_pipeline.joblib`.
  - Runtime stage copies `/opt/venv` (`chmod -R a+rX`), `src/`, `frontend/`, `models/ui_options.json`, and the baked `models/roadguard_pipeline.joblib` (excluding `data/RTA_Dataset.csv`), with single-thread BLAS/OpenMP/loky environment caps (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`).
  - Runs as non-root user `appuser`.
  - Launches `exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1` honoring `$PORT` for Render and forwarding `SIGTERM`.
  - Defines `HEALTHCHECK` (`--start-period=30s`) targeting `http://127.0.0.1:(PORT || 8000)/health`.
- **`.dockerignore`**: Excludes `.git/`, `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ipynb_checkpoints/`, `notebooks/`, `tests/`, `specs/`, `models/*.joblib`, `*.md`.
- **`docker-compose.yml`**: Runs service `roadguard-api` locally on `http://localhost:8000` (`ports: ["8000:8000"]`, `PORT=8000`).
- **`render.yaml`**: Render Blueprint (`type: web`, `name: roadguard-ai-triage`, `runtime: docker`, `plan: free`, `healthCheckPath: /health`, `autoDeploy: true`).

---

## 6. Acceptance Criteria

1. `pytest -q` passes 100% (all 51 preprocessing tests in `tests/test_preprocessing.py` plus comprehensive service and FastAPI endpoint tests in `tests/test_api.py`).
2. `clean-code-guard`, `test-guard`, `docs-guard`, and `debate-review --local --spec specs/roadguard_v2_fullstack.md` complete with zero unresolved `P0` or `P1` findings.
3. Docker build and container startup succeed locally (`http://localhost:8000/health` returns `200 OK` and `/` serves the Light-Mode Web UI).
