# RoadGuard AI Core Package (`src/`)

## Overview
Core Python package containing stateless crash-record preprocessing (`src/preprocessing.py`), thread-safe ML lifecycle, baking, and inference (`src/model_service.py`), and the FastAPI REST API subpackage (`./api/EGM.md`).

## Interface
- `[src/preprocessing.py:TARGET_COLUMN]`, `[src/preprocessing.py:TARGET_MAP]`, `[src/preprocessing.py:TARGET_LABELS]` — Target column name and bidirectional label mappings (`0: Slight Injury`, `1: Serious Injury`, `2: Fatal Injury`).
- `[src/preprocessing.py:NUMERIC_FEATURES]`, `[src/preprocessing.py:CATEGORICAL_FEATURES]`, `[src/preprocessing.py:MODEL_FEATURES]` — Ordered 26-feature schema (`7` numeric + `19` categorical).
- `[src/preprocessing.py:clean_dataframe]` — Normalizes dirty strings (`_clean_string`: whitespace, `?` range corruption, `statioNot a Pedestrianry`, trailing `terrain and`, case normalization) and drops `SPARSE_COLUMNS + LEAKAGE_COLUMNS`.
- `[src/preprocessing.py:get_time_of_day]` and `[src/preprocessing.py:add_engineered_features]` — Derives `Hour`, `Time_of_day`, `Is_Weekend`, `Driving_experience_ord`, `Age_band_of_driver_ord`, and `High_Casualty`.
- `[src/preprocessing.py:prepare_training_data]` and `[src/preprocessing.py:prepare_single_input]` — Shared stateless entrypoints enforcing `MODEL_FEATURES` ordering for training and inference.
- `[src/model_service.py:ModelService]` — Manages `load_or_train()`, `bake_model()`, single-pass `predict_proba` inference (`predict_one()`, `predict_batch()`), `get_health()`, `get_stats()`, and per-request active `risk_factors` ranking (`_build_transformed_metadata`, `_active_risk_factors`).
- `[src/model_service.py:main]` — CLI entrypoint (`python -m src.model_service`) baking `models/roadguard_pipeline.joblib`.
- Subpackage: [API Subpackage](./api/EGM.md) — FastAPI schemas, endpoints, and frontend serving.

## Invariants
- `src/preprocessing.py` is strictly stateless (zero fit parameters, zero global mutable state) so training and inference transforms remain identical.
- `ModelService` derives `predicted_class` and `probabilities` in a single `predict_proba` call indexed via `self._class_order` / `self._class_to_col` from `pipeline.classes_`.
- `predict_batch` enforces `1 <= len(payloads) <= MAX_BATCH_SIZE` (`100`), raising `ValueError` otherwise.
- Telemetry mutations (`_total_predictions`, `_total_latency_ms`, `_class_counts`) are serialized under `threading.Lock`.

## Side Effects
- `load_or_train()` reads `models/roadguard_pipeline.joblib` (or falls back to reading `data/RTA_Dataset.csv` and training the Random Forest pipeline).
- `bake_model()` trains on `data/RTA_Dataset.csv`, creates `models/` if missing, and writes `models/roadguard_pipeline.joblib` (`compress=3`), printing summary output when run as `__main__`.

## Verification
- Run: `.venv\Scripts\python.exe -m pytest -q`
