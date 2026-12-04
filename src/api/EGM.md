# RoadGuard AI API

## Overview
FastAPI HTTP boundary (`src/api/`) that validates crash report payloads with Pydantic v2, manages model lifecycle on startup, exposes REST inference and telemetry endpoints, and serves the static Light-Mode Web UI.

## Interface
- `[src/api/main.py:app]` — FastAPI instance configured with `lifespan`, `/static` mount when `FRONTEND_DIR.is_dir()`, and API endpoints.
- `[src/api/main.py:lifespan]` — Async startup/shutdown context manager initializing `ModelService.load_or_train()` and reading `models/ui_options.json` into `app.state`.
- `[src/api/main.py:health]` — `GET /health` returning `HealthResponse` (`503` if model service is unloaded).
- `[src/api/main.py:get_options]` — `GET /api/v1/options` returning `OptionsResponse` (`options`, `demo_presets`, `team_members`; `500` if `ui_options` is missing).
- `[src/api/main.py:predict]` — `POST /api/v1/predict` validating `CrashReportInput` and returning `PredictionResponse` (`422` on domain `ValueError` or schema errors).
- `[src/api/main.py:predict_batch]` — `POST /api/v1/predict/batch` validating `BatchPredictRequest` and returning `BatchPredictResponse` (`422` on domain `ValueError` or schema errors).
- `[src/api/main.py:get_stats]` — `GET /api/v1/stats` returning `StatsResponse` telemetry snapshot.
- `[src/api/main.py:root]` — `GET /` returning `FileResponse(FRONTEND_INDEX, media_type="text/html")` when present, or discovery JSON otherwise.
- `[src/api/schemas.py:CrashReportInput]` — Strict Pydantic v2 model (`extra="forbid"`, 23 fields: bounded `Hour` `0..23`, `Number_of_vehicles_involved` `1..20`, `Number_of_casualties` `1..20`, and 20 `NonEmptyStr` fields).
- `[src/api/schemas.py:BatchPredictRequest]` — Strict wrapper (`extra="forbid"`) enforcing `1 <= len(items) <= 100`.
- `[src/api/schemas.py:PredictionResponse]`, `[src/api/schemas.py:RiskFactor]`, `[src/api/schemas.py:BatchPredictResponse]`, `[src/api/schemas.py:HealthResponse]`, `[src/api/schemas.py:StatsResponse]`, `[src/api/schemas.py:OptionsResponse]` — Typed response schemas.
- `[src/api/main.py:DEMO_PRESETS]` and `[src/api/main.py:TEAM_MEMBERS]` — Verified demo payloads (`low_risk`, `high_risk`) and 6 team member names.

## Invariants
- `CrashReportInput` and `BatchPredictRequest` forbid extra unexpected keys (`ConfigDict(extra="forbid")`) and reject whitespace-only strings (`_require_non_blank`).
- `/health`, `/api/v1/predict`, `/api/v1/predict/batch`, and `/api/v1/stats` require an initialized, loaded `ModelService` on `app.state.model_service` (`_get_service` raises `HTTPException(503)` otherwise).
- Static frontend files mount at `/static` (never `/`) so API routes, `/health`, and `/docs` are never shadowed.

## Side Effects
- Reads `models/ui_options.json` and loads/trains the model bundle into memory during `lifespan` startup.
- Serves `frontend/index.html` and static assets from `frontend/` on disk.
- Inference endpoints mutate `ModelService` in-memory telemetry counters via `predict_one` and `predict_batch`.

## Verification
- Run: `.venv\Scripts\python.exe -m pytest -q`
