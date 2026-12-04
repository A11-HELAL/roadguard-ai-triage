"""FastAPI application serving RoadGuard AI inference, telemetry, and static UI."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    CrashReportInput,
    HealthResponse,
    OptionsResponse,
    PredictionResponse,
    StatsResponse,
)
from src.model_service import ModelService

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UI_OPTIONS_PATH = REPO_ROOT / "models" / "ui_options.json"
FRONTEND_DIR = REPO_ROOT / "frontend"
FRONTEND_INDEX = FRONTEND_DIR / "index.html"

TEAM_MEMBERS: list[str] = [
    "Ahmed Saad Helal",
    "Mohamed Abo El-Hagag",
    "Sherif Abdel-Moaty",
    "Mostafa Mahmoud",
    "Sameh Essam",
    "Hassan Abdel-Magid",
]

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "low_risk": {
        "Day_of_week": "Wednesday",
        "Hour": 10,
        "Sex_of_driver": "Male",
        "Educational_level": "High school",
        "Vehicle_driver_relation": "Employee",
        "Driving_experience": "5-10yr",
        "Age_band_of_driver": "31-50",
        "Type_of_vehicle": "Automobile",
        "Owner_of_vehicle": "Owner",
        "Area_accident_occured": "Office areas",
        "Lanes_or_Medians": "Double carriageway (median)",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Dry",
        "Light_conditions": "Daylight",
        "Weather_conditions": "Normal",
        "Type_of_collision": "Collision with roadside-parked vehicles",
        "Number_of_vehicles_involved": 2,
        "Number_of_casualties": 1,
        "Vehicle_movement": "Going straight",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "No distancing",
    },
    "high_risk": {
        "Day_of_week": "Sunday",
        "Hour": 23,
        "Sex_of_driver": "Male",
        "Educational_level": "Elementary school",
        "Vehicle_driver_relation": "Employee",
        "Driving_experience": "1-2yr",
        "Age_band_of_driver": "18-30",
        "Type_of_vehicle": "Public (13-45 seats)",
        "Owner_of_vehicle": "Owner",
        "Area_accident_occured": "Outside rural areas",
        "Lanes_or_Medians": "Undivided Two way",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Wet or damp",
        "Light_conditions": "Darkness - no lighting",
        "Weather_conditions": "Raining",
        "Type_of_collision": "Rollover",
        "Number_of_vehicles_involved": 2,
        "Number_of_casualties": 4,
        "Vehicle_movement": "Turnover",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "Overspeed",
    },
}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load or train the ML pipeline once on startup and cache UI options."""
    service = ModelService()
    service.load_or_train()
    application.state.model_service = service
    application.state.ui_options = json.loads(UI_OPTIONS_PATH.read_text(encoding="utf-8"))
    yield


app = FastAPI(
    title="RoadGuard AI — Road Accident Severity Triage API",
    version="2.0.0",
    description="REST API and Web UI for post-crash emergency severity triage.",
    lifespan=lifespan,
)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def _get_service(request: Request) -> ModelService:
    service: ModelService | None = getattr(request.app.state, "model_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model service is not ready.")
    return service


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    """Return service readiness and loaded model metadata."""
    service = _get_service(request)
    return HealthResponse(**service.get_health())


@app.get("/api/v1/options", response_model=OptionsResponse, tags=["Metadata"])
def get_options(request: Request) -> OptionsResponse:
    """Return dropdown options, demo presets, and project team roster."""
    ui_options: dict[str, list[str]] | None = getattr(request.app.state, "ui_options", None)
    if ui_options is None:
        raise HTTPException(status_code=500, detail="UI options failed to load.")
    return OptionsResponse(
        options=ui_options,
        demo_presets=DEMO_PRESETS,
        team_members=TEAM_MEMBERS,
    )


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(payload: CrashReportInput, request: Request) -> PredictionResponse:
    """Run severity prediction for a single crash report."""
    service = _get_service(request)
    try:
        prediction = service.predict_one(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(**prediction)


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    """Run severity prediction across 1 to 100 crash reports."""
    service = _get_service(request)
    try:
        batch_result = service.predict_batch([item.model_dump() for item in payload.items])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BatchPredictResponse(**batch_result)


@app.get("/api/v1/stats", response_model=StatsResponse, tags=["Telemetry"])
def get_stats(request: Request) -> StatsResponse:
    """Return cumulative inference counts, latency metrics, and held-out accuracy."""
    service = _get_service(request)
    return StatsResponse(**service.get_stats())


@app.get("/", include_in_schema=False)
def root() -> Any:
    """Serve the frontend application when built, otherwise return API discovery links."""
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX, media_type="text/html")
    return {
        "message": "RoadGuard AI v2.0 API is running.",
        "docs": "/docs",
        "health": "/health",
    }
