"""Strict Pydantic v2 request and response schemas for RoadGuard AI API."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt


def _require_non_blank(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        raise ValueError("Value must not be empty or whitespace-only.")
    return stripped


NonEmptyStr = Annotated[str, AfterValidator(_require_non_blank)]


class CrashReportInput(BaseModel):
    """Validated pre-triage crash report payload matching training features."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Day_of_week": "Saturday",
                "Hour": 22,
                "Sex_of_driver": "Male",
                "Educational_level": "Junior high school",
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
            }
        },
    )

    Day_of_week: NonEmptyStr = Field(..., min_length=1)
    Hour: StrictInt = Field(..., ge=0, le=23)
    Sex_of_driver: NonEmptyStr = Field(..., min_length=1)
    Educational_level: NonEmptyStr = Field(..., min_length=1)
    Vehicle_driver_relation: NonEmptyStr = Field(..., min_length=1)
    Driving_experience: NonEmptyStr = Field(..., min_length=1)
    Age_band_of_driver: NonEmptyStr = Field(..., min_length=1)
    Type_of_vehicle: NonEmptyStr = Field(..., min_length=1)
    Owner_of_vehicle: NonEmptyStr = Field(..., min_length=1)
    Area_accident_occured: NonEmptyStr = Field(..., min_length=1)
    Lanes_or_Medians: NonEmptyStr = Field(..., min_length=1)
    Road_allignment: NonEmptyStr = Field(..., min_length=1)
    Types_of_Junction: NonEmptyStr = Field(..., min_length=1)
    Road_surface_type: NonEmptyStr = Field(..., min_length=1)
    Road_surface_conditions: NonEmptyStr = Field(..., min_length=1)
    Light_conditions: NonEmptyStr = Field(..., min_length=1)
    Weather_conditions: NonEmptyStr = Field(..., min_length=1)
    Type_of_collision: NonEmptyStr = Field(..., min_length=1)
    Number_of_vehicles_involved: StrictInt = Field(..., ge=1, le=20)
    Number_of_casualties: StrictInt = Field(..., ge=1, le=20)
    Vehicle_movement: NonEmptyStr = Field(..., min_length=1)
    Pedestrian_movement: NonEmptyStr = Field(..., min_length=1)
    Cause_of_accident: NonEmptyStr = Field(..., min_length=1)


class RiskFactor(BaseModel):
    """Top contributing crash attribute derived from Random Forest feature importance."""

    feature: str
    value: str
    importance: float


class PredictionResponse(BaseModel):
    """Single crash severity prediction with calibrated probabilities and risk factors."""

    predicted_class: int
    severity_label: str
    probabilities: dict[str, float]
    risk_factors: list[RiskFactor]
    latency_ms: float
    model_version: str


class BatchPredictRequest(BaseModel):
    """Batch prediction payload capped at 100 crash reports per request."""

    model_config = ConfigDict(extra="forbid")

    items: list[CrashReportInput] = Field(..., min_length=1, max_length=100)


class BatchPredictResponse(BaseModel):
    """Batch prediction summary and per-item results."""

    count: int
    total_latency_ms: float
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Readiness probe payload for Render and container health checks."""

    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    test_macro_f1: float
    uptime_seconds: float


class StatsResponse(BaseModel):
    """In-memory runtime telemetry and held-out evaluation metrics."""

    total_predictions: int
    class_counts: dict[str, int]
    avg_latency_ms: float
    uptime_seconds: float
    model_name: str
    test_macro_f1: float
    test_accuracy: float


class OptionsResponse(BaseModel):
    """UI dropdown choices, quick demo presets, and project team roster."""

    options: dict[str, list[str]]
    demo_presets: dict[str, dict[str, Any]]
    team_members: list[str]
