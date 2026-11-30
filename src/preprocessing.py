"""Stateless data cleaning and feature engineering for RoadGuard AI."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "Accident_severity"
TARGET_MAP: dict[str, int] = {
    "Slight Injury": 0,
    "Serious Injury": 1,
    "Fatal injury": 2,
    "Fatal Injury": 2,
}
TARGET_LABELS: dict[int, str] = {
    0: "Slight Injury",
    1: "Serious Injury",
    2: "Fatal Injury",
}

SPARSE_COLUMNS: list[str] = [
    "Defect_of_vehicle",
    "Service_year_of_vehicle",
    "Work_of_casuality",
    "Fitness_of_casuality",
]
LEAKAGE_COLUMNS: list[str] = [
    "Casualty_severity",
    "Casualty_class",
    "Sex_of_casualty",
    "Age_band_of_casualty",
]

EXPERIENCE_MAP: dict[str, int] = {
    "Unknown": -1,
    "No Licence": 0,
    "Below 1yr": 1,
    "1-2yr": 2,
    "2-5yr": 3,
    "5-10yr": 4,
    "Above 10yr": 5,
}
AGE_BAND_MAP: dict[str, int] = {
    "Unknown": 0,
    "Under 18": 1,
    "18-30": 2,
    "31-50": 3,
    "Over 51": 4,
}
WEEKEND_DAYS: frozenset[str] = frozenset({"Saturday", "Sunday"})

NUMERIC_FEATURES: list[str] = [
    "Number_of_vehicles_involved",
    "Number_of_casualties",
    "Hour",
    "Is_Weekend",
    "Driving_experience_ord",
    "Age_band_of_driver_ord",
    "High_Casualty",
]
CATEGORICAL_FEATURES: list[str] = [
    "Day_of_week",
    "Time_of_day",
    "Sex_of_driver",
    "Educational_level",
    "Vehicle_driver_relation",
    "Type_of_vehicle",
    "Owner_of_vehicle",
    "Area_accident_occured",
    "Lanes_or_Medians",
    "Road_allignment",
    "Types_of_Junction",
    "Road_surface_type",
    "Road_surface_conditions",
    "Light_conditions",
    "Weather_conditions",
    "Type_of_collision",
    "Vehicle_movement",
    "Pedestrian_movement",
    "Cause_of_accident",
]
MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_WHITESPACE_RE = re.compile(r"\s+")
_RANGE_CORRUPTION_RE = re.compile(r"(\d)\?(\d)")
_CASE_NORMALIZATIONS: dict[str, Any] = {
    "other": "Other",
    "unknown": "Unknown",
    "na": np.nan,
}


def _clean_string(value: Any) -> Any:
    """Normalize corrupted tokens, whitespace, and sentinel casing in a raw cell."""
    if not isinstance(value, str):
        return value

    normalized = _WHITESPACE_RE.sub(" ", value.strip())
    if not normalized:
        return np.nan

    normalized = _RANGE_CORRUPTION_RE.sub(r"\1-\2", normalized)
    normalized = normalized.replace("statioNot a Pedestrianry", "stationary")
    if normalized.endswith(" terrain and"):
        normalized = normalized.removesuffix(" and")

    return _CASE_NORMALIZATIONS.get(normalized.lower(), normalized)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean string columns and drop sparse or post-accident leakage columns."""
    drop_cols = [col for col in SPARSE_COLUMNS + LEAKAGE_COLUMNS if col in df.columns]
    cleaned = df.drop(columns=drop_cols).copy()

    for col in cleaned.columns:
        series = cleaned[col]
        if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
            cleaned[col] = series.map(_clean_string)

    return cleaned


def get_time_of_day(hour: Any) -> str:
    """Bucket an hour-of-day (0-23) into a coarse time-of-day label."""
    if pd.isna(hour):
        return "Unknown"

    hour_val = float(hour)
    if 5 <= hour_val < 12:
        return "Morning"
    if 12 <= hour_val < 17:
        return "Afternoon"
    if 17 <= hour_val < 21:
        return "Evening"
    return "Night"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive temporal, ordinal, and high-casualty features without fitting state."""
    featured = df.copy()

    if "Hour" not in featured.columns and "Time" in featured.columns:
        parsed_time = pd.to_datetime(featured["Time"], format="%H:%M:%S", errors="coerce")
        featured["Hour"] = parsed_time.dt.hour
    elif "Hour" in featured.columns:
        featured["Hour"] = pd.to_numeric(featured["Hour"], errors="coerce")

    if "Hour" in featured.columns:
        featured["Time_of_day"] = featured["Hour"].map(get_time_of_day)

    if "Day_of_week" in featured.columns:
        featured["Is_Weekend"] = featured["Day_of_week"].isin(WEEKEND_DAYS).astype(int)

    if "Driving_experience" in featured.columns:
        featured["Driving_experience_ord"] = (
            featured["Driving_experience"].map(EXPERIENCE_MAP).fillna(-1).astype(int)
        )

    if "Age_band_of_driver" in featured.columns:
        featured["Age_band_of_driver_ord"] = (
            featured["Age_band_of_driver"].map(AGE_BAND_MAP).fillna(0).astype(int)
        )

    for count_col in ("Number_of_vehicles_involved", "Number_of_casualties"):
        if count_col in featured.columns:
            featured[count_col] = pd.to_numeric(featured[count_col], errors="coerce")

    if "Number_of_casualties" in featured.columns:
        featured["High_Casualty"] = (featured["Number_of_casualties"] >= 3).astype(int)

    return featured


def _select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    missing_features = [col for col in MODEL_FEATURES if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required model features: {missing_features}")
    return df[MODEL_FEATURES].copy()


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate target labels and transform raw accident records into model features."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing required target column: {TARGET_COLUMN}")

    cleaned = clean_dataframe(df)
    target = cleaned[TARGET_COLUMN].map(TARGET_MAP)
    if target.isna().any():
        invalid_mask = target.isna()
        unrecognized = cleaned.loc[invalid_mask, TARGET_COLUMN].unique().tolist()
        raise ValueError(f"Unrecognized values in {TARGET_COLUMN}: {unrecognized}")

    featured = add_engineered_features(cleaned)
    features = _select_model_features(featured)
    return features, target.astype(int)


def prepare_single_input(user_input: Mapping[str, Any]) -> pd.DataFrame:
    """Validate and transform a single inference input mapping into a 1-row DataFrame."""
    raw_row = pd.DataFrame([dict(user_input)])
    cleaned = clean_dataframe(raw_row)
    featured = add_engineered_features(cleaned)
    return _select_model_features(featured)
