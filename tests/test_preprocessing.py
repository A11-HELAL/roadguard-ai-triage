"""Unit and integration tests for src.preprocessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES,
    SPARSE_COLUMNS,
    _clean_string,
    add_engineered_features,
    clean_dataframe,
    get_time_of_day,
    prepare_single_input,
    prepare_training_data,
)

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "RTA_Dataset.csv"


def _build_valid_input(**overrides: Any) -> dict[str, Any]:
    """Build a complete raw inference payload with deterministic defaults."""
    payload: dict[str, Any] = {
        "Day_of_week": "Monday",
        "Hour": 9,
        "Sex_of_driver": "Male",
        "Educational_level": "High school",
        "Vehicle_driver_relation": "Employee",
        "Type_of_vehicle": "Automobile",
        "Owner_of_vehicle": "Owner",
        "Area_accident_occured": "Residential areas",
        "Lanes_or_Medians": "Undivided Two way",
        "Road_allignment": "Tangent road with flat terrain",
        "Types_of_Junction": "No junction",
        "Road_surface_type": "Asphalt roads",
        "Road_surface_conditions": "Dry",
        "Light_conditions": "Daylight",
        "Weather_conditions": "Normal",
        "Type_of_collision": "Vehicle with vehicle collision",
        "Vehicle_movement": "Going straight",
        "Pedestrian_movement": "Not a Pedestrian",
        "Cause_of_accident": "No distancing",
        "Number_of_vehicles_involved": 2,
        "Number_of_casualties": 1,
        "Driving_experience": "2-5yr",
        "Age_band_of_driver": "18-30",
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("  Recreational areas  ", "Recreational areas"),
        (" Industrial   areas ", "Industrial areas"),
        ("Lorry (11?40Q)", "Lorry (11-40Q)"),
        ("Public (13?45 seats)", "Public (13-45 seats)"),
        ("other", "Other"),
        ("unknown", "Unknown"),
        (
            "Crossing from offside - masked by  parked or statioNot a Pedestrianry vehicle",
            "Crossing from offside - masked by parked or stationary vehicle",
        ),
        (
            "In carriageway, statioNot a Pedestrianry - not crossing  (standing or playing) - masked by parked or statioNot a Pedestrianry vehicle",
            "In carriageway, stationary - not crossing (standing or playing) - masked by parked or stationary vehicle",
        ),
        (
            "Tangent road with mountainous terrain and",
            "Tangent road with mountainous terrain",
        ),
    ],
)
def test_clean_string_normalizes_dirty_values(raw_value: str, expected: str) -> None:
    assert _clean_string(raw_value) == expected


@pytest.mark.parametrize("raw_value", ["", "   ", "\t\n", "na", "NA", "  na  "])
def test_clean_string_converts_blank_and_na_sentinels_to_nan(raw_value: str) -> None:
    assert pd.isna(_clean_string(raw_value))


@pytest.mark.parametrize("raw_value", [None, np.nan, 42, 3.5])
def test_clean_string_preserves_non_string_values(raw_value: Any) -> None:
    cleaned = _clean_string(raw_value)
    if raw_value is None:
        assert cleaned is None
    elif isinstance(raw_value, float) and np.isnan(raw_value):
        assert np.isnan(cleaned)
    else:
        assert cleaned == raw_value


def test_clean_dataframe_drops_sparse_and_leakage_columns_and_cleans_strings() -> None:
    raw = pd.DataFrame(
        [
            {
                "Area_accident_occured": "  Recreational areas ",
                "Type_of_vehicle": "Lorry (11?40Q)",
                "Lanes_or_Medians": "other",
                "Pedestrian_movement": "In carriageway, statioNot a Pedestrianry - not crossing",
                "Road_allignment": "Tangent road with mountainous terrain and",
                "Number_of_casualties": 2,
                "Defect_of_vehicle": "No defect",
                "Service_year_of_vehicle": "1-2yr",
                "Work_of_casuality": "Driver",
                "Fitness_of_casuality": "Normal",
                "Casualty_severity": "3",
                "Casualty_class": "Driver or rider",
                "Sex_of_casualty": "Male",
                "Age_band_of_casualty": "18-30",
            }
        ]
    )

    cleaned = clean_dataframe(raw)

    assert all(col not in cleaned.columns for col in SPARSE_COLUMNS + LEAKAGE_COLUMNS)
    assert cleaned.loc[0, "Area_accident_occured"] == "Recreational areas"
    assert cleaned.loc[0, "Type_of_vehicle"] == "Lorry (11-40Q)"
    assert cleaned.loc[0, "Lanes_or_Medians"] == "Other"
    assert cleaned.loc[0, "Pedestrian_movement"] == "In carriageway, stationary - not crossing"
    assert cleaned.loc[0, "Road_allignment"] == "Tangent road with mountainous terrain"
    assert cleaned.loc[0, "Number_of_casualties"] == 2
    assert "Defect_of_vehicle" in raw.columns


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (np.nan, "Unknown"),
        (None, "Unknown"),
        (0, "Night"),
        (4, "Night"),
        (5, "Morning"),
        (11, "Morning"),
        (12, "Afternoon"),
        (16, "Afternoon"),
        (17, "Evening"),
        (20, "Evening"),
        (21, "Night"),
        (23, "Night"),
    ],
)
def test_get_time_of_day_maps_boundaries_and_missing_hours(hour: Any, expected: str) -> None:
    assert get_time_of_day(hour) == expected


@pytest.mark.parametrize(
    ("age_band", "experience", "expected_age_ord", "expected_exp_ord"),
    [
        ("Unknown", "Unknown", 0, -1),
        ("18-30", "No Licence", 2, 0),
        (np.nan, np.nan, 0, -1),
        ("Under 18", "Below 1yr", 1, 1),
        ("Over 51", "Above 10yr", 4, 5),
    ],
)
def test_add_engineered_features_keeps_unknown_distinct_from_known_ordinals(
    age_band: Any,
    experience: Any,
    expected_age_ord: int,
    expected_exp_ord: int,
) -> None:
    df = pd.DataFrame(
        [
            {
                "Time": "14:15:00",
                "Day_of_week": "Friday",
                "Age_band_of_driver": age_band,
                "Driving_experience": experience,
                "Number_of_vehicles_involved": 2,
                "Number_of_casualties": 1,
            }
        ]
    )

    featured = add_engineered_features(df)

    assert featured.loc[0, "Age_band_of_driver_ord"] == expected_age_ord
    assert featured.loc[0, "Driving_experience_ord"] == expected_exp_ord


@pytest.mark.parametrize(
    ("overrides", "expected_weekend", "expected_high_casualty", "expected_hour", "expected_tod"),
    [
        (
            {
                "Day_of_week": "Saturday",
                "Number_of_casualties": 3,
                "Time": "18:45:00",
                "Lanes_or_Medians": "other",
                "Area_accident_occured": "  Recreational areas ",
                "Driving_experience": "unknown",
                "Age_band_of_driver": "Unknown",
            },
            1,
            1,
            18,
            "Evening",
        ),
        (
            {
                "Day_of_week": "Sunday",
                "Number_of_casualties": 5,
                "Hour": 22,
            },
            1,
            1,
            22,
            "Night",
        ),
        (
            {
                "Day_of_week": "Wednesday",
                "Number_of_casualties": 2,
                "Hour": 13,
            },
            0,
            0,
            13,
            "Afternoon",
        ),
    ],
)
def test_prepare_single_input_orders_columns_and_computes_engineered_features(
    overrides: dict[str, Any],
    expected_weekend: int,
    expected_high_casualty: int,
    expected_hour: int,
    expected_tod: str,
) -> None:
    payload = _build_valid_input(**overrides)
    if "Time" in overrides:
        payload.pop("Hour", None)

    prepared = prepare_single_input(payload)

    assert prepared.shape == (1, len(MODEL_FEATURES))
    assert list(prepared.columns) == MODEL_FEATURES
    assert prepared.loc[0, "Is_Weekend"] == expected_weekend
    assert prepared.loc[0, "High_Casualty"] == expected_high_casualty
    assert prepared.loc[0, "Hour"] == expected_hour
    assert prepared.loc[0, "Time_of_day"] == expected_tod

    if "Lanes_or_Medians" in overrides:
        assert prepared.loc[0, "Lanes_or_Medians"] == "Other"
        assert prepared.loc[0, "Area_accident_occured"] == "Recreational areas"
        assert prepared.loc[0, "Driving_experience_ord"] == -1
        assert prepared.loc[0, "Age_band_of_driver_ord"] == 0


@pytest.mark.parametrize(
    "missing_field",
    [
        "Cause_of_accident",
        "Day_of_week",
        "Hour",
        "Driving_experience",
        "Age_band_of_driver",
        "Number_of_casualties",
    ],
)
def test_prepare_single_input_missing_required_field_raises_value_error(
    missing_field: str,
) -> None:
    payload = _build_valid_input()
    payload.pop(missing_field)

    with pytest.raises(ValueError, match="Missing required model features"):
        prepare_single_input(payload)


def test_prepare_training_data_missing_target_column_raises_value_error() -> None:
    df = pd.DataFrame([_build_valid_input()])

    with pytest.raises(ValueError, match="Missing required target column"):
        prepare_training_data(df)


@pytest.mark.parametrize("bad_target", ["Minor Injury", np.nan, ""])
def test_prepare_training_data_unrecognized_target_raises_value_error(bad_target: Any) -> None:
    payload = _build_valid_input(Accident_severity=bad_target)
    df = pd.DataFrame([payload])

    with pytest.raises(ValueError, match="Unrecognized values in Accident_severity"):
        prepare_training_data(df)


def test_prepare_training_data_full_rta_dataset_integration() -> None:
    raw_df = pd.read_csv(DATASET_PATH)

    X, y = prepare_training_data(raw_df)

    assert len(X) == 12316
    assert len(y) == 12316
    assert list(X.columns) == MODEL_FEATURES
    assert set(y.unique()) == {0, 1, 2}
    assert not any(col in X.columns for col in SPARSE_COLUMNS + LEAKAGE_COLUMNS)

    for col in CATEGORICAL_FEATURES:
        unique_values = X[col].dropna().unique().tolist()
        for text in unique_values:
            assert "statioNot" not in text
            assert not re.search(r"\d\?\d", text)
            assert text != "other"
            assert text != "unknown"
            assert text != "na"
            assert text == text.strip()
            assert "  " not in text
            assert not text.endswith(" terrain and")
