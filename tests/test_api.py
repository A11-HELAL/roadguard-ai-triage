"""Integration and validation tests for FastAPI endpoints and ModelService."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.main import DEMO_PRESETS, TEAM_MEMBERS, app
from src.api.schemas import CrashReportInput
from src.model_service import MODEL_VERSION, ModelService
from src.preprocessing import MODEL_FEATURES, TARGET_LABELS


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Run FastAPI lifespan once across the module's API integration tests."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_returns_loaded_champion_metadata(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "Random Forest"
    assert body["model_version"] == MODEL_VERSION
    assert body["test_macro_f1"] > 0.5
    assert body["uptime_seconds"] >= 0


def test_options_endpoint_returns_dropdowns_presets_and_team(client: TestClient) -> None:
    response = client.get("/api/v1/options")
    assert response.status_code == 200

    body = response.json()
    options = body["options"]
    presets = body["demo_presets"]
    team = body["team_members"]

    assert len(options) == 20
    assert set(presets.keys()) == {"low_risk", "high_risk"}
    assert team == TEAM_MEMBERS
    assert len(team) == 6

    for preset in presets.values():
        for field, allowed in options.items():
            assert preset[field] in allowed


def test_root_endpoint_serves_html_frontend_and_static_assets(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers.get("content-type", "")
    assert "RoadGuard AI" in root_resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers.get("content-type", "")

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers.get("content-type", "")


@pytest.mark.parametrize("preset_name", ["low_risk", "high_risk"])
def test_predict_presets_return_valid_probabilities_and_risk_factors(
    client: TestClient,
    preset_name: str,
) -> None:
    response = client.post("/api/v1/predict", json=DEMO_PRESETS[preset_name])
    assert response.status_code == 200

    body = response.json()
    assert body["predicted_class"] in {0, 1, 2}
    assert body["severity_label"] == TARGET_LABELS[body["predicted_class"]]
    assert set(body["probabilities"].keys()) == set(TARGET_LABELS.values())
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert len(body["risk_factors"]) == 5
    assert all(rf["feature"] in MODEL_FEATURES for rf in body["risk_factors"])
    assert body["latency_ms"] > 0
    assert body["model_version"] == MODEL_VERSION


def test_predict_normalizes_dirty_strings_consistently(client: TestClient) -> None:
    clean_payload = dict(DEMO_PRESETS["low_risk"])
    clean_payload["Area_accident_occured"] = "Office areas"
    clean_payload["Lanes_or_Medians"] = "Other"

    dirty_payload = dict(DEMO_PRESETS["low_risk"])
    dirty_payload["Area_accident_occured"] = "  Office   areas "
    dirty_payload["Lanes_or_Medians"] = "other"

    clean_resp = client.post("/api/v1/predict", json=clean_payload)
    dirty_resp = client.post("/api/v1/predict", json=dirty_payload)

    assert clean_resp.status_code == 200
    assert dirty_resp.status_code == 200
    assert dirty_resp.json()["predicted_class"] == clean_resp.json()["predicted_class"]
    assert dirty_resp.json()["probabilities"] == clean_resp.json()["probabilities"]


@pytest.mark.parametrize(
    ("overrides", "remove_key"),
    [
        ({}, "Cause_of_accident"),
        ({"unexpected_extra_field": "should_fail"}, None),
        ({"Hour": 25}, None),
        ({"Hour": -1}, None),
        ({"Number_of_casualties": 0}, None),
        ({"Number_of_vehicles_involved": 21}, None),
        ({"Area_accident_occured": "   "}, None),
        ({"Day_of_week": ""}, None),
        ({"Hour": True}, None),
        ({"Number_of_casualties": False}, None),
    ],
    ids=[
        "missing_required_field",
        "unexpected_extra_field",
        "hour_above_max",
        "hour_below_min",
        "zero_casualties",
        "excess_vehicles",
        "blank_whitespace_string",
        "empty_string",
        "boolean_hour",
        "boolean_casualties",
    ],
)
def test_predict_invalid_payload_returns_422(
    client: TestClient,
    overrides: dict[str, Any],
    remove_key: str | None,
) -> None:
    payload = dict(DEMO_PRESETS["low_risk"])
    if remove_key is not None:
        payload.pop(remove_key)
    payload.update(overrides)

    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


def test_predict_batch_valid_items_returns_predictions(client: TestClient) -> None:
    batch_payload = {"items": [DEMO_PRESETS["low_risk"], DEMO_PRESETS["high_risk"]]}
    response = client.post("/api/v1/predict/batch", json=batch_payload)
    assert response.status_code == 200

    body = response.json()
    assert body["count"] == 2
    assert body["total_latency_ms"] >= 0
    assert len(body["predictions"]) == 2
    for pred in body["predictions"]:
        assert pred["predicted_class"] in {0, 1, 2}
        assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
        assert len(pred["risk_factors"]) == 5


@pytest.mark.parametrize("item_count", [0, 101])
def test_predict_batch_invalid_size_returns_422(client: TestClient, item_count: int) -> None:
    batch_payload = {"items": [DEMO_PRESETS["low_risk"]] * item_count}
    response = client.post("/api/v1/predict/batch", json=batch_payload)
    assert response.status_code == 422


def test_stats_endpoint_increments_telemetry_after_prediction(client: TestClient) -> None:
    before = client.get("/api/v1/stats").json()

    pred_resp = client.post("/api/v1/predict", json=DEMO_PRESETS["high_risk"])
    assert pred_resp.status_code == 200
    label = pred_resp.json()["severity_label"]

    after_resp = client.get("/api/v1/stats")
    assert after_resp.status_code == 200
    after = after_resp.json()

    assert after["total_predictions"] == before["total_predictions"] + 1
    assert after["class_counts"][label] == before["class_counts"][label] + 1
    assert after["avg_latency_ms"] >= 0
    assert after["model_name"] == "Random Forest"
    assert after["test_macro_f1"] > 0.5
    assert after["test_accuracy"] > 0.7


def test_model_service_trains_fallback_when_model_file_missing(tmp_path: Path) -> None:
    service = ModelService(model_path=tmp_path / "missing.joblib")
    service.load_or_train()

    assert service.is_loaded
    assert service._bundle is not None
    assert service._bundle["pipeline"].named_steps["classifier"].n_jobs == 1
    health = service.get_health()
    assert round(health["test_macro_f1"], 4) == 0.5383

    pred = service.predict_one(DEMO_PRESETS["high_risk"])
    assert pred["predicted_class"] in {0, 1, 2}
    assert len(pred["risk_factors"]) == 5


@pytest.mark.parametrize("bad_size", [0, 101])
def test_model_service_predict_batch_invalid_size_raises_value_error(bad_size: int) -> None:
    service = ModelService()
    with pytest.raises(ValueError, match="Batch size must be between 1 and 100"):
        service.predict_batch([DEMO_PRESETS["low_risk"]] * bad_size)


def test_predict_one_and_batch_match_after_single_pass_optimization(client: TestClient) -> None:
    single_low = client.post("/api/v1/predict", json=DEMO_PRESETS["low_risk"]).json()
    single_high = client.post("/api/v1/predict", json=DEMO_PRESETS["high_risk"]).json()
    batch = client.post(
        "/api/v1/predict/batch",
        json={"items": [DEMO_PRESETS["low_risk"], DEMO_PRESETS["high_risk"]]},
    ).json()

    assert batch["count"] == 2
    for single, item in zip((single_low, single_high), batch["predictions"]):
        assert item["predicted_class"] == single["predicted_class"]
        assert item["severity_label"] == single["severity_label"]
        assert item["probabilities"] == single["probabilities"]
        assert item["risk_factors"] == single["risk_factors"]
        top_label = max(item["probabilities"], key=item["probabilities"].get)
        assert item["severity_label"] == top_label


def test_model_service_bake_model_persists_and_reloads(tmp_path: Path) -> None:
    baked_path = tmp_path / "models" / "roadguard_pipeline.joblib"
    baker = ModelService(model_path=baked_path)
    baked_bundle = baker.bake_model()

    assert baked_path.exists()
    assert round(baked_bundle["test_macro_f1"], 4) == 0.5383

    loader = ModelService(model_path=baked_path)
    loader.load_or_train()
    assert loader.is_loaded
    assert loader._bundle is not None
    assert loader._bundle["pipeline"].named_steps["classifier"].n_jobs == 1
    assert loader.predict_one(DEMO_PRESETS["high_risk"])["predicted_class"] == (
        baker.predict_one(DEMO_PRESETS["high_risk"])["predicted_class"]
    )


def test_crash_report_input_trims_string_fields() -> None:
    payload = dict(DEMO_PRESETS["low_risk"])
    payload["Area_accident_occured"] = "  Office areas  "
    payload["Cause_of_accident"] = "\tNo distancing\n"

    validated = CrashReportInput(**payload)
    assert validated.Area_accident_occured == "Office areas"
    assert validated.Cause_of_accident == "No distancing"


def test_predict_per_request_active_risk_factors_and_na_handling(client: TestClient) -> None:
    na_payload = dict(DEMO_PRESETS["low_risk"])
    na_payload["Day_of_week"] = "na"
    na_payload["Cause_of_accident"] = "na"
    na_payload["Type_of_vehicle"] = "na"
    na_payload["Area_accident_occured"] = "na"

    na_resp = client.post("/api/v1/predict", json=na_payload)
    assert na_resp.status_code == 200
    na_factors = na_resp.json()["risk_factors"]
    assert len(na_factors) == 5
    assert all(rf["feature"] in MODEL_FEATURES for rf in na_factors)
    assert all(rf["value"] != "nan" for rf in na_factors)

    low_factors = client.post("/api/v1/predict", json=DEMO_PRESETS["low_risk"]).json()["risk_factors"]
    high_factors = client.post("/api/v1/predict", json=DEMO_PRESETS["high_risk"]).json()["risk_factors"]
    assert low_factors != high_factors
