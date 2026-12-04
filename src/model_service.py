"""Thread-safe ML model lifecycle, inference, and telemetry service."""

from __future__ import annotations

import logging
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_LABELS,
    prepare_single_input,
    prepare_training_data,
)

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "roadguard_pipeline.joblib"
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "RTA_Dataset.csv"

MODEL_VERSION = "2.0.0"
MAX_BATCH_SIZE = 100
TOP_RISK_FACTORS = 5

_LOAD_EXCEPTIONS = (
    OSError,
    EOFError,
    ValueError,
    KeyError,
    AttributeError,
    ImportError,
    pickle.UnpicklingError,
)


def _build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    min_frequency=0.02,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _map_transformed_to_parent(transformed_name: str, sorted_cats: list[str]) -> str:
    if transformed_name.startswith("num__"):
        return transformed_name.removeprefix("num__")
    if transformed_name.startswith("cat__"):
        remainder = transformed_name.removeprefix("cat__")
        for parent in sorted_cats:
            if remainder.startswith(f"{parent}_"):
                return parent
    raise ValueError(f"Unrecognized transformed feature name: {transformed_name}")


def _compute_parent_importances(pipeline: Pipeline) -> list[tuple[str, float]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    sorted_cats = sorted(CATEGORICAL_FEATURES, key=len, reverse=True)
    parent_scores: dict[str, float] = {feature: 0.0 for feature in MODEL_FEATURES}
    for name, score in zip(transformed_names, importances):
        parent = _map_transformed_to_parent(str(name), sorted_cats)
        parent_scores[parent] += float(score)

    total = sum(parent_scores.values())
    if total > 0.0:
        parent_scores = {key: val / total for key, val in parent_scores.items()}

    return sorted(parent_scores.items(), key=lambda item: item[1], reverse=True)


class ModelService:
    """Manages champion model loading/training, inference, and thread-safe telemetry."""

    def __init__(
        self,
        model_path: Path | None = None,
        data_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.data_path = data_path or DEFAULT_DATA_PATH
        self._bundle: dict[str, Any] | None = None
        self._ranked_importances: list[tuple[str, float]] = []
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._total_predictions = 0
        self._total_latency_ms = 0.0
        self._class_counts: dict[str, int] = {label: 0 for label in TARGET_LABELS.values()}

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def load_or_train(self) -> None:
        """Load serialized bundle if valid, otherwise train the champion pipeline."""
        bundle: dict[str, Any] | None = None
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and "pipeline" in loaded:
                    bundle = loaded
                else:
                    LOGGER.warning("Model file %s has unexpected format; retraining.", self.model_path)
            except _LOAD_EXCEPTIONS as exc:
                LOGGER.warning("Failed to load %s (%s); falling back to training.", self.model_path, exc)

        if bundle is None:
            bundle = self._train_bundle()

        self._bundle = bundle
        self._ranked_importances = _compute_parent_importances(bundle["pipeline"])

    def _train_bundle(self) -> dict[str, Any]:
        raw_df = pd.read_csv(self.data_path)
        X, y = prepare_training_data(raw_df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        pipeline = Pipeline(
            [
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=18,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        return {
            "model_name": "Random Forest",
            "pipeline": pipeline,
            "test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "n_train_rows": int(len(X_train)),
            "n_test_rows": int(len(X_test)),
            "target_labels": TARGET_LABELS,
        }

    def _require_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            raise RuntimeError("ModelService has not been initialized; call load_or_train() first.")
        return self._bundle

    def _format_prediction(
        self,
        target_labels: dict[int, str],
        row_features: pd.Series,
        pred_class: int,
        probs_row: np.ndarray,
        latency_ms: float,
    ) -> dict[str, Any]:
        severity_label = str(target_labels[pred_class])
        probabilities = {
            str(target_labels[idx]): round(float(probs_row[idx]), 4)
            for idx in sorted(target_labels)
        }
        risk_factors = [
            {
                "feature": feature,
                "value": str(row_features[feature]),
                "importance": round(score, 4),
            }
            for feature, score in self._ranked_importances[:TOP_RISK_FACTORS]
        ]
        return {
            "predicted_class": pred_class,
            "severity_label": severity_label,
            "probabilities": probabilities,
            "risk_factors": risk_factors,
            "latency_ms": round(latency_ms, 2),
            "model_version": MODEL_VERSION,
        }

    def _record_telemetry(self, labels: list[str], total_ms: float) -> None:
        with self._lock:
            self._total_predictions += len(labels)
            self._total_latency_ms += total_ms
            for label in labels:
                self._class_counts[label] = self._class_counts.get(label, 0) + 1

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict severity class, probabilities, and top risk factors for one crash report."""
        bundle = self._require_bundle()
        pipeline: Pipeline = bundle["pipeline"]

        t0 = time.perf_counter()
        features = prepare_single_input(payload)
        pred_class = int(pipeline.predict(features)[0])
        probs_row = pipeline.predict_proba(features)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = self._format_prediction(
            bundle["target_labels"], features.iloc[0], pred_class, probs_row, latency_ms
        )
        self._record_telemetry([result["severity_label"]], latency_ms)
        return result

    def predict_batch(self, payloads: list[dict[str, Any]]) -> dict[str, Any]:
        """Predict severity across 1..100 crash reports in a single vectorized model call."""
        if not payloads or len(payloads) > MAX_BATCH_SIZE:
            raise ValueError(f"Batch size must be between 1 and {MAX_BATCH_SIZE}, got {len(payloads)}.")

        bundle = self._require_bundle()
        pipeline: Pipeline = bundle["pipeline"]

        t0 = time.perf_counter()
        batch_df = pd.concat([prepare_single_input(item) for item in payloads], ignore_index=True)
        pred_classes = pipeline.predict(batch_df)
        probs_matrix = pipeline.predict_proba(batch_df)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / len(payloads)

        predictions = [
            self._format_prediction(
                bundle["target_labels"],
                batch_df.iloc[idx],
                int(pred_classes[idx]),
                probs_matrix[idx],
                per_item_ms,
            )
            for idx in range(len(payloads))
        ]
        self._record_telemetry([p["severity_label"] for p in predictions], total_ms)
        return {
            "count": len(predictions),
            "total_latency_ms": round(total_ms, 2),
            "predictions": predictions,
        }

    def get_health(self) -> dict[str, Any]:
        """Return service readiness and active model metadata."""
        uptime = round(time.monotonic() - self._started_at, 2)
        if self._bundle is None:
            return {
                "status": "degraded",
                "model_loaded": False,
                "model_name": "unloaded",
                "model_version": MODEL_VERSION,
                "test_macro_f1": 0.0,
                "uptime_seconds": uptime,
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": str(self._bundle["model_name"]),
            "model_version": MODEL_VERSION,
            "test_macro_f1": round(float(self._bundle["test_macro_f1"]), 4),
            "uptime_seconds": uptime,
        }

    def get_stats(self) -> dict[str, Any]:
        """Return thread-safe cumulative inference telemetry and model metrics."""
        bundle = self._require_bundle()
        with self._lock:
            total = self._total_predictions
            avg_latency = round(self._total_latency_ms / total, 2) if total > 0 else 0.0
            counts_snapshot = dict(self._class_counts)
            total_snapshot = total

        return {
            "total_predictions": total_snapshot,
            "class_counts": counts_snapshot,
            "avg_latency_ms": avg_latency,
            "uptime_seconds": round(time.monotonic() - self._started_at, 2),
            "model_name": str(bundle["model_name"]),
            "test_macro_f1": round(float(bundle["test_macro_f1"]), 4),
            "test_accuracy": round(float(bundle["test_accuracy"]), 4),
        }
