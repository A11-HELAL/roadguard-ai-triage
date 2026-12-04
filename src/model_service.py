"""Thread-safe ML model lifecycle, inference, and telemetry service."""

from __future__ import annotations

import logging
import pickle
import threading
import time
import zlib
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

_REQUIRED_BUNDLE_KEYS = frozenset(
    {"model_name", "pipeline", "test_macro_f1", "test_accuracy", "target_labels"}
)

_LOAD_EXCEPTIONS = (
    OSError,
    EOFError,
    ValueError,
    KeyError,
    AttributeError,
    ImportError,
    TypeError,
    zlib.error,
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


def _build_transformed_metadata(pipeline: Pipeline) -> list[tuple[bool, str, float]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    sorted_cats = sorted(CATEGORICAL_FEATURES, key=len, reverse=True)

    metadata: list[tuple[bool, str, float]] = []
    for name, score in zip(transformed_names, importances):
        name_str = str(name)
        is_numeric = name_str.startswith("num__")
        parent = _map_transformed_to_parent(name_str, sorted_cats)
        metadata.append((is_numeric, parent, float(score)))
    return metadata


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
        self._class_order: list[int] = []
        self._class_to_col: dict[int, int] = {}
        self._transformed_meta: list[tuple[bool, str, float]] = []
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._total_predictions = 0
        self._total_latency_ms = 0.0
        self._class_counts: dict[str, int] = {label: 0 for label in TARGET_LABELS.values()}

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._bundle is not None

    def _set_bundle(self, bundle: dict[str, Any]) -> None:
        pipeline: Pipeline = bundle["pipeline"]
        target_labels: dict[int, str] = bundle["target_labels"]
        classes = [int(cls) for cls in pipeline.classes_]
        expected_keys = {int(key) for key in target_labels}
        if set(classes) != expected_keys:
            raise ValueError(
                f"Pipeline classes {classes} do not match target_labels keys {sorted(expected_keys)}."
            )

        pipeline.named_steps["classifier"].n_jobs = 1
        class_to_col = {cls: idx for idx, cls in enumerate(classes)}
        transformed_meta = _build_transformed_metadata(pipeline)

        with self._lock:
            self._class_order = classes
            self._class_to_col = class_to_col
            self._transformed_meta = transformed_meta
            self._bundle = bundle

    def load_or_train(self) -> None:
        """Load serialized bundle if valid, otherwise train the champion pipeline."""
        bundle: dict[str, Any] | None = None
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and _REQUIRED_BUNDLE_KEYS.issubset(loaded):
                    bundle = loaded
                else:
                    LOGGER.warning("Model file %s has unexpected format; retraining.", self.model_path)
            except _LOAD_EXCEPTIONS as exc:
                LOGGER.warning("Failed to load %s (%s); falling back to training.", self.model_path, exc)

        if bundle is None:
            bundle = self._train_bundle()

        self._set_bundle(bundle)

    def bake_model(self) -> dict[str, Any]:
        """Train the champion pipeline and persist it to self.model_path."""
        bundle = self._train_bundle()
        self._set_bundle(bundle)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, self.model_path, compress=3)
        return bundle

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
        with self._lock:
            bundle = self._bundle
        if bundle is None:
            raise RuntimeError("ModelService has not been initialized; call load_or_train() first.")
        return bundle

    def _active_risk_factors(
        self,
        row_features: pd.Series,
        transformed_row: np.ndarray,
    ) -> list[dict[str, Any]]:
        parent_scores: dict[str, float] = {}
        for idx, (is_numeric, parent, importance) in enumerate(self._transformed_meta):
            if is_numeric or float(transformed_row[idx]) == 1.0:
                parent_scores[parent] = parent_scores.get(parent, 0.0) + importance

        ranked = sorted(parent_scores.items(), key=lambda item: item[1], reverse=True)
        return [
            {
                "feature": feature,
                "value": "Unknown" if pd.isna(row_features[feature]) else str(row_features[feature]),
                "importance": round(score, 4),
            }
            for feature, score in ranked[:TOP_RISK_FACTORS]
        ]

    def _format_prediction(
        self,
        row_features: pd.Series,
        transformed_row: np.ndarray,
        probs_row: np.ndarray,
        latency_ms: float,
    ) -> dict[str, Any]:
        if np.isnan(probs_row).any():
            raise RuntimeError("Model returned NaN probabilities.")

        bundle = self._require_bundle()
        target_labels: dict[int, str] = bundle["target_labels"]
        pred_class = self._class_order[int(np.argmax(probs_row))]
        severity_label = str(target_labels[pred_class])
        probabilities = {
            str(target_labels[cls]): round(float(probs_row[self._class_to_col[cls]]), 4)
            for cls in sorted(target_labels)
        }
        return {
            "predicted_class": pred_class,
            "severity_label": severity_label,
            "probabilities": probabilities,
            "risk_factors": self._active_risk_factors(row_features, transformed_row),
            "latency_ms": round(latency_ms, 2),
            "model_version": MODEL_VERSION,
        }

    def _record_telemetry(self, labels: list[str], total_ms: float) -> None:
        with self._lock:
            self._total_predictions += len(labels)
            self._total_latency_ms += total_ms
            for label in labels:
                self._class_counts[label] = self._class_counts.get(label, 0) + 1

    def _transform_and_predict(
        self,
        pipeline: Pipeline,
        features_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        transformed = pipeline.named_steps["preprocessor"].transform(features_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        probs_matrix = pipeline.named_steps["classifier"].predict_proba(transformed)
        return transformed, probs_matrix

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict severity class, probabilities, and top risk factors for one crash report."""
        bundle = self._require_bundle()
        pipeline: Pipeline = bundle["pipeline"]

        t0 = time.perf_counter()
        features = prepare_single_input(payload)
        transformed, probs_matrix = self._transform_and_predict(pipeline, features)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = self._format_prediction(
            features.iloc[0],
            transformed[0],
            probs_matrix[0],
            latency_ms,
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
        transformed, probs_matrix = self._transform_and_predict(pipeline, batch_df)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / len(payloads)

        predictions = [
            self._format_prediction(
                batch_df.iloc[idx],
                transformed[idx],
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
        with self._lock:
            bundle = self._bundle
        if bundle is None:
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
            "model_name": str(bundle["model_name"]),
            "model_version": MODEL_VERSION,
            "test_macro_f1": round(float(bundle["test_macro_f1"]), 4),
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


def main() -> None:
    """Train and bake the champion pipeline to models/roadguard_pipeline.joblib."""
    service = ModelService()
    bundle = service.bake_model()
    size_mb = service.model_path.stat().st_size / (1024 * 1024)
    print(
        f"Baked {bundle['model_name']} -> {service.model_path} "
        f"({size_mb:.2f} MB, test_macro_f1={bundle['test_macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
