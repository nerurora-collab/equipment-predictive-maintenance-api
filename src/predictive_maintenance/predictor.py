from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from predictive_maintenance.schemas import PredictionResponse, RiskTier


class PredictionError(Exception):
    """Custom exception for prediction failures."""


class MaintenancePredictor:
    def __init__(
        self,
        pipeline: Any,
        feature_columns: list[str],
        threshold: float = 0.5,
        model_version: str = "v1",
    ) -> None:

        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold {threshold} must be between 0.0 and 1.0")
        if not feature_columns:
            raise ValueError("feature_columns cannot be empty.")
        if not model_version or not model_version.strip():
            raise ValueError("model_version cannot be empty.")
        if not hasattr(pipeline, "predict_proba"):
            raise AttributeError("Pipeline object must have a 'predict_proba' method.")

        self.pipeline = pipeline
        self.feature_columns = list(feature_columns)
        self.threshold = float(threshold)
        self.model_version = model_version.strip()

    @classmethod
    def from_artifact(cls, model_path: Path | str) -> MaintenancePredictor:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact path is invalid or not a file: {path}"
            )
        try:
            artifact = joblib.load(path)
        except Exception as ex:
            raise PredictionError(f"Failed to load model artifact: {ex}") from ex

        if not isinstance(artifact, dict):
            raise PredictionError(
                "Expected artifact dictionary containing 'pipeline' and metadata."
            )

        pipeline = artifact.get("pipeline")
        if pipeline is None:
            raise PredictionError("Artifact dict missing 'pipeline' key.")

        feature_columns = (
            artifact.get("raw_feature_columns")
            or artifact.get("feature_columns")
            or artifact.get("features")
        )
        if not feature_columns:
            raise PredictionError("Artifact dict missing feature column metadata.")

        threshold = artifact.get("threshold", 0.5)
        model_version = str(artifact.get("model_version", path.stem))

        return cls(
            pipeline=pipeline,
            feature_columns=feature_columns,
            threshold=threshold,
            model_version=model_version,
        )

    def _to_dataframe(self, data: dict[str, Any]) -> pd.DataFrame:
        try:
            row = [data[col] for col in self.feature_columns]
        except KeyError as ex:
            raise PredictionError(
                f"Missing required feature column in input data: {ex}"
            ) from ex
        return pd.DataFrame([row], columns=self.feature_columns)

    def _assign_risk_tier(self, probability: float) -> RiskTier:
        if probability < self.threshold * 0.5:
            return "LOW"
        if probability < self.threshold:
            return "MODERATE"
        if probability < max(0.75, self.threshold + 0.25):
            return "HIGH"
        return "CRITICAL"

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        df = self._to_dataframe(features)
        try:
            proba = self.pipeline.predict_proba(df)[:, 1][0]
        except Exception as ex:
            raise PredictionError(f"Model prediction failed: {ex}") from ex

        proba_float = float(proba)
        is_failure = bool(proba_float >= self.threshold)

        return PredictionResponse(
            failure_probability=proba_float,
            is_failure_predicted=is_failure,
            risk_tier=self._assign_risk_tier(proba_float),
            threshold_applied=self.threshold,
            model_version=self.model_version,
        )