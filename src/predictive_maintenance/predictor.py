from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd

class PredictionError(Exception):
    """Custom exception for prediction failures."""

class MaintenancePredictor:
    def __init__(self,
                 pipeline,
                 feature_columns: list[str],
                 threshold: float = 0.5):
        if not feature_columns: raise ValueError("feature_columns cannot be empty")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold {threshold} must be between 0.0 and 1.0")
        if not hasattr(pipeline, "predict_proba"):
            raise AttributeError("Pipeline object must have a 'predict_proba' method.")
        self.pipeline = pipeline
        self.feature_columns = feature_columns
        self.threshold = threshold

    @classmethod
    def from_artifact(cls, model_path: Path | str) -> MaintenancePredictor:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact path is invalid or not a file: {path}")
        try:
            artifact = joblib.load(path)
        except Exception as ex:
            raise PredictionError(f"Failed to load model artifact: {ex}") from ex
        if isinstance(artifact, dict):
            pipeline = artifact.get("pipeline")
            if pipeline is None:
                raise PredictionError("Artifact dict missing 'pipeline' key")
            feature_columns = artifact.get("feature_columns") or artifact.get("features")
            if feature_columns is None:
                raise PredictionError("Artifact dict missing 'feature_columns' key")
            threshold = artifact.get("threshold", 0.5)
        else:
            pipeline = artifact
            raise PredictionError(
                "Raw pipeline artifact loaded, feature_columns and threshold are required explicitly"
            )
        return cls(pipeline=pipeline, feature_columns=feature_columns, threshold=threshold)

    def _to_dataframe(self, data: dict) -> pd.DataFrame:
        try:
            row = [data[col] for col in self.feature_columns]
        except KeyError as e:
            raise PredictionError(f"Missing required feature column: {e}")
        return pd.DataFrame([row], columns=self.feature_columns)

    def predict(self, features: dict) -> dict:
        df = self._to_dataframe(features)
        try:
            proba = self.pipeline.predict_proba(df)[:, 1][0]
        except Exception as ex:
            raise PredictionError(f"Model prediction failed: {ex}") from ex
        proba_float = float(proba)
        prediction_int = int(proba_float >= self.threshold)
        return {"probability": proba_float, "prediction": prediction_int}