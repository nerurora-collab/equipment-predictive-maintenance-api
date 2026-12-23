import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from predictive_maintenance.predictor import MaintenancePredictor, PredictionError
from predictive_maintenance.schemas import PredictionResponse

def build_test_pipeline():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression())
    ])
    X_train = pd.DataFrame({
        "Torque [Nm]": [10, 20, 30, 40, 50],
        "Rotational speed [rpm]": [1000, 2000, 3000, 4000, 5000],
        "Process temperature [K]": [310, 320, 330, 340, 350],
        "Air temperature [K]": [300, 310, 320, 330, 340],
    })
    y_train = [0, 0, 1, 1, 1]
    pipeline.fit(X_train, y_train)
    return pipeline

@pytest.fixture
def artifact_path(tmp_path: Path):
    pipeline = build_test_pipeline()
    feature_columns = [
        "Torque [Nm]",
        "Rotational speed [rpm]",
        "Process temperature [K]",
        "Air temperature [K]",
    ]
    artifact = {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "threshold": 0.5,
        "model_version": "test_v1",
    }
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    return path

def test_from_artifact_and_predict(artifact_path):
    predictor = MaintenancePredictor.from_artifact(artifact_path)
    assert predictor.model_version == "test_v1"
    assert predictor.threshold == 0.5
    assert predictor.feature_columns == [
        "Torque [Nm]",
        "Rotational speed [rpm]",
        "Process temperature [K]",
        "Air temperature [K]",
    ]
    features = {
        "Torque [Nm]": 25,
        "Rotational speed [rpm]": 2500,
        "Process temperature [K]": 325,
        "Air temperature [K]": 315,
    }
    prediction = predictor.predict(features)
    assert isinstance(prediction, PredictionResponse)
    assert 0.0 <= prediction.failure_probability <= 1.0
    assert isinstance(prediction.is_failure_predicted, bool)
    assert prediction.risk_tier in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
    assert prediction.threshold_applied == predictor.threshold
    assert prediction.model_version == predictor.model_version

def test_missing_features_raise(artifact_path):
    predictor = MaintenancePredictor.from_artifact(artifact_path)
    features = {
        "Torque [Nm]": 25,
        "Process temperature [K]": 325,
        "Air temperature [K]": 315,
    }

    with pytest.raises(PredictionError) as excinfo:
        predictor.predict(features)
    assert "Missing required feature column" in str(excinfo.value)

def test_invalid_constructor_args():
    pipeline = build_test_pipeline()
    with pytest.raises(ValueError):
        MaintenancePredictor(pipeline, feature_columns=[], threshold=0.5)
    with pytest.raises(ValueError):
        MaintenancePredictor(pipeline, feature_columns=["x"], threshold=-0.1)
    with pytest.raises(ValueError):
        MaintenancePredictor(pipeline, feature_columns=["x"], threshold=1.1)
    with pytest.raises(ValueError):
        MaintenancePredictor(pipeline, feature_columns=["x"], threshold=0.5, model_version="")
    with pytest.raises(AttributeError):
        MaintenancePredictor(object(), feature_columns=["x"])  # no predict_proba

def test_corrupted_artifact(tmp_path: Path):
    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_text("not a joblib file")
    with pytest.raises(PredictionError):
        MaintenancePredictor.from_artifact(corrupt_path)

def test_artifact_missing_keys(tmp_path: Path):
    artifact_missing_pipeline = {
        "feature_columns": ["a", "b"],
        "threshold": 0.5,
        "model_version": "v",
    }
    path1 = tmp_path / "missing_pipeline.joblib"
    joblib.dump(artifact_missing_pipeline, path1)
    with pytest.raises(PredictionError):
        MaintenancePredictor.from_artifact(path1)
    pipeline = build_test_pipeline()
    artifact_missing_features = {
        "pipeline": pipeline,
        "threshold": 0.5,
        "model_version": "v",
    }
    path2 = tmp_path / "missing_features.joblib"
    joblib.dump(artifact_missing_features, path2)
    with pytest.raises(PredictionError):
        MaintenancePredictor.from_artifact(path2)

def test_file_not_found(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        MaintenancePredictor.from_artifact(missing_path)

def test_predict_proba_exception_handling(artifact_path):
    predictor = MaintenancePredictor.from_artifact(artifact_path)

    class BadPipeline:
        def predict_proba(self, X):
            raise RuntimeError("Bad pipeline failure")

    predictor.pipeline = BadPipeline()
    features = {
        "Torque [Nm]": 25,
        "Rotational speed [rpm]": 2500,
        "Process temperature [K]": 325,
        "Air temperature [K]": 315,
    }
    with pytest.raises(PredictionError) as excinfo:
        predictor.predict(features)
    assert "Model prediction failed" in str(excinfo.value)

@pytest.mark.parametrize(
    "threshold, probability, expected_risk",
    [
        (0.5, 0.0, "LOW"),
        (0.5, 0.24, "LOW"),
        (0.5, 0.26, "MODERATE"),
        (0.5, 0.49, "MODERATE"),
        (0.5, 0.5, "HIGH"),
        (0.5, 0.7, "HIGH"),
        (0.5, 0.749, "HIGH"),
        (0.5, 0.75, "CRITICAL"),  # Fixed boundary here
        (0.5, 0.76, "CRITICAL"),
        (0.7, 0.34, "LOW"),
        (0.7, 0.36, "MODERATE"),
        (0.7, 0.69, "MODERATE"),
        (0.7, 0.7, "HIGH"),
        (0.7, 0.84, "HIGH"),
        (0.7, 0.95, "CRITICAL"),
    ],
)

def test_risk_tier_assignment(threshold, probability, expected_risk, artifact_path):
    predictor = MaintenancePredictor.from_artifact(artifact_path)

    predictor.threshold = threshold
    risk = predictor._assign_risk_tier(probability)
    assert risk == expected_risk
