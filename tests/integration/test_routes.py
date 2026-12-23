import json
import math
import joblib
import logging
import pytest
from fastapi.testclient import TestClient
from fastapi import status

import predictive_maintenance.api.routes as routes
from predictive_maintenance.schemas import PredictionRequest, PredictionResponse

class MockPredictor:
    def __init__(self):
        self.last_input = None

    def predict(self, features):
        self.last_input = features
        # Ensure is_failure_predicted matches failure_probability >= threshold
        failure_prob = 0.62
        threshold = 0.5
        return PredictionResponse(
            failure_probability=failure_prob,
            is_failure_predicted=(failure_prob >= threshold),
            risk_tier="MODERATE",
            threshold_applied=threshold,
            model_version="mock_v1",
        )


class FailPredictor(MockPredictor):
    def predict(self, features):
        raise routes.PredictionError("Predictor failed for testing.")


@pytest.fixture
def mock_predictor(): return MockPredictor()

@pytest.fixture
def client(mock_predictor):
    routes.app.dependency_overrides[routes.get_predictor] = lambda: mock_predictor
    yield TestClient(routes.app)
    routes.app.dependency_overrides.clear()

@pytest.mark.parametrize(
    "payload, expected_status",
    [
        # Keys use snake_case (field names), not aliases
        (
            {
                "type": " m ",  # testing whitespace and lowercase
                "air_temperature_k": 300.0,
                "process_temperature_k": 320.0,
                "rotational_speed_rpm": 1500,
                "torque_nm": 40,
                "tool_wear_min": 50,
            },
            status.HTTP_200_OK,
        ),
    ],
)
def test_valid_prediction_and_normalization(client, mock_predictor, payload, expected_status):
    response = client.post("/predict", json=payload)
    assert response.status_code == expected_status
    data = response.json()
    for field in [
        "failure_probability",
        "is_failure_predicted",
        "risk_tier",
        "threshold_applied",
        "model_version",
    ]:
        assert field in data

    input_keys = mock_predictor.last_input.keys()
    expected_keys = {
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    }
    assert expected_keys.issubset(input_keys)

@pytest.mark.parametrize(
    "payload",
    [
        # process_temperature_k < air_temperature_k (cross-field validator)
        {
            "type": "L",
            "air_temperature_k": 320.0,
            "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 50,
        },
        # Out-of-bounds low temperature
        {
            "type": "M",
            "air_temperature_k": 249.9,
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 50,
        },
        # Out-of-bounds high temperature
        {
            "type": "M",
            "air_temperature_k": 400.1,
            "process_temperature_k": 410.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 50,
        },
        # Negative values
        {
            "type": "H",
            "air_temperature_k": 300.0,
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": -10,
            "torque_nm": 40,
            "tool_wear_min": 50,
        },
        {
            "type": "H",
            "air_temperature_k": 300.0,
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": -5,
            "tool_wear_min": 50,
        },
        {
            "type": "H",
            "air_temperature_k": 300.0,
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": -1,
        },
        # Extra unexpected field: forbidden by schema
        {
            "type": "L",
            "air_temperature_k": 300.0,
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 50,
            "unexpected_field": "not allowed",
        },
    ],
)
def test_schema_validation_errors(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_nan_and_infinity(client):
    # Use raw JSON string to send NaN/Infinity as JSON values properly
    for value in ["NaN", "Infinity", "-Infinity"]:
        json_content = f"""
        {{
            "type": "M",
            "air_temperature_k": {value},
            "process_temperature_k": 320.0,
            "rotational_speed_rpm": 1500,
            "torque_nm": 40,
            "tool_wear_min": 50
        }}
        """
        with pytest.raises(ValueError):
            client.post(
                "/predict",
                content=json_content,
                headers={"Content-Type": "application/json"},
            )

def test_malformed_json(client):
    response = client.post("/predict", content='{"type": "M", "air_temperature_k": 300.0,,}')
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_predictor_raises_prediction_error(client):
    routes.app.dependency_overrides[routes.get_predictor] = lambda: FailPredictor()
    payload = {
        "type": "M",
        "air_temperature_k": 300.0,
        "process_temperature_k": 320.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40,
        "tool_wear_min": 50,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    routes.app.dependency_overrides.clear()


def test_health_and_predict_503(monkeypatch):
    # Remove predictor from app state
    monkeypatch.setattr(routes.app.state, "predictor", None, raising=False)
    client = TestClient(routes.app)

    response = client.get("/health")
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    payload = {
        "type": "M",
        "air_temperature_k": 300.0,
        "process_temperature_k": 320.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40,
        "tool_wear_min": 50,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

def test_fail_fast_lifespan_startup(monkeypatch, tmp_path):
    # Missing/corrupt artifact triggers startup fail fast - TestClient raises on startup
    bad_path = tmp_path / "missing.joblib"
    monkeypatch.setattr(routes, "MODEL_PATH", bad_path)
    with pytest.raises(Exception):
        with TestClient(routes.app):
            pass

    # Valid artifact - health endpoint returns healthy
    pipeline = routes.MaintenancePredictor.__init__.__globals__.get("build_test_pipeline", None)
    if pipeline is None:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        pipeline = Pipeline([("scaler", StandardScaler()), ("cls", LogisticRegression())])

    artifact = {
        "pipeline": pipeline,
        "feature_columns": [
            "Torque [Nm]",
            "Rotational speed [rpm]",
            "Process temperature [K]",
            "Air temperature [K]",
            "Tool wear [min]",
            "Type",
        ],
        "threshold": 0.5,
        "model_version": "test_v1",
    }
    good_path = tmp_path / "model.joblib"
    joblib.dump(artifact, good_path)

    monkeypatch.setattr(routes, "MODEL_PATH", good_path)
    with TestClient(routes.app) as client:
        resp = client.get("/health")
        assert resp.status_code == status.HTTP_200_OK
        assert resp.json() == {"status": "healthy"}

