from unittest.mock import AsyncMock
import joblib
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from fastapi import status
import predictive_maintenance.api.routes as routes
from predictive_maintenance.schemas import PredictionResponse
from httpx import AsyncClient, ASGITransport
import asyncio
from predictive_maintenance.repository.repository import build_session_factory, init_db, PredictionRepository

DATABASE_URL = "sqlite+aiosqlite:///:memory:"

class MockPredictor:
    def __init__(self):
        self.last_input = None

    def predict(self, features):
        self.last_input = features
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

class DummyRepo:
    def __init__(self):
        self.add_prediction = AsyncMock()

@pytest.fixture
def client(mock_predictor):
    dummy_repo = DummyRepo()
    routes.app.dependency_overrides[routes.get_predictor] = lambda: mock_predictor
    routes.app.dependency_overrides[routes.get_repository] = lambda: dummy_repo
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
    bad_path = tmp_path / "missing.joblib"
    monkeypatch.setattr(routes, "MODEL_PATH", bad_path)
    monkeypatch.setattr(routes, "DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'lifespan.db'}")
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


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest_asyncio.fixture(scope="module")
async def setup_db():
    engine, session_factory = build_session_factory(DATABASE_URL)
    await init_db(engine)
    yield session_factory
    await engine.dispose()

@pytest_asyncio.fixture
async def db_client(setup_db):
    repo = PredictionRepository(setup_db)
    routes.app.dependency_overrides[routes.get_repository] = lambda: repo
    dummy_predictor = MockPredictor()
    routes.app.dependency_overrides[routes.get_predictor] = lambda: dummy_predictor
    async with AsyncClient(base_url="http://test", transport=ASGITransport(app=routes.app)) as client:
        yield client
    routes.app.dependency_overrides.clear()

@pytest.mark.asyncio
async def test_predict_and_retrieve(db_client):
    payload = {
        "type": "M",
        "air_temperature_k": 300.0,
        "process_temperature_k": 320.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40,
        "tool_wear_min": 50,
    }
    post_resp = await db_client.post("/predict", json=payload)
    assert post_resp.status_code == 200
    data = post_resp.json()
    request_id_header = post_resp.headers.get("X-Request-ID")
    assert request_id_header is not None
    assert data["request_id"] == request_id_header
    get_resp = await db_client.get("/predictions")
    assert get_resp.status_code == 200
    records = get_resp.json()
    assert len(records) >= 1
    match = next((r for r in records if r["request_id"] == request_id_header), None)
    assert match is not None
    assert match["input_json"] == payload
    assert match["latency_ms"] is not None
    assert match["failure_probability"] == data["failure_probability"]

@pytest.mark.asyncio
async def test_pagination(db_client):
    base_payload = {
        "type": "M",
        "air_temperature_k": 300.0,
        "process_temperature_k": 320.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40,
        "tool_wear_min": 50,
    }
    request_ids = []
    for i in range(3):
        p = base_payload.copy()
        p["torque_nm"] = 40 + i
        resp = await db_client.post("/predict", json=p)
        request_ids.append(resp.headers["X-Request-ID"])
    resp = await db_client.get("/predictions?limit=1&offset=1")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["request_id"] in request_ids

@pytest.mark.asyncio
async def test_fail_open_persistence(db_client, setup_db):
    class BrokenRepository(PredictionRepository):
        async def add_prediction(self, **kwargs):
            raise RuntimeError("Database locked")
    routes.app.dependency_overrides[routes.get_repository] = lambda: BrokenRepository(setup_db)
    payload = {
        "type": "M",
        "air_temperature_k": 300.0,
        "process_temperature_k": 320.0,
        "rotational_speed_rpm": 1500,
        "torque_nm": 40,
        "tool_wear_min": 50,
    }
    resp = await db_client.post("/predict", json=payload)
    assert resp.status_code == 200
    request_id = resp.headers.get("X-Request-ID")
    assert request_id is not None