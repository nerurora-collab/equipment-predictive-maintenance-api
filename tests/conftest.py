import pytest
import joblib
from sklearn.dummy import DummyClassifier
import os

@pytest.fixture(scope="session")
def model_fixture(tmp_path_factory):
    """
    Creates a lightweight DummyClassifier model and saves it as model_v1.joblib.
    This fixture returns the path to the saved model file.

    Stored in a temporary directory to isolate from real artifacts.
    """

    model_dir = tmp_path_factory.mktemp("artifacts")
    model_path = model_dir / "model_v1.joblib"

    # Create a simple DummyClassifier that always predicts the most frequent class
    model = DummyClassifier(strategy="most_frequent")
    # Fit on minimal data so it can be serialized
    model.fit([[0]], [0])

    # Save the model to the temporary path
    joblib.dump(model, model_path)

    # Return the path as string for test usage
    return str(model_path)

@pytest.fixture
def model_path_env(monkeypatch, model_fixture):
    """
    Overrides the MODEL_PATH env variable to point to the dummy model.
    """
    monkeypatch.setenv("MODEL_PATH", model_fixture)
    return model_fixture