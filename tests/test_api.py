import numpy as np
import pytest

from deployment.flask_api.app import create_app
from deployment.flask_api.model_loader import TrafficModel


class LastFlowModel:
    """Small stand-in so tests do not need the trained model file."""

    def predict(self, rows):
        return rows[:, -3]


@pytest.fixture
def client():
    model = TrafficModel(LastFlowModel(), [0, 0, 0], [1, 1, 1], "test")
    return create_app(model=model, threshold=100).test_client()


def sequence(value=10.0):
    return np.full((12, 307, 3), value).tolist()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy"}


def test_model_info(client):
    body = client.get("/model-info").get_json()
    assert body["input_shape"] == [12, 307, 3]
    assert body["model_version"] == "test"


def test_predict(client):
    response = client.post("/predict", json={"sequence": sequence()})
    body = response.get_json()
    assert response.status_code == 200
    assert len(body["predictions"]) == 307
    assert body["alerts"] == []


def test_alerts_above_threshold(client):
    body = client.post("/predict", json={"sequence": sequence(150)}).get_json()
    assert len(body["alerts"]) == 307


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sequence": [1, 2, 3]},
        {"sequence": [[1], [1, 2]]},
        {"sequence": sequence("a")},
        {"sequence": sequence(-1)},
        {"sequence": sequence(float("nan"))},
    ],
)
def test_invalid_input(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_wrong_content_type(client):
    assert client.post("/predict", data="x").status_code == 415


def test_too_large(client):
    response = client.post(
        "/predict", data=b" " * (3 * 1024 * 1024), content_type="application/json"
    )
    assert response.status_code == 413


def test_unknown_route(client):
    assert client.get("/missing").status_code == 404


def test_metrics(client):
    client.post("/predict", json={"sequence": sequence()})
    client.post("/predict", json={})
    response = client.get("/metrics")
    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'endpoint="/predict",method="POST",status="200"' in text
    assert "traffic_api_data_quality_failures_total" in text
    assert "traffic_api_model_loaded 1.0" in text
