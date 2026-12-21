"""Integration tests for the FastAPI inference endpoints."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import ModelService


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    service = ModelService(model_path=tmp_path / "model.joblib", auto_train=True)
    app = create_app(model_service=service)
    with TestClient(app) as test_client:
        yield test_client


def test_root_returns_html_demo_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Insurance Premium Estimator (Synthetic Demo)" in response.text
    assert 'fetch("/predict"' in response.text


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 42
    assert body["features"] == ["age", "bmi", "children", "smoker", "region"]
    assert "synthetic" in body["trained_on"].lower()
    assert body["r2_test"] > 0.95


def test_predict_valid_payload(client: TestClient) -> None:
    payload = {
        "age": 35,
        "bmi": 26.4,
        "children": 2,
        "smoker": "no",
        "region": "southeast",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["currency"] == "USD"
    assert body["model_version"] == "1.0.0"
    assert body["predicted_premium"] > 0
    assert "synthetic" in body["synthetic_data_notice"].lower()


@pytest.mark.parametrize(
    "payload",
    [
        {
            "age": 18,
            "bmi": 10.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
        },
        {
            "age": 100,
            "bmi": 60.0,
            "children": 10,
            "smoker": "yes",
            "region": "southwest",
        },
    ],
)
def test_predict_boundary_values(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_premium"] >= 0.0


@pytest.mark.parametrize(
    "bad_payload",
    [
        {
            "age": 17,
            "bmi": 25.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
        },
        {
            "age": 101,
            "bmi": 25.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
        },
        {
            "age": 30,
            "bmi": 5.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
        },
        {
            "age": 30,
            "bmi": 25.0,
            "children": -1,
            "smoker": "no",
            "region": "northeast",
        },
        {
            "age": 30,
            "bmi": 25.0,
            "children": 0,
            "smoker": "maybe",
            "region": "northeast",
        },
        {
            "age": 30,
            "bmi": 25.0,
            "children": 0,
            "smoker": "no",
            "region": "mars",
        },
        {
            "age": 30,
            "bmi": 25.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
            "extra_field": "nope",
        },
        {"age": 30},
    ],
)
def test_predict_invalid_payload_returns_422(
    client: TestClient, bad_payload: dict
) -> None:
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_is_deterministic_across_calls(client: TestClient) -> None:
    payload = {
        "age": 42,
        "bmi": 29.1,
        "children": 1,
        "smoker": "yes",
        "region": "northwest",
    }
    first = client.post("/predict", json=payload).json()
    second = client.post("/predict", json=payload).json()
    assert first == second


def test_endpoints_return_503_when_model_unloaded(tmp_path: Path) -> None:
    service = ModelService(model_path=tmp_path / "model.joblib", auto_train=False)
    app = create_app(model_service=service)
    # Using TestClient without context manager skips lifespan startup.
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False

    info = client.get("/model-info")
    assert info.status_code == 503

    predict = client.post(
        "/predict",
        json={
            "age": 30,
            "bmi": 24.0,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
        },
    )
    assert predict.status_code == 503
