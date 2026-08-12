"""API tests. The service is exercised through TestClient, no server needed."""

import pytest
from fastapi.testclient import TestClient

from sentiment_api import api


@pytest.fixture
def client(pipeline):
    """Client with a real fitted pipeline already in state."""
    with TestClient(api.app) as c:
        api.state["pipeline"], api.state["error"] = pipeline, None
        yield c


@pytest.fixture
def degraded_client():
    """Client with no model, to prove the service still starts."""
    with TestClient(api.app) as c:
        api.state["pipeline"] = None
        api.state["error"] = "No model at models/sentiment.joblib"
        yield c


def test_health_reports_ready(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_reports_degraded_without_model(degraded_client):
    response = degraded_client.get("/health")
    assert response.status_code == 200  # the service is alive, just not ready
    assert response.json()["status"] == "degraded"


def test_predict_returns_a_scored_label(client):
    body = client.post("/predict", json={"text": "excellent service, very happy"}).json()
    assert body["label"] == "positive"
    assert 0.0 <= body["positive_probability"] <= 1.0


def test_predict_without_model_returns_503(degraded_client):
    response = degraded_client.post("/predict", json={"text": "anything"})
    assert response.status_code == 503


def test_empty_text_is_rejected_by_validation(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_missing_field_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_batch_scores_every_input(client):
    texts = ["great product", "terrible service", "good battery life"]
    body = client.post("/predict/batch", json={"texts": texts}).json()
    assert len(body) == len(texts)


def test_batch_rejects_all_blank_input(client):
    response = client.post("/predict/batch", json={"texts": ["  ", "\t", ""]})
    assert response.status_code == 422


def test_batch_enforces_the_size_cap(client):
    oversized = ["ok"] * (api.MAX_BATCH + 1)
    assert client.post("/predict/batch", json={"texts": oversized}).status_code == 422


def test_batch_at_the_cap_is_accepted(client):
    exactly = ["ok"] * api.MAX_BATCH
    assert client.post("/predict/batch", json={"texts": exactly}).status_code == 200


def test_features_endpoint_is_clamped(client):
    body = client.get("/model/features?n=500").json()
    assert len(body["positive"]) <= 50
