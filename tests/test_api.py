import pytest
from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert body["status"] == "ok"


def test_predict_valid_payload():
    payload = {
        "step": 42,
        "type": "TRANSFER",
        "amount": 15000.50,
    }
    response = client.post("/predict", json=payload)
    # 200 if model loaded, 503 if running CI without trained model artifact
    assert response.status_code in (200, 503)

    if response.status_code == 200:
        body = response.json()
        assert "fraud_probability" in body
        assert "is_fraud" in body
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert isinstance(body["is_fraud"], bool)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"step": 42, "type": "TRANSFER"},                  # missing amount
        {"step": -5, "type": "TRANSFER", "amount": 100.0}, # negative step
        {"step": 42, "type": "INVALID_TYPE", "amount": 100.0},
    ],
)
def test_predict_rejects_invalid_schema(bad_payload):
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_leakage_columns_if_extra_forbidden():
    payload_with_leakage = {
        "step": 42,
        "type": "CASH_OUT",
        "amount": 5000.0,
        "oldbalanceOrg": 5000.0,
        "newbalanceOrig": 0.0,
    }
    response = client.post("/predict", json=payload_with_leakage)
    # If Pydantic uses extra="forbid", returns 422
    assert response.status_code == 422
