from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app


client = TestClient(app)


def sample_payload():
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()


def test_predict():
    resp = client.post("/predict", json=sample_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in {"Yes", "No"}
    assert 0.0 <= body["probability"] <= 1.0

