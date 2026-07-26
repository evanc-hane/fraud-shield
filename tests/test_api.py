from fastapi.testclient import TestClient

from fraudshield.api import create_app
from fraudshield.data import generate_transactions
from fraudshield.train import train_model


def test_score_and_metrics_endpoints(tmp_path):
    frame = generate_transactions(5_000, seed=21)
    bundle, _ = train_model(frame, seed=21)
    artifact = tmp_path / "model.joblib"
    bundle.save(artifact)
    payload = frame.drop(columns=["is_fraud"]).iloc[0].to_dict()

    with TestClient(create_app(artifact)) as client:
        health = client.get("/health")
        response = client.post("/v1/score", json=payload)
        metrics = client.get("/metrics/")

    assert health.status_code == 200
    assert response.status_code == 200
    assert response.json()["decision"] in {"approve", "review", "block"}
    assert metrics.status_code == 200
    assert "fraudshield_score_requests_total" in metrics.text


def test_missing_model_returns_service_unavailable(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        response = client.get("/health")
    assert response.status_code == 503
