from fastapi.testclient import TestClient

from fraudshield.api import create_app
from fraudshield.data import generate_transactions
from fraudshield.train import train_model


def _payloads(frame, count: int) -> list[dict[str, object]]:
    return frame.drop(columns=["event_time", "is_fraud"]).head(count).to_dict(orient="records")


def test_score_batch_feedback_monitoring_and_metrics_endpoints(tmp_path):
    frame = generate_transactions(20_000, seed=21)
    bundle, _ = train_model(frame, seed=21)
    artifact = tmp_path / "model.joblib"
    bundle.save(artifact)
    payloads = _payloads(frame, 35)

    with TestClient(create_app(artifact, tmp_path / "audit.db")) as client:
        health = client.get("/health")
        single = client.post(
            "/v1/score",
            json=payloads[0],
            headers={"X-Request-ID": "resume-demo-request"},
        )
        batch = client.post("/v1/score/batch", json={"transactions": payloads})
        for transaction, label in zip(payloads, frame["is_fraud"].head(35), strict=True):
            feedback = client.post(
                "/v1/outcomes",
                json={
                    "transaction_id": transaction["transaction_id"],
                    "is_fraud": bool(label),
                    "source": "simulation",
                },
            )
            assert feedback.status_code == 200
        performance = client.get("/v1/monitoring/performance")
        model = client.get("/v1/model")
        metrics = client.get("/metrics/")

    assert health.status_code == 200
    assert health.json()["status"] == "ready"
    assert single.status_code == 200
    assert single.headers["X-Request-ID"] == "resume-demo-request"
    assert single.json()["request_id"] == "resume-demo-request"
    assert single.json()["decision"] in {"approve", "review", "block"}
    assert "block_threshold" in single.json()
    assert batch.status_code == 200
    assert len(batch.json()["predictions"]) == 35
    assert performance.json()["ready"] is True
    assert performance.json()["sample_count"] == 35
    assert model.json()["artifact_format_version"] == 2
    assert metrics.status_code == 200
    assert "fraudshield_score_requests_total" in metrics.text
    assert "fraudshield_outcomes_total" in metrics.text


def test_validation_unknown_feedback_and_missing_model(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")) as client:
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 503
        assert (
            client.post(
                "/v1/outcomes",
                json={
                    "transaction_id": "not-scored",
                    "is_fraud": True,
                    "source": "chargeback",
                },
            ).status_code
            == 404
        )


def test_batch_rejects_duplicate_transaction_ids(tmp_path):
    frame = generate_transactions(100, seed=3)
    payload = _payloads(frame, 1)[0]
    with TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")) as client:
        response = client.post("/v1/score/batch", json={"transactions": [payload, payload]})
    assert response.status_code == 422
