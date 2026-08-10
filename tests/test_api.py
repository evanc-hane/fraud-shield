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
    assert health.json()["audit_schema_version"] == 2
    assert single.status_code == 200
    assert single.headers["X-Request-ID"] == "resume-demo-request"
    assert single.json()["request_id"] == "resume-demo-request"
    assert single.json()["decision"] in {"approve", "review", "block"}
    assert single.json()["idempotent_replay"] is False
    assert "block_threshold" in single.json()
    assert batch.status_code == 200
    assert len(batch.json()["predictions"]) == 35
    assert batch.json()["predictions"][0]["idempotent_replay"] is True
    assert performance.json()["ready"] is True
    assert performance.json()["sample_count"] == 35
    assert model.json()["artifact_format_version"] == 2
    assert metrics.status_code == 200
    assert "fraudshield_score_requests_total" in metrics.text
    assert "fraudshield_outcomes_total" in metrics.text


def test_validation_unknown_feedback_and_missing_model(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")) as client:
        assert client.get("/live").status_code == 200
        health = client.get("/health", headers={"X-Request-ID": "health-check-1"})
        assert health.status_code == 503
        assert health.headers["content-type"].startswith("application/problem+json")
        assert health.json()["error_code"] == "model_unavailable"
        assert health.json()["request_id"] == "health-check-1"
        missing = client.post(
            "/v1/outcomes",
            json={
                "transaction_id": "not-scored",
                "is_fraud": True,
                "source": "chargeback",
            },
        )
        assert missing.status_code == 404
        assert missing.json()["error_code"] == "transaction_not_found"


def test_batch_rejects_duplicate_transaction_ids(tmp_path):
    frame = generate_transactions(100, seed=3)
    payload = _payloads(frame, 1)[0]
    with TestClient(create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")) as client:
        response = client.post("/v1/score/batch", json={"transactions": [payload, payload]})
    assert response.status_code == 422
    assert response.json()["error_code"] == "request_validation_failed"
    assert response.json()["violations"][0]["location"] == "body"


def test_transaction_id_reuse_with_different_payload_returns_conflict(tmp_path):
    frame = generate_transactions(20_000, seed=21)
    bundle, _ = train_model(frame, seed=21)
    artifact = tmp_path / "model.joblib"
    bundle.save(artifact)
    payload = _payloads(frame, 1)[0]

    with TestClient(create_app(artifact, tmp_path / "audit.db")) as client:
        first = client.post("/v1/score", json=payload)
        payload["amount"] = float(payload["amount"]) + 1
        conflict = client.post(
            "/v1/score", json=payload, headers={"X-Request-ID": "conflict-request"}
        )

    assert first.status_code == 200
    assert conflict.status_code == 409
    assert conflict.headers["content-type"].startswith("application/problem+json")
    assert conflict.json()["error_code"] == "idempotency_conflict"
    assert conflict.json()["request_id"] == "conflict-request"


def test_unexpected_error_is_sanitized_and_traceable(tmp_path):
    application = create_app(tmp_path / "missing.joblib", tmp_path / "audit.db")

    @application.get("/test-only/boom")
    def boom() -> None:
        raise RuntimeError("sensitive internal detail")

    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.get("/test-only/boom", headers={"X-Request-ID": "unexpected-error-1"})

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "unexpected-error-1"
    assert response.json()["error_code"] == "internal_error"
    assert response.json()["detail"] == "An unexpected error occurred"
    assert "sensitive internal detail" not in response.text
