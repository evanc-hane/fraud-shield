from fraudshield.audit import AuditStore


def test_audit_store_is_idempotent_and_tracks_delayed_outcomes(tmp_path):
    store = AuditStore(tmp_path / "audit.db")
    event = {
        "transaction_id": "txn-1",
        "model_version": "v1",
        "probability": 0.91,
        "decision": "block",
        "request_id": "request-1",
    }
    store.record_scores([event])
    store.record_scores([event])
    assert store.record_outcome("txn-1", True, None, "chargeback") is True
    assert store.record_outcome("unknown", False, None, "manual_review") is False

    report = store.performance(minimum_samples=1)
    assert report["sample_count"] == 1
    assert report["ready"] is True
    assert report["metrics"]["recall"] == 1.0


def test_performance_waits_for_enough_labels(tmp_path):
    report = AuditStore(tmp_path / "audit.db").performance(minimum_samples=10)
    assert report == {
        "sample_count": 0,
        "minimum_samples": 10,
        "ready": False,
        "metrics": {},
    }
