import sqlite3

import pytest

from fraudshield.audit import AUDIT_SCHEMA_VERSION, AuditScore, AuditStore
from fraudshield.errors import IdempotencyConflictError


def _event(**overrides) -> AuditScore:
    values = {
        "transaction_id": "txn-1",
        "model_version": "v1",
        "probability": 0.91,
        "decision": "block",
        "request_id": "request-1",
        "payload_sha256": "a" * 64,
    }
    values.update(overrides)
    return AuditScore(**values)


def test_audit_store_is_idempotent_and_tracks_delayed_outcomes(tmp_path):
    store = AuditStore(tmp_path / "audit.db")
    event = _event()
    assert store.record_scores([event]) == set()
    assert store.record_scores([event]) == {"txn-1"}
    assert store.record_outcome("txn-1", True, None, "chargeback") is True
    assert store.record_outcome("unknown", False, None, "manual_review") is False
    assert store.ping() is True
    assert store.schema_version == AUDIT_SCHEMA_VERSION

    report = store.performance(minimum_samples=1)
    assert report["sample_count"] == 1
    assert report["ready"] is True
    assert report["metrics"]["recall"] == 1.0


def test_audit_store_rejects_conflicting_idempotency_key(tmp_path):
    store = AuditStore(tmp_path / "audit.db")
    store.record_scores([_event()])

    with pytest.raises(IdempotencyConflictError, match="different payload"):
        store.record_scores([_event(payload_sha256="b" * 64)])
    with pytest.raises(IdempotencyConflictError, match="model version"):
        store.record_scores([_event(model_version="v2")])


def test_existing_v1_database_is_migrated_without_data_loss(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE scoring_events (
                transaction_id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                probability REAL NOT NULL,
                decision TEXT NOT NULL,
                scored_at TEXT NOT NULL,
                last_scored_at TEXT NOT NULL,
                request_id TEXT NOT NULL,
                score_count INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE outcomes (
                transaction_id TEXT PRIMARY KEY,
                is_fraud INTEGER NOT NULL,
                observed_at TEXT NOT NULL,
                source TEXT NOT NULL,
                FOREIGN KEY(transaction_id) REFERENCES scoring_events(transaction_id)
            );
            INSERT INTO scoring_events VALUES (
                'legacy-1', 'v1', 0.1, 'approve',
                '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', 'r1', 1
            );
            PRAGMA user_version=1;
            """
        )

    store = AuditStore(path)
    assert store.schema_version == AUDIT_SCHEMA_VERSION
    replay = store.record_scores([_event(transaction_id="legacy-1", probability=0.1)])
    assert replay == {"legacy-1"}


def test_performance_waits_for_enough_labels(tmp_path):
    report = AuditStore(tmp_path / "audit.db").performance(minimum_samples=10)
    assert report == {
        "sample_count": 0,
        "minimum_samples": 10,
        "ready": False,
        "metrics": {},
    }
