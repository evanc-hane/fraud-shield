import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraudshield.errors import IdempotencyConflictError

AUDIT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class AuditScore:
    transaction_id: str
    model_version: str
    probability: float
    decision: str
    request_id: str
    payload_sha256: str


class AuditStore:
    """Privacy-minimal persistence with explicit schema migrations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _migrate(self) -> None:
        with self._connect() as connection:
            current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if current_version > AUDIT_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Audit schema {current_version} is newer than supported "
                    f"version {AUDIT_SCHEMA_VERSION}"
                )
            if current_version < 1:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS scoring_events (
                        transaction_id TEXT PRIMARY KEY,
                        model_version TEXT NOT NULL,
                        probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
                        decision TEXT NOT NULL
                            CHECK(decision IN ('approve', 'review', 'block')),
                        scored_at TEXT NOT NULL,
                        last_scored_at TEXT NOT NULL,
                        request_id TEXT NOT NULL,
                        score_count INTEGER NOT NULL DEFAULT 1
                    );
                    CREATE TABLE IF NOT EXISTS outcomes (
                        transaction_id TEXT PRIMARY KEY,
                        is_fraud INTEGER NOT NULL CHECK(is_fraud IN (0, 1)),
                        observed_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        FOREIGN KEY(transaction_id) REFERENCES scoring_events(transaction_id)
                    );
                    CREATE INDEX IF NOT EXISTS idx_scores_model
                        ON scoring_events(model_version);
                    CREATE INDEX IF NOT EXISTS idx_outcomes_observed
                        ON outcomes(observed_at);
                    """
                )
                connection.execute("PRAGMA user_version=1")
                current_version = 1
            if current_version < 2:
                columns = {
                    str(row[1]) for row in connection.execute("PRAGMA table_info(scoring_events)")
                }
                if "payload_sha256" not in columns:
                    connection.execute(
                        "ALTER TABLE scoring_events "
                        "ADD COLUMN payload_sha256 TEXT NOT NULL DEFAULT ''"
                    )
                connection.execute("PRAGMA user_version=2")

    @property
    def schema_version(self) -> int:
        with self._connect() as connection:
            return int(connection.execute("PRAGMA user_version").fetchone()[0])

    def ping(self) -> bool:
        try:
            with self._connect() as connection:
                return connection.execute("SELECT 1").fetchone()[0] == 1
        except sqlite3.Error:
            return False

    def record_scores(self, events: Iterable[AuditScore]) -> set[str]:
        event_list = list(events)
        if not event_list:
            return set()
        transaction_ids = [event.transaction_id for event in event_list]
        if len(transaction_ids) != len(set(transaction_ids)):
            raise ValueError("Audit batch contains duplicate transaction IDs")

        now = datetime.now(UTC).isoformat()
        placeholders = ",".join("?" for _ in transaction_ids)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            stored = {
                str(row[0]): (str(row[1]), str(row[2]))
                for row in connection.execute(
                    f"SELECT transaction_id, model_version, payload_sha256 "
                    f"FROM scoring_events WHERE transaction_id IN ({placeholders})",
                    transaction_ids,
                )
            }
            for event in event_list:
                previous = stored.get(event.transaction_id)
                if previous is None:
                    continue
                stored_model_version, stored_payload_sha256 = previous
                legacy_payload = stored_payload_sha256 == ""
                if stored_model_version != event.model_version or (
                    not legacy_payload and stored_payload_sha256 != event.payload_sha256
                ):
                    raise IdempotencyConflictError(event.transaction_id)

            connection.executemany(
                """
                INSERT INTO scoring_events (
                    transaction_id, model_version, probability, decision,
                    scored_at, last_scored_at, request_id, payload_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(transaction_id) DO UPDATE SET
                    last_scored_at=excluded.last_scored_at,
                    request_id=excluded.request_id,
                    payload_sha256=CASE
                        WHEN scoring_events.payload_sha256 = ''
                        THEN excluded.payload_sha256
                        ELSE scoring_events.payload_sha256
                    END,
                    score_count=scoring_events.score_count + 1
                """,
                [
                    (
                        event.transaction_id,
                        event.model_version,
                        event.probability,
                        event.decision,
                        now,
                        now,
                        event.request_id,
                        event.payload_sha256,
                    )
                    for event in event_list
                ],
            )
        return set(stored)

    def record_outcome(
        self,
        transaction_id: str,
        is_fraud: bool,
        observed_at: datetime | None,
        source: str,
    ) -> bool:
        timestamp_value = observed_at or datetime.now(UTC)
        if timestamp_value.tzinfo is None:
            timestamp_value = timestamp_value.replace(tzinfo=UTC)
        timestamp = timestamp_value.astimezone(UTC).isoformat()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO outcomes (transaction_id, is_fraud, observed_at, source)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(transaction_id) DO UPDATE SET
                        is_fraud=excluded.is_fraud,
                        observed_at=excluded.observed_at,
                        source=excluded.source
                    """,
                    (transaction_id, int(is_fraud), timestamp, source),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def performance(self, minimum_samples: int = 30) -> dict[str, object]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT o.is_fraud, s.probability, s.decision
                FROM outcomes o JOIN scoring_events s USING (transaction_id)
                ORDER BY o.observed_at
                """
            ).fetchall()

        sample_count = len(rows)
        if sample_count < minimum_samples:
            return {
                "sample_count": sample_count,
                "minimum_samples": minimum_samples,
                "ready": False,
                "metrics": {},
            }

        labels = np.asarray([row[0] for row in rows], dtype=int)
        probabilities = np.asarray([row[1] for row in rows], dtype=float)
        blocked = np.asarray([row[2] == "block" for row in rows], dtype=int)
        tn, fp, fn, tp = confusion_matrix(labels, blocked, labels=[0, 1]).ravel()
        metrics: dict[str, float | int] = {
            "fraud_prevalence": round(float(labels.mean()), 6),
            "precision": round(float(precision_score(labels, blocked, zero_division=0)), 6),
            "recall": round(float(recall_score(labels, blocked, zero_division=0)), 6),
            "false_positive_rate": round(float(fp / max(fp + tn, 1)), 6),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
        }
        if len(np.unique(labels)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(labels, probabilities)), 6)
            metrics["pr_auc"] = round(float(average_precision_score(labels, probabilities)), 6)
        return {
            "sample_count": sample_count,
            "minimum_samples": minimum_samples,
            "ready": True,
            "metrics": metrics,
        }
