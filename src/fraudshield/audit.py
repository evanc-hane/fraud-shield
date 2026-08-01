import sqlite3
from collections.abc import Iterable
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


class AuditStore:
    """Privacy-minimal persistence for scores and delayed fraud outcomes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS scoring_events (
                    transaction_id TEXT PRIMARY KEY,
                    model_version TEXT NOT NULL,
                    probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
                    decision TEXT NOT NULL CHECK(decision IN ('approve', 'review', 'block')),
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
                CREATE INDEX IF NOT EXISTS idx_scores_model ON scoring_events(model_version);
                CREATE INDEX IF NOT EXISTS idx_outcomes_observed ON outcomes(observed_at);
                """
            )

    def record_scores(self, events: Iterable[dict[str, object]]) -> None:
        now = datetime.now(UTC).isoformat()
        rows = [
            (
                str(event["transaction_id"]),
                str(event["model_version"]),
                float(event["probability"]),
                str(event["decision"]),
                now,
                now,
                str(event["request_id"]),
            )
            for event in events
        ]
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO scoring_events (
                    transaction_id, model_version, probability, decision,
                    scored_at, last_scored_at, request_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(transaction_id) DO UPDATE SET
                    last_scored_at=excluded.last_scored_at,
                    request_id=excluded.request_id,
                    score_count=scoring_events.score_count + 1
                """,
                rows,
            )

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
