import hashlib
import json
from dataclasses import dataclass
from typing import cast

from fraudshield.audit import AuditScore, AuditStore
from fraudshield.model import ModelBundle
from fraudshield.monitoring import DriftMonitor
from fraudshield.schemas import Decision, Transaction


@dataclass(frozen=True)
class ScoreResult:
    transaction_id: str
    fraud_probability: float
    decision: Decision
    risk_signals: list[str]
    idempotent_replay: bool


@dataclass(frozen=True)
class ScoreBatchResult:
    scores: list[ScoreResult]
    drift_warning: bool


def payload_sha256(transaction: Transaction) -> str:
    canonical = json.dumps(
        transaction.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def risk_signals(transaction: Transaction) -> list[str]:
    """Return transparent input flags, not causal model explanations."""
    signals = []
    if transaction.amount / transaction.avg_amount_30d >= 4:
        signals.append("amount_far_above_customer_average")
    if transaction.transactions_last_24h >= 10:
        signals.append("high_transaction_velocity")
    if transaction.hour <= 4:
        signals.append("unusual_hour")
    if transaction.account_age_days <= 14:
        signals.append("new_account")
    if transaction.is_foreign:
        signals.append("foreign_transaction")
    if transaction.device_type == "unknown":
        signals.append("unknown_device")
    if transaction.distance_from_home_km >= 500:
        signals.append("far_from_home")
    return signals


class FraudScoringService:
    """Framework-independent scoring and audit orchestration."""

    def __init__(
        self,
        bundle: ModelBundle,
        monitor: DriftMonitor,
        audit: AuditStore,
    ) -> None:
        self.bundle = bundle
        self.monitor = monitor
        self.audit = audit

    def score(self, transactions: list[Transaction], request_id: str) -> ScoreBatchResult:
        payloads = [transaction.model_dump() for transaction in transactions]
        probabilities = self.bundle.predict_probability(payloads)
        decisions = self.bundle.decide(probabilities)

        audit_events = [
            AuditScore(
                transaction_id=transaction.transaction_id,
                model_version=self.bundle.model_version,
                probability=float(probability),
                decision=cast(Decision, str(decision)),
                request_id=request_id,
                payload_sha256=payload_sha256(transaction),
            )
            for transaction, probability, decision in zip(
                transactions, probabilities, decisions, strict=True
            )
        ]
        replayed_ids = self.audit.record_scores(audit_events)
        self.monitor.observe_many(payloads)
        drift_report = self.monitor.report()
        scores = [
            ScoreResult(
                transaction_id=transaction.transaction_id,
                fraud_probability=float(probability),
                decision=cast(Decision, str(decision)),
                risk_signals=risk_signals(transaction),
                idempotent_replay=transaction.transaction_id in replayed_ids,
            )
            for transaction, probability, decision in zip(
                transactions, probabilities, decisions, strict=True
            )
        ]
        return ScoreBatchResult(scores=scores, drift_warning=drift_report.warning)
