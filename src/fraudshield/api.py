import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, make_asgi_app

from fraudshield import __version__
from fraudshield.audit import AuditStore
from fraudshield.model import ModelBundle
from fraudshield.monitoring import DriftMonitor
from fraudshield.schemas import (
    BatchPredictionResponse,
    BatchScoreRequest,
    DriftResponse,
    ModelMetadataResponse,
    OutcomeRequest,
    OutcomeResponse,
    PerformanceResponse,
    PredictionResponse,
    Transaction,
)

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,80}$")


def _risk_signals(transaction: Transaction) -> list[str]:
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


def create_app(
    model_path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> FastAPI:
    artifact_path = Path(
        model_path or os.getenv("FRAUDSHIELD_MODEL_PATH", "artifacts/model.joblib")
    )
    database_path = Path(
        audit_path or os.getenv("FRAUDSHIELD_AUDIT_DB", "data/fraudshield-audit.db")
    )
    registry = CollectorRegistry()
    score_requests = Counter(
        "fraudshield_score_requests_total",
        "Scored transactions by decision.",
        ["decision"],
        registry=registry,
    )
    score_latency = Histogram(
        "fraudshield_score_latency_seconds",
        "Fraud scoring endpoint latency.",
        ["endpoint"],
        registry=registry,
    )
    batch_size = Histogram(
        "fraudshield_batch_size",
        "Transactions per scoring request.",
        buckets=(1, 5, 10, 25, 50, 100, 250, 500),
        registry=registry,
    )
    predicted_probability = Histogram(
        "fraudshield_predicted_probability",
        "Distribution of predicted fraud probabilities.",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
        registry=registry,
    )
    outcomes = Counter(
        "fraudshield_outcomes_total",
        "Delayed fraud outcomes by source and label.",
        ["source", "is_fraud"],
        registry=registry,
    )
    drift_warning = Gauge(
        "fraudshield_drift_warning",
        "Whether significant PSI drift is present.",
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = ModelBundle.load(artifact_path) if artifact_path.exists() else None
        app.state.monitor = (
            DriftMonitor(app.state.bundle.reference_profile) if app.state.bundle else None
        )
        app.state.audit = AuditStore(database_path)
        yield

    app = FastAPI(
        title="FraudShield",
        version=__version__,
        description="Calibrated payment fraud decisions with drift and outcome monitoring.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if REQUEST_ID_PATTERN.fullmatch(supplied) else str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    app.mount("/metrics", make_asgi_app(registry=registry))

    def score_transactions(
        transactions: list[Transaction], request: Request, endpoint: str
    ) -> list[PredictionResponse]:
        bundle: ModelBundle | None = request.app.state.bundle
        monitor: DriftMonitor | None = request.app.state.monitor
        audit: AuditStore = request.app.state.audit
        if bundle is None or monitor is None:
            raise HTTPException(status_code=503, detail="Model is unavailable")

        started = perf_counter()
        payloads = [transaction.model_dump() for transaction in transactions]
        probabilities = bundle.predict_probability(payloads)
        decisions = bundle.decide(probabilities)
        monitor.observe_many(payloads)
        report = monitor.report()
        request_id = request.state.request_id

        audit.record_scores(
            {
                "transaction_id": transaction.transaction_id,
                "model_version": bundle.model_version,
                "probability": float(probability),
                "decision": str(decision),
                "request_id": request_id,
            }
            for transaction, probability, decision in zip(
                transactions, probabilities, decisions, strict=True
            )
        )

        predictions = []
        for transaction, probability, decision in zip(
            transactions, probabilities, decisions, strict=True
        ):
            score_requests.labels(decision=str(decision)).inc()
            predicted_probability.observe(float(probability))
            predictions.append(
                PredictionResponse(
                    transaction_id=transaction.transaction_id,
                    fraud_probability=round(float(probability), 6),
                    decision=str(decision),
                    review_threshold=round(bundle.policy.review_threshold, 6),
                    block_threshold=round(bundle.policy.block_threshold, 6),
                    model_version=bundle.model_version,
                    drift_warning=report.warning,
                    risk_signals=_risk_signals(transaction),
                    request_id=request_id,
                )
            )
        batch_size.observe(len(transactions))
        score_latency.labels(endpoint=endpoint).observe(perf_counter() - started)
        drift_warning.set(int(report.warning))
        return predictions

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "FraudShield", "version": __version__, "docs": "/docs"}

    @app.get("/live")
    def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if request.app.state.bundle is None:
            raise HTTPException(
                status_code=503, detail=f"Model artifact not found: {artifact_path}"
            )
        return {
            "status": "ready",
            "model_version": request.app.state.bundle.model_version,
        }

    @app.get("/v1/model", response_model=ModelMetadataResponse)
    def model_metadata(request: Request) -> ModelMetadataResponse:
        bundle: ModelBundle | None = request.app.state.bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model is unavailable")
        return ModelMetadataResponse(
            model_version=bundle.model_version,
            artifact_format_version=bundle.artifact_format_version,
            feature_schema_version=bundle.feature_schema_version,
            created_at=bundle.created_at,
            training_data_sha256=bundle.training_data_sha256,
            review_threshold=bundle.policy.review_threshold,
            block_threshold=bundle.policy.block_threshold,
            holdout_metrics=bundle.metrics,
        )

    @app.post("/v1/score", response_model=PredictionResponse)
    def score(transaction: Transaction, request: Request) -> PredictionResponse:
        return score_transactions([transaction], request, "single")[0]

    @app.post("/v1/score/batch", response_model=BatchPredictionResponse)
    def score_batch(batch: BatchScoreRequest, request: Request) -> BatchPredictionResponse:
        predictions = score_transactions(batch.transactions, request, "batch")
        return BatchPredictionResponse(
            predictions=predictions,
            model_version=predictions[0].model_version,
            request_id=request.state.request_id,
        )

    @app.post("/v1/outcomes", response_model=OutcomeResponse)
    def record_outcome(outcome: OutcomeRequest, request: Request) -> OutcomeResponse:
        audit: AuditStore = request.app.state.audit
        accepted = audit.record_outcome(
            transaction_id=outcome.transaction_id,
            is_fraud=outcome.is_fraud,
            observed_at=outcome.observed_at,
            source=outcome.source,
        )
        if not accepted:
            raise HTTPException(status_code=404, detail="Transaction has not been scored")
        outcomes.labels(source=outcome.source, is_fraud=str(outcome.is_fraud).lower()).inc()
        return OutcomeResponse(
            transaction_id=outcome.transaction_id,
            accepted=True,
            request_id=request.state.request_id,
        )

    @app.get("/v1/monitoring/drift", response_model=DriftResponse)
    def drift(request: Request) -> DriftResponse:
        monitor: DriftMonitor | None = request.app.state.monitor
        if monitor is None:
            raise HTTPException(status_code=503, detail="Model is unavailable")
        return monitor.report()

    @app.get("/v1/monitoring/performance", response_model=PerformanceResponse)
    def performance(request: Request) -> PerformanceResponse:
        audit: AuditStore = request.app.state.audit
        return PerformanceResponse(**audit.performance())

    return app


app = create_app()
