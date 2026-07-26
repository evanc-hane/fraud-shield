import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, make_asgi_app

from fraudshield import __version__
from fraudshield.model import ModelBundle
from fraudshield.monitoring import DriftMonitor
from fraudshield.schemas import DriftResponse, PredictionResponse, Transaction


def create_app(model_path: str | Path | None = None) -> FastAPI:
    artifact_path = Path(
        model_path or os.getenv("FRAUDSHIELD_MODEL_PATH", "artifacts/model.joblib")
    )
    registry = CollectorRegistry()
    score_requests = Counter(
        "fraudshield_score_requests_total",
        "Scoring requests by decision.",
        ["decision"],
        registry=registry,
    )
    score_latency = Histogram(
        "fraudshield_score_latency_seconds",
        "Fraud scoring latency.",
        registry=registry,
    )
    predicted_probability = Histogram(
        "fraudshield_predicted_probability",
        "Distribution of predicted fraud probabilities.",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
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
        yield

    app = FastAPI(
        title="FraudShield",
        version=__version__,
        description="Real-time payment fraud scoring with drift monitoring.",
        lifespan=lifespan,
    )
    app.mount("/metrics", make_asgi_app(registry=registry))

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "FraudShield", "version": __version__, "docs": "/docs"}

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        if request.app.state.bundle is None:
            raise HTTPException(
                status_code=503, detail=f"Model artifact not found: {artifact_path}"
            )
        return {
            "status": "healthy",
            "model_version": request.app.state.bundle.model_version,
        }

    @app.post("/v1/score", response_model=PredictionResponse)
    def score(transaction: Transaction, request: Request) -> PredictionResponse:
        bundle: ModelBundle | None = request.app.state.bundle
        monitor: DriftMonitor | None = request.app.state.monitor
        if bundle is None or monitor is None:
            raise HTTPException(status_code=503, detail="Model is unavailable")

        started = perf_counter()
        payload = transaction.model_dump()
        probability = float(bundle.predict_probability([payload])[0])
        if probability >= bundle.threshold:
            decision = "block"
        elif probability >= bundle.threshold * 0.55:
            decision = "review"
        else:
            decision = "approve"
        monitor.observe(payload)
        report = monitor.report()

        score_requests.labels(decision=decision).inc()
        predicted_probability.observe(probability)
        score_latency.observe(perf_counter() - started)
        drift_warning.set(int(report.warning))
        return PredictionResponse(
            transaction_id=transaction.transaction_id,
            fraud_probability=round(probability, 6),
            decision=decision,
            threshold=round(bundle.threshold, 4),
            model_version=bundle.model_version,
            drift_warning=report.warning,
        )

    @app.get("/v1/monitoring/drift", response_model=DriftResponse)
    def drift(request: Request) -> DriftResponse:
        monitor: DriftMonitor | None = request.app.state.monitor
        if monitor is None:
            raise HTTPException(status_code=503, detail="Model is unavailable")
        return monitor.report()

    return app


app = create_app()
