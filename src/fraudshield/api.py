import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from fraudshield import __version__
from fraudshield.audit import AuditStore
from fraudshield.config import Settings
from fraudshield.errors import (
    AuditUnavailableError,
    DomainError,
    ModelUnavailableError,
    TransactionNotFoundError,
)
from fraudshield.logging import configure_logger
from fraudshield.model import ModelBundle
from fraudshield.monitoring import DriftMonitor
from fraudshield.schemas import (
    BatchPredictionResponse,
    BatchScoreRequest,
    DriftResponse,
    HealthResponse,
    ModelMetadataResponse,
    OutcomeRequest,
    OutcomeResponse,
    PerformanceResponse,
    PredictionResponse,
    ProblemDetail,
    Transaction,
    ValidationIssue,
)
from fraudshield.service import FraudScoringService
from fraudshield.telemetry import Telemetry

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,80}$")
SCORING_ERRORS: dict[int | str, dict[str, Any]] = {
    409: {"model": ProblemDetail, "description": "Transaction idempotency conflict"},
    422: {"model": ProblemDetail, "description": "Request validation failed"},
    503: {"model": ProblemDetail, "description": "Model unavailable"},
}


def _problem_response(
    request: Request,
    *,
    status: int,
    title: str,
    detail: str,
    error_code: str,
    violations: list[ValidationIssue] | None = None,
) -> JSONResponse:
    problem = ProblemDetail(
        type=f"urn:fraudshield:error:{error_code}",
        title=title,
        status=status,
        detail=detail,
        instance=request.url.path,
        request_id=request.state.request_id,
        error_code=error_code,
        violations=violations or [],
    )
    return JSONResponse(
        status_code=status,
        content=problem.model_dump(),
        media_type="application/problem+json",
        headers={"X-Request-ID": request.state.request_id},
    )


def create_app(
    model_path: str | Path | None = None,
    audit_path: str | Path | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    runtime_settings = settings or Settings.from_env()
    if model_path is not None:
        runtime_settings = replace(runtime_settings, model_path=Path(model_path))
    if audit_path is not None:
        runtime_settings = replace(runtime_settings, audit_path=Path(audit_path))
    logger = configure_logger(runtime_settings)
    telemetry = Telemetry.create()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        audit = AuditStore(runtime_settings.audit_path)
        bundle = (
            ModelBundle.load(runtime_settings.model_path)
            if runtime_settings.model_path.exists()
            else None
        )
        monitor = DriftMonitor(bundle.reference_profile) if bundle else None
        scorer = FraudScoringService(bundle, monitor, audit) if bundle and monitor else None
        app.state.settings = runtime_settings
        app.state.audit = audit
        app.state.bundle = bundle
        app.state.monitor = monitor
        app.state.scorer = scorer
        logger.info(
            "service_started",
            extra={
                "environment": runtime_settings.environment,
                "model_loaded": bundle is not None,
                "audit_schema_version": audit.schema_version,
            },
        )
        yield
        logger.info("service_stopped", extra={"environment": runtime_settings.environment})

    app = FastAPI(
        title="FraudShield",
        version=__version__,
        description="Calibrated payment fraud decisions with drift and outcome monitoring.",
        lifespan=lifespan,
    )

    @app.exception_handler(DomainError)
    async def domain_error_handler(request: Request, error: DomainError) -> JSONResponse:
        logger.warning(
            "domain_error",
            extra={
                "request_id": request.state.request_id,
                "error_code": error.error_code,
                "status": error.status_code,
            },
        )
        return _problem_response(
            request,
            status=error.status_code,
            title=error.title,
            detail=error.detail,
            error_code=error.error_code,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        violations = [
            ValidationIssue(
                location=".".join(str(part) for part in issue["loc"]),
                message=str(issue["msg"]),
                code=str(issue["type"]),
            )
            for issue in error.errors()
        ]
        return _problem_response(
            request,
            status=422,
            title="Request validation failed",
            detail="One or more request fields are invalid",
            error_code="request_validation_failed",
            violations=violations,
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
        logger.error(
            "unhandled_error",
            extra={"request_id": request.state.request_id, "error_code": "internal_error"},
        )
        return _problem_response(
            request,
            status=500,
            title="Internal server error",
            detail="An unexpected error occurred",
            error_code="internal_error",
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next: RequestResponseEndpoint) -> Response:
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if REQUEST_ID_PATTERN.fullmatch(supplied) else str(uuid4())
        request.state.request_id = request_id
        started = perf_counter()
        telemetry.requests_in_progress.inc()
        try:
            response = await call_next(request)
        except Exception:
            duration = perf_counter() - started
            route = request.scope.get("route")
            route_path = getattr(route, "path", "unmatched")
            telemetry.http_requests.labels(
                method=request.method, route=route_path, status="500"
            ).inc()
            telemetry.http_latency.labels(method=request.method, route=route_path).observe(duration)
            logger.exception(
                "request_failed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "route": route_path,
                    "status": 500,
                    "duration_ms": round(duration * 1000, 3),
                },
            )
            raise
        finally:
            telemetry.requests_in_progress.dec()
        duration = perf_counter() - started
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        telemetry.http_requests.labels(
            method=request.method,
            route=route_path,
            status=str(response.status_code),
        ).inc()
        telemetry.http_latency.labels(method=request.method, route=route_path).observe(duration)
        logger.info(
            "request_completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "route": route_path,
                "status": response.status_code,
                "duration_ms": round(duration * 1000, 3),
            },
        )
        response.headers["X-Request-ID"] = request_id
        return response

    app.mount("/metrics", make_asgi_app(registry=telemetry.registry))

    def score_transactions(
        transactions: list[Transaction], request: Request, endpoint: str
    ) -> list[PredictionResponse]:
        scorer: FraudScoringService | None = request.app.state.scorer
        bundle: ModelBundle | None = request.app.state.bundle
        if scorer is None or bundle is None:
            raise ModelUnavailableError("The scoring model is not loaded")

        started = perf_counter()
        result = scorer.score(transactions, request.state.request_id)
        predictions = [
            PredictionResponse(
                transaction_id=score.transaction_id,
                fraud_probability=round(score.fraud_probability, 6),
                decision=score.decision,
                review_threshold=round(bundle.policy.review_threshold, 6),
                block_threshold=round(bundle.policy.block_threshold, 6),
                model_version=bundle.model_version,
                drift_warning=result.drift_warning,
                risk_signals=score.risk_signals,
                idempotent_replay=score.idempotent_replay,
                request_id=request.state.request_id,
            )
            for score in result.scores
        ]
        for prediction in predictions:
            telemetry.score_requests.labels(decision=prediction.decision).inc()
            telemetry.predicted_probability.observe(prediction.fraud_probability)
        telemetry.batch_size.observe(len(transactions))
        telemetry.score_latency.labels(endpoint=endpoint).observe(perf_counter() - started)
        telemetry.drift_warning.set(int(result.drift_warning))
        return predictions

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "FraudShield", "version": __version__, "docs": "/docs"}

    @app.get("/live")
    def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": ProblemDetail, "description": "Dependency unavailable"}},
    )
    def health(request: Request) -> HealthResponse:
        bundle: ModelBundle | None = request.app.state.bundle
        audit: AuditStore = request.app.state.audit
        if bundle is None:
            raise ModelUnavailableError(f"Model artifact not found: {runtime_settings.model_path}")
        if not audit.ping():
            raise AuditUnavailableError("The audit store failed its readiness check")
        return HealthResponse(
            status="ready",
            model_version=bundle.model_version,
            audit_schema_version=audit.schema_version,
        )

    @app.get(
        "/v1/model",
        response_model=ModelMetadataResponse,
        responses={503: {"model": ProblemDetail, "description": "Model unavailable"}},
    )
    def model_metadata(request: Request) -> ModelMetadataResponse:
        bundle: ModelBundle | None = request.app.state.bundle
        if bundle is None:
            raise ModelUnavailableError("The scoring model is not loaded")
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

    @app.post("/v1/score", response_model=PredictionResponse, responses=SCORING_ERRORS)
    def score(transaction: Transaction, request: Request) -> PredictionResponse:
        return score_transactions([transaction], request, "single")[0]

    @app.post(
        "/v1/score/batch",
        response_model=BatchPredictionResponse,
        responses=SCORING_ERRORS,
    )
    def score_batch(batch: BatchScoreRequest, request: Request) -> BatchPredictionResponse:
        predictions = score_transactions(batch.transactions, request, "batch")
        return BatchPredictionResponse(
            predictions=predictions,
            model_version=predictions[0].model_version,
            request_id=request.state.request_id,
        )

    @app.post(
        "/v1/outcomes",
        response_model=OutcomeResponse,
        responses={
            404: {"model": ProblemDetail, "description": "Transaction not found"},
            422: {"model": ProblemDetail, "description": "Request validation failed"},
        },
    )
    def record_outcome(outcome: OutcomeRequest, request: Request) -> OutcomeResponse:
        audit: AuditStore = request.app.state.audit
        accepted = audit.record_outcome(
            transaction_id=outcome.transaction_id,
            is_fraud=outcome.is_fraud,
            observed_at=outcome.observed_at,
            source=outcome.source,
        )
        if not accepted:
            raise TransactionNotFoundError(
                f"Transaction {outcome.transaction_id!r} has not been scored"
            )
        telemetry.outcomes.labels(
            source=outcome.source, is_fraud=str(outcome.is_fraud).lower()
        ).inc()
        return OutcomeResponse(
            transaction_id=outcome.transaction_id,
            accepted=True,
            request_id=request.state.request_id,
        )

    @app.get(
        "/v1/monitoring/drift",
        response_model=DriftResponse,
        responses={503: {"model": ProblemDetail, "description": "Model unavailable"}},
    )
    def drift(request: Request) -> DriftResponse:
        monitor: DriftMonitor | None = request.app.state.monitor
        if monitor is None:
            raise ModelUnavailableError("The drift monitor has no model reference profile")
        return monitor.report()

    @app.get("/v1/monitoring/performance", response_model=PerformanceResponse)
    def performance(request: Request) -> PerformanceResponse:
        audit: AuditStore = request.app.state.audit
        return PerformanceResponse.model_validate(
            audit.performance(runtime_settings.performance_minimum_samples)
        )

    return app


app = create_app()
