from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Decision = Literal["approve", "review", "block"]


class Transaction(BaseModel):
    """Features available when a payment authorization is requested."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=80)
    user_id: str = Field(min_length=1, max_length=80)
    amount: float = Field(gt=0, le=1_000_000)
    merchant_category: Literal["grocery", "electronics", "travel", "entertainment", "fuel", "other"]
    country: str = Field(pattern=r"^[A-Z]{2}$")
    device_type: Literal["ios", "android", "web", "unknown"]
    channel: Literal["chip", "contactless", "online"]
    hour: int = Field(ge=0, le=23)
    account_age_days: int = Field(ge=0, le=30_000)
    transactions_last_24h: int = Field(ge=0, le=10_000)
    avg_amount_30d: float = Field(gt=0, le=1_000_000)
    distance_from_home_km: float = Field(ge=0, le=50_000)
    has_saved_card: bool
    is_foreign: bool


class BatchScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def require_unique_ids(self) -> "BatchScoreRequest":
        transaction_ids = [item.transaction_id for item in self.transactions]
        if len(transaction_ids) != len(set(transaction_ids)):
            raise ValueError("transaction_id values must be unique within a batch")
        return self


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: Decision
    review_threshold: float
    block_threshold: float
    model_version: str
    drift_warning: bool
    risk_signals: list[str]
    idempotent_replay: bool
    request_id: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    model_version: str
    request_id: str


class OutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=80)
    is_fraud: bool
    observed_at: datetime | None = None
    source: Literal["chargeback", "manual_review", "customer_report", "simulation"]


class OutcomeResponse(BaseModel):
    transaction_id: str
    accepted: bool
    request_id: str


class PerformanceResponse(BaseModel):
    sample_count: int
    minimum_samples: int
    ready: bool
    metrics: dict[str, float | int]


class ModelMetadataResponse(BaseModel):
    model_version: str
    artifact_format_version: int
    feature_schema_version: str
    created_at: str
    training_data_sha256: str
    review_threshold: float
    block_threshold: float
    holdout_metrics: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
    audit_schema_version: int


class ValidationIssue(BaseModel):
    location: str
    message: str
    code: str


class ProblemDetail(BaseModel):
    """RFC 9457-style machine-readable error response."""

    type: str
    title: str
    status: int
    detail: str
    instance: str
    request_id: str
    error_code: str
    violations: list[ValidationIssue] = Field(default_factory=list)


class DriftFeature(BaseModel):
    feature: str
    psi: float
    status: Literal["stable", "moderate", "significant"]


class DriftResponse(BaseModel):
    sample_count: int
    minimum_samples: int
    warning: bool
    features: list[DriftFeature]
