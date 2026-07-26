from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: Literal["approve", "review", "block"]
    threshold: float
    model_version: str
    drift_warning: bool


class DriftFeature(BaseModel):
    feature: str
    psi: float
    status: Literal["stable", "moderate", "significant"]


class DriftResponse(BaseModel):
    sample_count: int
    minimum_samples: int
    warning: bool
    features: list[DriftFeature]
