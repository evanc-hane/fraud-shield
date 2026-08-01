import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraudshield.features import RAW_FEATURES, prepare_features

ARTIFACT_FORMAT_VERSION = 2
FEATURE_SCHEMA_VERSION = "transaction.v1"


@dataclass(frozen=True)
class DecisionPolicy:
    review_threshold: float
    block_threshold: float
    target_intervention_recall: float
    minimum_block_precision: float
    minimum_block_recall: float
    false_negative_cost: float
    false_positive_cost: float
    review_cost: float

    def __post_init__(self) -> None:
        if not 0 <= self.review_threshold <= self.block_threshold <= 1:
            raise ValueError("Decision thresholds must satisfy 0 <= review <= block <= 1")
        if not all(
            0 <= value <= 1
            for value in (
                self.target_intervention_recall,
                self.minimum_block_precision,
                self.minimum_block_recall,
            )
        ):
            raise ValueError("Decision policy constraints must be probabilities")


@dataclass
class ModelBundle:
    pipeline: Any
    calibrator: Any
    policy: DecisionPolicy
    model_version: str
    created_at: str
    training_data_sha256: str
    reference_profile: dict[str, dict[str, list[float]]]
    metrics: dict[str, float]
    artifact_format_version: int = ARTIFACT_FORMAT_VERSION
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    raw_features: tuple[str, ...] = tuple(RAW_FEATURES)

    @property
    def threshold(self) -> float:
        """Compatibility alias for the block threshold."""
        return self.policy.block_threshold

    def predict_probability(self, records: pd.DataFrame | list[dict[str, object]]) -> np.ndarray:
        raw_probability = self.pipeline.predict_proba(prepare_features(records))[:, 1]
        return np.asarray(self.calibrator.predict(raw_probability), dtype=float).clip(0, 1)

    def decide(self, probabilities: np.ndarray) -> np.ndarray:
        return np.where(
            probabilities >= self.policy.block_threshold,
            "block",
            np.where(probabilities >= self.policy.review_threshold, "review", "approve"),
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        joblib.dump(self, temporary)
        os.replace(temporary, destination)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError("Artifact is not a FraudShield ModelBundle")
        if loaded.artifact_format_version != ARTIFACT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported artifact format {loaded.artifact_format_version}; "
                f"expected {ARTIFACT_FORMAT_VERSION}"
            )
        if loaded.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported feature schema {loaded.feature_schema_version!r}; "
                f"expected {FEATURE_SCHEMA_VERSION!r}"
            )
        if tuple(loaded.raw_features) != tuple(RAW_FEATURES):
            raise ValueError("Artifact raw-feature contract does not match the service")
        if not 0 <= loaded.policy.review_threshold <= loaded.policy.block_threshold <= 1:
            raise ValueError("Artifact contains an invalid decision policy")
        return loaded
