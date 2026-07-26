from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraudshield.features import prepare_features


@dataclass
class ModelBundle:
    pipeline: Any
    threshold: float
    model_version: str
    reference_profile: dict[str, dict[str, list[float]]]
    metrics: dict[str, float]

    def predict_probability(self, records: pd.DataFrame | list[dict[str, object]]) -> np.ndarray:
        return self.pipeline.predict_proba(prepare_features(records))[:, 1]

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError("Artifact is not a FraudShield ModelBundle")
        return loaded
