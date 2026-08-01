from collections import deque
from threading import Lock

import numpy as np

from fraudshield.features import DRIFT_FEATURES, prepare_features
from fraudshield.schemas import DriftFeature, DriftResponse


def build_reference_profile(frame, bins: int = 10) -> dict[str, dict[str, list[float]]]:
    prepared = prepare_features(frame)
    profile = {}
    for feature in DRIFT_FEATURES:
        values = prepared[feature].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            edges = np.linspace(values.min() - 1, values.max() + 1, 3)
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(values, bins=edges)
        proportions = counts / max(counts.sum(), 1)
        profile[feature] = {"edges": edges.tolist(), "proportions": proportions.tolist()}
    return profile


def population_stability_index(values: np.ndarray, reference: dict[str, list[float]]) -> float:
    counts, _ = np.histogram(values, bins=np.asarray(reference["edges"], dtype=float))
    actual = counts / max(counts.sum(), 1)
    expected = np.asarray(reference["proportions"], dtype=float)
    epsilon = 1e-6
    return float(np.sum((actual - expected) * np.log((actual + epsilon) / (expected + epsilon))))


class DriftMonitor:
    def __init__(
        self,
        reference_profile: dict[str, dict[str, list[float]]],
        window_size: int = 500,
        minimum_samples: int = 50,
    ) -> None:
        self.reference_profile = reference_profile
        self.minimum_samples = minimum_samples
        self._window: deque[dict[str, float]] = deque(maxlen=window_size)
        self._lock = Lock()

    def observe(self, record: dict[str, object]) -> None:
        self.observe_many([record])

    def observe_many(self, records: list[dict[str, object]]) -> None:
        prepared = prepare_features(records)
        values = [
            {feature: float(row[feature]) for feature in DRIFT_FEATURES}
            for _, row in prepared.iterrows()
        ]
        with self._lock:
            self._window.extend(values)

    def report(self) -> DriftResponse:
        with self._lock:
            snapshot = list(self._window)
        if len(snapshot) < self.minimum_samples:
            return DriftResponse(
                sample_count=len(snapshot),
                minimum_samples=self.minimum_samples,
                warning=False,
                features=[],
            )

        features = []
        for feature in DRIFT_FEATURES:
            psi = population_stability_index(
                np.asarray([item[feature] for item in snapshot]),
                self.reference_profile[feature],
            )
            status = "significant" if psi >= 0.25 else "moderate" if psi >= 0.1 else "stable"
            features.append(DriftFeature(feature=feature, psi=round(psi, 4), status=status))
        return DriftResponse(
            sample_count=len(snapshot),
            minimum_samples=self.minimum_samples,
            warning=any(item.status == "significant" for item in features),
            features=features,
        )
