from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


@dataclass(frozen=True)
class Telemetry:
    registry: CollectorRegistry
    http_requests: Counter
    http_latency: Histogram
    requests_in_progress: Gauge
    score_requests: Counter
    score_latency: Histogram
    batch_size: Histogram
    predicted_probability: Histogram
    outcomes: Counter
    drift_warning: Gauge

    @classmethod
    def create(cls) -> "Telemetry":
        registry = CollectorRegistry()
        return cls(
            registry=registry,
            http_requests=Counter(
                "fraudshield_http_requests_total",
                "HTTP requests by method, route, and status.",
                ["method", "route", "status"],
                registry=registry,
            ),
            http_latency=Histogram(
                "fraudshield_http_request_duration_seconds",
                "HTTP request latency by method and route.",
                ["method", "route"],
                registry=registry,
            ),
            requests_in_progress=Gauge(
                "fraudshield_http_requests_in_progress",
                "HTTP requests currently being processed.",
                registry=registry,
            ),
            score_requests=Counter(
                "fraudshield_score_requests_total",
                "Scored transactions by decision.",
                ["decision"],
                registry=registry,
            ),
            score_latency=Histogram(
                "fraudshield_score_latency_seconds",
                "Fraud scoring endpoint latency.",
                ["endpoint"],
                registry=registry,
            ),
            batch_size=Histogram(
                "fraudshield_batch_size",
                "Transactions per scoring request.",
                buckets=(1, 5, 10, 25, 50, 100, 250, 500),
                registry=registry,
            ),
            predicted_probability=Histogram(
                "fraudshield_predicted_probability",
                "Distribution of predicted fraud probabilities.",
                buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
                registry=registry,
            ),
            outcomes=Counter(
                "fraudshield_outcomes_total",
                "Delayed fraud outcomes by source and label.",
                ["source", "is_fraud"],
                registry=registry,
            ),
            drift_warning=Gauge(
                "fraudshield_drift_warning",
                "Whether significant PSI drift is present.",
                registry=registry,
            ),
        )
