# Architecture

FraudShield separates offline model development from online scoring while sharing
one feature transformation implementation.

## Offline path

1. The deterministic generator creates raw payment authorization records and a
   delayed fraud label.
2. Data is split into fit, validation and holdout partitions with stratification.
3. Numeric features are standardized and categorical values are one-hot encoded.
4. A class-weighted histogram gradient boosting classifier learns nonlinear risk
   interactions.
5. The validation partition selects an F1-maximizing threshold subject to a
   minimum-recall constraint.
6. The untouched holdout partition produces the final report.
7. The fitted pipeline, threshold, metrics and drift reference profile are stored
   together in a versioned model bundle.

## Online path

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Model
    participant Monitor as PSI Monitor
    participant Metrics as Prometheus

    Client->>API: POST /v1/score
    API->>API: Validate transaction
    API->>Model: Transform + predict probability
    Model-->>API: Fraud probability
    API->>API: Apply review/block thresholds
    API->>Monitor: Add feature observation
    API->>Metrics: Record decision, latency and score
    API-->>Client: Typed risk decision
```

The API fails readiness with HTTP 503 if the model artifact is absent. Invalid
features fail before scoring because the request schema forbids unknown fields and
bounds numeric inputs.

## Monitoring

The model artifact contains decile bins and expected proportions for four
high-signal numeric features. The API keeps a bounded rolling window and computes
Population Stability Index after 50 observations:

- PSI below 0.10: stable
- PSI from 0.10 to 0.25: moderate drift
- PSI at or above 0.25: significant drift

PSI indicates distribution movement, not model quality. Production monitoring
would also join delayed fraud labels, calculate slice metrics and track business
costs.

## Production gaps

- Synthetic, randomly split data must be replaced with temporally ordered events.
- In-memory monitoring state must move to durable stream processing.
- Model artifacts need a signed registry rather than local pickle files.
- Authentication, rate limiting and idempotency are required at the API boundary.
- Decisions need human review, reason codes, fairness analysis and audit logs.

