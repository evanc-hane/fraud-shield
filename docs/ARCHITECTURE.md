# Architecture

FraudShield separates offline training, synchronous inference, and asynchronous outcome
feedback while reusing one feature transformation implementation.

## Offline path

1. The deterministic generator produces 180 days of ordered authorizations and labels,
   including moderate late-window drift.
2. Four non-overlapping temporal windows are created: 60% fit, 15% calibration, 10%
   policy validation, and 15% final holdout.
3. A class-weighted `HistGradientBoostingClassifier` learns numeric and categorical
   interactions from the earliest window only.
4. Isotonic regression is fitted on the next window. Policy thresholds are selected on
   the third window under explicit block precision/recall and intervention-recall rules.
5. The latest window is evaluated once. The pipeline, calibrator, policy, feature schema,
   metrics, data SHA-256, creation time, and PSI reference profile form one artifact.
6. Artifact loading rejects incompatible format or feature-schema versions.

This layout prevents future rows from influencing fitting, calibration, or policy tuning.

## Online path

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Service as Scoring service
    participant Model as ModelBundle
    participant Audit as SQLite audit store
    participant Monitor as PSI / Prometheus

    Client->>API: POST /v1/score or /batch
    API->>API: Validate contract + request ID
    API->>Service: Validated transactions + request ID
    Service->>Model: Vectorized transform, score, decide
    Model-->>Service: Calibrated probabilities + decisions
    Service->>Audit: Transactional score records + payload hashes
    Service->>Monitor: Accepted feature observations
    Service-->>API: Scores, replay state, drift warning
    API->>Monitor: HTTP and scoring telemetry
    API-->>Client: Typed response + X-Request-ID
    Client->>API: POST /v1/outcomes (later)
    API->>Audit: Upsert delayed label
    Audit-->>API: Label-joined live metrics
```

`/live` verifies the process. `/health` is a readiness check and returns HTTP 503 when
the model is missing. Batch requests are bounded at 500 and use one vectorized model call.

## Service boundaries

- `config`: validates paths, environment, logging, and monitoring sample floor.
- `api`: maps HTTP/OpenAPI contracts, request context, readiness, and telemetry.
- `service`: framework-independent scoring, risk flags, and audit orchestration.
- `audit`: persistence, forward migrations, idempotency, and delayed-label joins.
- `model`: versioned artifact contract, calibrated inference, and decision policy.
- `telemetry`: Prometheus collectors with bounded label cardinality.

Domain failures map to RFC 9457-style Problem Details with stable error codes. FastAPI
validation uses the same contract. JSON logs carry request ID, route template, status,
and latency without logging transaction features.

## State and concurrency

SQLite uses WAL mode, foreign keys, a busy timeout, forward `user_version` migrations,
and one connection per operation. Only score metadata and a one-way payload SHA-256 are
stored; raw transaction/user features are excluded. An immediate transaction checks the
whole batch before writing: exact retries increment replay metadata, while a reused ID
with a different payload or model fails atomically with HTTP 409.

The PSI window is intentionally process-local. Run one API worker for the demo image.
A horizontally scaled deployment should publish score events to a durable stream and
aggregate drift/performance centrally.

## Monitoring semantics

- PSI below 0.10: stable
- PSI from 0.10 to 0.25: moderate drift
- PSI at or above 0.25: significant drift
- Performance remains `ready=false` until 30 delayed labels are available.
- ROC-AUC and PR-AUC are omitted when labeled traffic contains only one class.

PSI reports covariate movement, not model correctness. Label-joined metrics report only
the observed subset and may be biased by label delay.

## Production boundary

The next system boundary would add Kafka/Redpanda, a point-in-time-correct feature store,
an authenticated/rate-limited gateway, an encrypted managed database, signed artifacts,
centralized telemetry, fairness/slice analysis, review-queue capacity optimization,
canary deployment, and automated rollback.
