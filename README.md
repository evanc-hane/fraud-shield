# FraudShield

[![CI](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FraudShield is a production-oriented payment fraud ML service. It trains a calibrated
gradient-boosting model on chronological data, applies cost-aware review/block policy
guardrails, serves vectorized predictions, and closes the monitoring loop when delayed
fraud labels arrive.

> This is a synthetic-data portfolio benchmark, not a system for real financial decisions.

## Engineering highlights

| Layer | Implementation |
| --- | --- |
| Validation | Four chronological windows: fit, calibration, policy validation, holdout |
| Modeling | Class-weighted histogram gradient boosting and isotonic calibration |
| Serving | Typed single and batch (up to 500) FastAPI endpoints |
| Service design | Validated config, framework-independent service layer, typed domain errors |
| Reliability | DB migrations, payload-aware idempotency, RFC 9457 errors, JSON logs |
| Monitoring | Rolling PSI, delayed-label metrics, bounded Prometheus dimensions |
| Delivery | 92% coverage, Mypy, Python 3.11/3.12 CI, wheel build, Docker, Dependabot |

```mermaid
flowchart LR
    subgraph Offline
        D[Chronological transactions] --> S[Temporal split]
        S --> T[Fit model]
        S --> C[Calibrate probabilities]
        S --> P[Validate decision policy]
        T --> A[Versioned artifact]
        C --> A
        P --> A
    end
    subgraph Online
        R[Single or batch request] --> V[Pydantic contract]
        V --> SV[Scoring service]
        SV --> A
        SV --> O[Approve / Review / Block]
        O --> Q[Versioned audit store]
        L[Delayed outcome] --> Q
        Q --> M[Drift and performance metrics]
    end
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"

fraudshield-train --rows 50000
uvicorn fraudshield.api:app --reload
```

Open `http://localhost:8000/docs`, or run `docker compose up --build`.

## API surface

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/score` | Score one authorization |
| `POST /v1/score/batch` | Vectorized scoring for 1-500 authorizations |
| `POST /v1/outcomes` | Attach a delayed fraud/non-fraud label |
| `GET /v1/model` | Artifact lineage, schema version, and policy metadata |
| `GET /v1/monitoring/drift` | Rolling feature PSI |
| `GET /v1/monitoring/performance` | Metrics computed only from labeled traffic |
| `GET /metrics` | Prometheus exposition |
| `GET /live`, `GET /health` | Liveness and dependency readiness |

Every response carries `X-Request-ID`. Exact transaction retries return
`idempotent_replay=true`; reusing an ID with another payload or model returns HTTP 409
without modifying the batch. Errors follow one `application/problem+json` contract.
The audit DB excludes raw features and user IDs and stores only a payload SHA-256.

## Software engineering design

- `config.py` validates environment-driven configuration once at app construction.
- `service.py` owns scoring orchestration without importing FastAPI, keeping domain logic
  independently testable.
- `audit.py` uses forward SQLite migrations, WAL mode, transactional batch writes, foreign
  keys, and payload fingerprints for idempotency enforcement.
- `telemetry.py` centralizes bounded-cardinality metrics; request middleware emits JSON
  logs with request ID, route template, status, and duration—not transaction features.
- OpenAPI contract tests protect versioned routes and machine-readable error schemas.
- CI tests Python 3.11/3.12, enforces 85% coverage, runs Mypy/Ruff, builds and installs the
  wheel, validates a trained artifact, and builds the non-root container.

## Reproducible benchmark

The committed report comes from seed 42 and 50,000 synthetic transactions. The latest
15% by event time is touched once as the holdout window.

| Holdout metric | Result |
| --- | ---: |
| ROC-AUC | 0.8005 |
| PR-AUC | 0.2169 |
| Brier score | 0.0462 |
| Expected calibration error | 0.0115 |
| Block precision | 0.2860 |
| Block recall | 0.3071 |
| Block false-positive rate | 0.0440 |
| Review + block fraud capture | 0.6855 |

Holdout fraud prevalence is 5.43%, so PR-AUC is 4.0x the random baseline. Isotonic
calibration lowers holdout Brier score from 0.1563 to 0.0462. These synthetic rates
illustrate explicit tradeoffs, not real-world business targets.

```bash
fraudshield-train --rows 50000 --seed 42 --report reports/evaluation.json
pytest --cov=fraudshield --cov-fail-under=85
ruff check . && ruff format --check . && mypy
python -m build
```

See the [evaluation report](reports/evaluation.json), [model card](docs/MODEL_CARD.md),
[data card](docs/DATA_CARD.md), [architecture](docs/ARCHITECTURE.md),
[operations runbook](docs/OPERATIONS.md), [contributing guide](CONTRIBUTING.md), and
[security policy](SECURITY.md).

## Resume-ready summary

- Built an end-to-end fraud ML service with leakage-resistant temporal validation,
  isotonic calibration, and cost-aware approve/review/block policy guardrails.
- Implemented vectorized FastAPI inference, schema migrations, payload-aware idempotency,
  delayed-label feedback, structured logging, PSI drift detection, and Prometheus metrics.
- Established delivery gates across Python 3.11/3.12 with typed service boundaries,
  OpenAPI contract tests, 92% coverage, wheel packaging, and non-root containers.
- Reached 0.8005 ROC-AUC and 0.2169 PR-AUC on a future 7,500-transaction holdout while
  maintaining a 4.40% hard-block false-positive rate in a reproducible 50K benchmark.

## Honest production boundary

The repository demonstrates production patterns, but real deployment still needs
representative governed data, authenticated gateway, distributed event processing,
signed model registry, fairness review, human appeal, load testing, and canary rollback.

## Author

Evan Cui — [GitHub](https://github.com/evanc-hane) —
[evan.cui1022@gmail.com](mailto:evan.cui1022@gmail.com)
