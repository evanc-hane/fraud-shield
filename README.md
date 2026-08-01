# FraudShield

[![CI](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FraudShield is a production-oriented payment fraud ML system. It trains a calibrated
gradient-boosting model on chronological data, applies cost-aware review/block policy
guardrails, serves vectorized predictions, and closes the monitoring loop when delayed
fraud labels arrive.

> This is a synthetic-data portfolio benchmark, not a system for real financial decisions.

## Engineering highlights

| Layer | Implementation |
| --- | --- |
| Validation | Four chronological windows: fit, calibration, policy validation, holdout |
| Modeling | Class-weighted histogram gradient boosting and isotonic calibration |
| Policy | Separate review/block thresholds with explicit precision, recall, and cost assumptions |
| Serving | Typed single and batch (up to 500) FastAPI endpoints with request tracing |
| Feedback | Idempotent SQLite audit records and delayed chargeback/review outcomes |
| Monitoring | Rolling PSI, live label-based metrics, and Prometheus instrumentation |
| Delivery | 91% test coverage, Ruff, Docker, non-root runtime, and GitHub Actions |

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
        V --> A
        A --> O[Approve / Review / Block]
        O --> Q[Minimal audit store]
        V --> PSI[Rolling PSI]
        L[Delayed outcome] --> Q
        Q --> M[Live performance metrics]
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

Open `http://localhost:8000/docs`, or run the complete service with:

```bash
docker compose up --build
```

### API surface

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/score` | Score one authorization |
| `POST /v1/score/batch` | Vectorized scoring for 1-500 authorizations |
| `POST /v1/outcomes` | Attach a delayed fraud/non-fraud label |
| `GET /v1/model` | Artifact lineage, schema version, and policy metadata |
| `GET /v1/monitoring/drift` | Rolling feature PSI |
| `GET /v1/monitoring/performance` | Metrics computed only from labeled traffic |
| `GET /metrics` | Prometheus exposition |
| `GET /live`, `GET /health` | Liveness and model readiness |

Every response includes an `X-Request-ID`; a valid client-supplied ID is preserved.
Only transaction ID, score, decision, model version, and timestamps enter the audit DB.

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
calibration lowers holdout Brier score from 0.1563 to 0.0462. The policy sends 17.53%
to review and blocks 5.83%; these rates illustrate explicit tradeoffs, not real-world
business targets.

```bash
fraudshield-train --rows 50000 --seed 42 --report reports/evaluation.json
pytest --cov=fraudshield --cov-fail-under=80
ruff check . && ruff format --check .
```

See the [evaluation report](reports/evaluation.json), [model card](docs/MODEL_CARD.md),
[data card](docs/DATA_CARD.md), [architecture](docs/ARCHITECTURE.md), and
[operations runbook](docs/OPERATIONS.md).

## Resume-ready summary

- Built an end-to-end fraud ML system with leakage-resistant temporal validation,
  isotonic calibration, and cost-aware approve/review/block policy guardrails.
- Implemented vectorized FastAPI inference, request tracing, privacy-minimal audit
  persistence, delayed-label feedback, PSI drift detection, and Prometheus metrics.
- Reached 0.8005 ROC-AUC and 0.2169 PR-AUC on a future holdout window while maintaining
  a 4.40% hard-block false-positive rate in a reproducible 50K synthetic benchmark.

## Honest production boundary

The repository demonstrates production patterns, but a real deployment still needs a
representative governed dataset, online/offline feature consistency, authenticated API
gateway, durable distributed event processing, signed model registry, fairness review,
human appeal process, load testing, and canary rollback.

## Author

Evan Cui — [GitHub](https://github.com/evanc-hane) —
[evan.cui1022@gmail.com](mailto:evan.cui1022@gmail.com)
