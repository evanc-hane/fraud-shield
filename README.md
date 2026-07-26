# FraudShield

[![CI](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/evanc-hane/fraud-shield/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FraudShield is a production-oriented payment fraud detection system. It turns raw
transaction signals into calibrated risk decisions, serves predictions through a
versioned FastAPI endpoint, and monitors live feature distributions for drift.

> Portfolio project only. The included data is synthetic and the model must not be
> used for real financial decisions.

## Why it is an ML engineering project

| Layer | Implementation |
| --- | --- |
| Data | Reproducible generator with nonlinear, imbalanced fraud patterns |
| Features | Transaction velocity, amount ratio, account age and behavioural signals |
| Model | Histogram gradient boosting with class weighting |
| Evaluation | PR-AUC, ROC-AUC, recall, precision, F1 and false-positive rate |
| Serving | Typed FastAPI scoring API with explicit approve/review/block decisions |
| Monitoring | Rolling Population Stability Index (PSI) and Prometheus metrics |
| Delivery | Tests, linting, Docker and GitHub Actions |

## Architecture

```mermaid
flowchart LR
    T[Transaction] --> V[Pydantic validation]
    V --> F[Feature pipeline]
    F --> M[Gradient boosting model]
    M --> D[Decision threshold]
    D --> R[Approve / Review / Block]
    F --> PSI[Rolling PSI monitor]
    M --> PM[Prometheus metrics]
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"

fraudshield-train --rows 50000
uvicorn fraudshield.api:app --reload
```

Open `http://localhost:8000/docs` for the interactive API.

Example request:

```bash
curl -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_demo_001",
    "user_id": "user_42",
    "amount": 899.99,
    "merchant_category": "electronics",
    "country": "US",
    "device_type": "unknown",
    "channel": "online",
    "hour": 2,
    "account_age_days": 4,
    "transactions_last_24h": 15,
    "avg_amount_30d": 48.50,
    "distance_from_home_km": 1200,
    "has_saved_card": false,
    "is_foreign": true
  }'
```

## Evaluation

Training selects a decision threshold on a validation split under a minimum-recall
constraint, then reports final metrics once on a stratified holdout split.

| Holdout metric | Result |
| --- | ---: |
| ROC-AUC | 0.8189 |
| PR-AUC | 0.2541 |
| Recall | 0.7037 |
| Precision | 0.1145 |
| False-positive rate | 0.2139 |

The holdout contains 10,000 transactions with 3.78% fraud prevalence. PR-AUC is
6.7× the random-classifier baseline. The operating threshold prioritizes recall,
which intentionally increases manual reviews and false positives.

```bash
fraudshield-train --rows 50000 --report reports/evaluation.json
pytest
```

The committed evaluation report is generated from seed `42`. Synthetic performance
is useful for regression testing the pipeline, not for claiming real-world fraud
detection quality.

See the [model card](docs/MODEL_CARD.md) and
[architecture notes](docs/ARCHITECTURE.md) for assumptions and production gaps.

## Production roadmap

- Replace synthetic data with temporally ordered, delayed-label transaction data.
- Add Kafka/Redpanda streaming ingestion and an online feature store.
- Track experiments and model lineage with MLflow.
- Add fairness slices, probability calibration and cost-sensitive thresholding.
- Deploy to Kubernetes with canary releases and automated rollback.
- Monitor label delay, concept drift, service SLOs and financial impact.

## Author

Evan Cui — [GitHub](https://github.com/evanc-hane) ·
[evan.cui1022@gmail.com](mailto:evan.cui1022@gmail.com)
