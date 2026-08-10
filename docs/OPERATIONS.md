# Operations Runbook

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `FRAUDSHIELD_MODEL_PATH` | `artifacts/model.joblib` | Trusted model artifact |
| `FRAUDSHIELD_AUDIT_DB` | `data/fraudshield-audit.db` | SQLite audit database |
| `FRAUDSHIELD_ENVIRONMENT` | `development` | Log/deployment context |
| `FRAUDSHIELD_LOG_LEVEL` | `INFO` | Python log level |
| `FRAUDSHIELD_LOG_FORMAT` | `json` | `json` or `console` |
| `FRAUDSHIELD_PERFORMANCE_MINIMUM_SAMPLES` | `30` | Delayed-label report floor |

Configuration is validated at application construction; invalid values fail fast.

## Start and readiness

Start one Uvicorn worker. Use `/live` for process liveness and `/health` for readiness.
Readiness verifies both the model and audit database and exposes the audit schema version.
A missing model or unavailable database returns `application/problem+json` with HTTP 503.

## Request and error tracing

Supply `X-Request-ID` or let the service generate one. The ID appears in the response
header, success body, error body, and structured request log. Logs contain route templates,
status, and duration but exclude raw features and user IDs.

Stable error codes include `model_unavailable`, `audit_store_unavailable`,
`transaction_not_found`, `idempotency_conflict`, `request_validation_failed`, and
`internal_error`.

## Telemetry and initial SLO candidates

Scrape `/metrics` for HTTP traffic/latency/in-flight requests, scoring latency, batch size,
decision volume, probability distribution, outcome intake, and PSI warning. Alert on
readiness failure, error-rate increase, p95 latency regression, material decision-rate
change, PSI >= 0.25, label volume collapse, and label-joined PR-AUC/recall/FPR degradation.

Thirty labels is only a demo reporting floor, not a statistically justified alert window.

## Database migration and recovery

`AuditStore` applies ordered SQLite `PRAGMA user_version` migrations at startup and refuses
schemas newer than the running code. Every schema change requires a forward migration and
a legacy-database test. Back up the DB and WAL consistently before deployment. Test both
upgrade and restore; never edit production schema manually.

Exact transaction retries are safe. A transaction ID reused with another payload/model
returns 409 and writes nothing from that batch. Investigate the caller before retrying with
a new authorization ID.

## Retraining and promotion

1. Snapshot governed data with point-in-time joins and a content fingerprint.
2. Run chronological backtests, calibration, policy, slice/fairness, load, and security tests.
3. Build and install the wheel; register and sign the immutable model artifact and report.
4. Shadow score, then canary by model version. Compare decisions and business outcomes.
5. Promote only after approvals. Preserve the prior artifact for immediate rollback.

Rollback changes the deployed artifact reference, not code or historical audit records.

## Security boundary

Deploy behind TLS, authentication/authorization, rate limiting, payload limits, and abuse
detection. SQLite is not the intended multi-instance store. Production requires encrypted
managed storage, retention/deletion policy, access auditing, secrets management, regional
controls, human review, and appeal paths. Risk signals are input flags—not explanations.
