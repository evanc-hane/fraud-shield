# Operations Runbook

## Start and readiness

Set `FRAUDSHIELD_MODEL_PATH` and `FRAUDSHIELD_AUDIT_DB`, then start one Uvicorn worker.
Use `/live` for process liveness and `/health` for readiness. A missing/incompatible model
must keep the instance out of service.

## Telemetry and initial SLO candidates

Scrape `/metrics` for endpoint latency, decision volume, probability distribution,
outcome intake, and PSI warning. Alert on readiness failure, error-rate increase, p95
latency regression, material decision-rate change, PSI >= 0.25, label volume collapse,
and degradation in label-joined PR-AUC/recall/FPR.

Thirty labels is only a demo reporting floor, not a statistically justified alert window.
Segment metrics by model and carefully governed slices in a real system.

## Retraining and promotion

1. Snapshot governed data with point-in-time joins and a content fingerprint.
2. Run chronological backtests, calibration, policy optimization, slice/fairness tests,
   and load/security tests.
3. Register and sign the immutable artifact and report; never load untrusted joblib files.
4. Shadow score, then canary by model version. Compare decisions and business outcomes.
5. Promote only after approvals. Preserve the previous artifact for immediate rollback.

Rollback changes the deployed artifact reference, not code or historical audit records.

## Persistence, privacy, and recovery

The demo DB stores no raw features or user IDs. Back up `data/fraudshield-audit.db` and
its WAL consistently. Production should use encrypted managed storage, retention/deletion
policy, access logs, secrets management, and regional controls. SQLite is not the intended
multi-instance event store.

## Security boundary

Deploy behind TLS, authentication/authorization, rate limiting, payload limits, and abuse
detection. Treat transaction IDs and outputs as sensitive. Risk signals are transparent
input flags—not explanations—and must not be shown as definitive fraud causes.
