# Synthetic Data Card

## Purpose and provenance

`generate_transactions` creates a reproducible educational benchmark; no real people,
cards, merchants, or financial records are present. Seed 42 generates 50,000 ordered
events across 180 days beginning 2025-01-01 UTC.

The label is sampled from a nonlinear function of amount ratio, foreign status, time,
account age, velocity, distance, category, channel, saved-card status, and device type.
The final 20% has moderate amount/velocity/base-rate movement to exercise future-window
evaluation and drift monitoring.

## Schema and contracts

Inputs are bounded and typed by `Transaction`. `event_time` and `is_fraud` exist offline
only. `transaction_id` is unique; `user_id` is synthetic and is never persisted online.
Unknown API fields are rejected. Feature compatibility is tracked as `transaction.v1`.

## Split policy

Rows are stable-sorted by UTC event time before contiguous splitting. No random shuffle
or patient/customer-level aggregate computed from the future is used. Calibration,
policy selection, and holdout are separate windows.

## Known limitations

The generator lacks merchant graphs, chargeback delay, seasonality, adversarial adaptation,
missingness, identity resolution, review-selection bias, and realistic geographic/legal
constraints. Metrics are useful for software regression and architecture demonstration,
not external validity.
