# FraudShield Model Card

## Intended use

This model demonstrates a payment-fraud ML lifecycle on synthetic authorizations. It is
not intended for customer profiling, real financial decisions, or production traffic.

## Model and validation

- Algorithm: class-weighted `HistGradientBoostingClassifier`
- Probability calibration: isotonic regression on a future calibration window
- Seed / rows: 42 / 50,000
- Temporal windows: 30,000 fit; 7,500 calibration; 5,000 policy; 7,500 holdout
- Overall / holdout fraud prevalence: 4.18% / 5.43%
- Review / block threshold: 0.055710 / 0.147961
- Artifact schema: format 2, `transaction.v1`

The review threshold targets 70% intervention recall on the policy window. The block
threshold minimizes stated error costs among candidates with at least 20% precision and
35% recall on that window. Benchmark assumptions are $500 for an approved fraud, $100
for a false hard block, and $5 for manual review.

## Future holdout results

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.8005 |
| PR-AUC | 0.2169 |
| Brier score | 0.0462 |
| Expected calibration error | 0.0115 |
| Block precision | 0.2860 |
| Block recall | 0.3071 |
| Block F1 | 0.2962 |
| Block false-positive rate | 0.0440 |
| Review + block fraud capture | 0.6855 |

The holdout is later and has more fraud than all tuning windows. Guardrails are not
claimed to generalize exactly; observed metrics are reported without holdout retuning.

## Limitations and risks

- Synthetic relationships and costs do not represent a payment network.
- Country and behavioral variables can be unfair proxies and require slice/fairness review.
- Isotonic output has stepwise probabilities and should be monitored after deployment.
- Input risk flags are not causal explanations or feature attributions.
- Delayed labels are incomplete and can bias online performance metrics.
- Pickle/joblib artifacts must only be loaded from a trusted, signed registry.
- Human review, notices, appeal paths, privacy controls, and legal review are mandatory
  before any real automated adverse action.
