# FraudShield Model Card

## Intended use

This model demonstrates an end-to-end fraud detection architecture. It ranks
synthetic payment authorizations by fraud risk and maps probabilities to
approve/review/block outcomes.

It is not intended for real financial decisions, customer profiling or deployment
against production payment traffic.

## Model

- Algorithm: `HistGradientBoostingClassifier`
- Training rows: 32,000
- Validation rows: 8,000
- Holdout rows: 10,000
- Fraud prevalence: 3.78%
- Seed: 42
- Threshold: 0.4773

The classifier uses balanced class weights. The operating threshold is selected on
the validation partition by maximizing F1 among thresholds satisfying a 75%
minimum-recall constraint.

## Holdout results

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.8189 |
| PR-AUC | 0.2541 |
| Precision | 0.1145 |
| Recall | 0.7037 |
| F1 | 0.1969 |
| False-positive rate | 0.2139 |

The validation recall constraint does not guarantee the same holdout recall. The
observed difference is reported instead of tuning against the holdout.

## Limitations and risks

- All records and labels are synthetic.
- Random stratified splits do not model temporal drift or delayed labels.
- Country and behavioural features may create unfair outcomes or proxies.
- Probabilities are not calibrated.
- A high false-positive rate would create review cost and customer friction.
- PSI catches input drift but cannot determine whether predictions remain correct.

Before any real use, the system would require representative data, temporal
backtesting, probability calibration, fairness review, cost-sensitive thresholding,
human appeal paths and ongoing performance monitoring.

