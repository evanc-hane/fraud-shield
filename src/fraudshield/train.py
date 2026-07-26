import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraudshield.data import generate_transactions
from fraudshield.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_features
from fraudshield.model import ModelBundle
from fraudshield.monitoring import build_reference_profile


def select_threshold(
    labels: np.ndarray, probabilities: np.ndarray, minimum_recall: float = 0.75
) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    eligible = np.flatnonzero(recall[:-1] >= minimum_recall)
    if not len(eligible):
        return float(thresholds[np.argmax(recall[:-1])])
    best_index = eligible[np.argmax(f1[eligible])]
    return float(thresholds[best_index])


def evaluate(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(labels, probabilities)), 4),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "threshold": round(threshold, 4),
    }


def train_model(frame: pd.DataFrame, seed: int = 42) -> tuple[ModelBundle, dict[str, object]]:
    train_frame, holdout = train_test_split(
        frame, test_size=0.2, stratify=frame["is_fraud"], random_state=seed
    )
    fit_frame, validation = train_test_split(
        train_frame,
        test_size=0.2,
        stratify=train_frame["is_fraud"],
        random_state=seed,
    )

    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("features", transformer),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.08,
                    max_iter=180,
                    max_leaf_nodes=24,
                    min_samples_leaf=30,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(prepare_features(fit_frame), fit_frame["is_fraud"])
    validation_probability = pipeline.predict_proba(prepare_features(validation))[:, 1]
    threshold = select_threshold(validation["is_fraud"].to_numpy(), validation_probability)
    holdout_probability = pipeline.predict_proba(prepare_features(holdout))[:, 1]
    metrics = evaluate(holdout["is_fraud"].to_numpy(), holdout_probability, threshold)
    model_version = datetime.now(UTC).strftime("%Y%m%d.%H%M%S")
    bundle = ModelBundle(
        pipeline=pipeline,
        threshold=threshold,
        model_version=model_version,
        reference_profile=build_reference_profile(fit_frame),
        metrics={key: value for key, value in metrics.items() if isinstance(value, float)},
    )
    report = {
        "model_version": model_version,
        "dataset": {
            "rows": len(frame),
            "fit_rows": len(fit_frame),
            "validation_rows": len(validation),
            "holdout_rows": len(holdout),
            "fraud_prevalence": round(float(frame["is_fraud"].mean()), 4),
            "source": "reproducible synthetic generator",
        },
        "holdout_metrics": metrics,
        "limitations": [
            "Synthetic data does not represent production payment traffic.",
            "The model must not be used for real financial decisions.",
            (
                "Production validation requires temporal splits, fairness review, "
                "and delayed-label monitoring."
            ),
        ],
    }
    return bundle, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate FraudShield.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()

    frame = pd.read_csv(args.data) if args.data else generate_transactions(args.rows, args.seed)
    bundle, report = train_model(frame, args.seed)
    bundle.save(args.artifact)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model to {args.artifact}")


if __name__ == "__main__":
    main()
