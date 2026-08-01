import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraudshield.data import generate_transactions
from fraudshield.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_features
from fraudshield.model import DecisionPolicy, ModelBundle
from fraudshield.monitoring import build_reference_profile

EVENT_TIME_COLUMN = "event_time"
LABEL_COLUMN = "is_fraud"


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    edges = np.linspace(0, 1, bins + 1)
    bucket = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        selected = bucket == index
        if selected.any():
            error += selected.mean() * abs(labels[selected].mean() - probabilities[selected].mean())
    return float(error)


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    minimum_precision: float = 0.20,
    minimum_recall: float = 0.35,
    false_negative_cost: float = 500.0,
    false_positive_cost: float = 100.0,
) -> float:
    """Select a cost-minimizing block threshold under policy guardrails."""
    candidates = np.unique(np.quantile(probabilities, np.linspace(0, 1, 501)))
    best: tuple[float, float] | None = None
    for threshold in candidates:
        predictions = probabilities >= threshold
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        if recall < minimum_recall or precision < minimum_precision:
            continue
        cost = false_negative_cost * fn + false_positive_cost * fp
        candidate = (float(cost), float(threshold))
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("No block threshold satisfies the precision and recall guardrails")
    return best[1]


def select_review_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    block_threshold: float,
    target_recall: float = 0.70,
) -> float:
    positive_probability = probabilities[labels == 1]
    if not len(positive_probability):
        return block_threshold * 0.5
    threshold = float(np.quantile(positive_probability, max(1 - target_recall, 0)))
    return min(threshold, block_threshold)


def evaluate(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(labels, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(labels, probabilities)), 4),
        "expected_calibration_error": round(expected_calibration_error(labels, probabilities), 4),
        "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "threshold": round(threshold, 6),
    }


def temporal_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    if EVENT_TIME_COLUMN not in frame or LABEL_COLUMN not in frame:
        raise ValueError(f"Training data requires {EVENT_TIME_COLUMN!r} and {LABEL_COLUMN!r}")
    ordered = frame.copy()
    ordered[EVENT_TIME_COLUMN] = pd.to_datetime(ordered[EVENT_TIME_COLUMN], utc=True)
    ordered = ordered.sort_values(EVENT_TIME_COLUMN, kind="stable").reset_index(drop=True)
    fit_end = int(len(ordered) * 0.60)
    calibration_end = int(len(ordered) * 0.75)
    validation_end = int(len(ordered) * 0.85)
    splits = (
        ordered.iloc[:fit_end].copy(),
        ordered.iloc[fit_end:calibration_end].copy(),
        ordered.iloc[calibration_end:validation_end].copy(),
        ordered.iloc[validation_end:].copy(),
    )
    if min(map(len, splits)) < 20:
        raise ValueError("Training data is too small for four temporal partitions")
    if any(split[LABEL_COLUMN].nunique() < 2 for split in splits):
        raise ValueError("Every temporal partition must contain both label classes")
    return splits


def data_fingerprint(frame: pd.DataFrame) -> str:
    normalized = frame.sort_values(EVENT_TIME_COLUMN, kind="stable").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(normalized, index=False).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def split_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(frame),
        "start": frame[EVENT_TIME_COLUMN].min().isoformat(),
        "end": frame[EVENT_TIME_COLUMN].max().isoformat(),
        "fraud_prevalence": round(float(frame[LABEL_COLUMN].mean()), 4),
    }


def policy_metrics(
    labels: np.ndarray, probabilities: np.ndarray, policy: DecisionPolicy
) -> dict[str, float]:
    decisions = np.where(
        probabilities >= policy.block_threshold,
        "block",
        np.where(probabilities >= policy.review_threshold, "review", "approve"),
    )
    fraud = labels == 1
    legitimate = ~fraud
    review_count = int(np.sum(decisions == "review"))
    legitimate_blocks = int(np.sum((decisions == "block") & legitimate))
    fraud_approvals = int(np.sum((decisions == "approve") & fraud))
    total_cost = (
        review_count * policy.review_cost
        + legitimate_blocks * policy.false_positive_cost
        + fraud_approvals * policy.false_negative_cost
    )
    return {
        "approve_rate": round(float(np.mean(decisions == "approve")), 4),
        "review_rate": round(float(np.mean(decisions == "review")), 4),
        "block_rate": round(float(np.mean(decisions == "block")), 4),
        "fraud_capture_rate": round(float(np.mean(decisions[fraud] != "approve")), 4),
        "estimated_cost_per_transaction": round(float(total_cost / len(labels)), 4),
    }


def train_model(frame: pd.DataFrame, seed: int = 42) -> tuple[ModelBundle, dict[str, object]]:
    fit_frame, calibration, validation, holdout = temporal_split(frame)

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
    pipeline.fit(prepare_features(fit_frame), fit_frame[LABEL_COLUMN])

    calibration_raw_probability = pipeline.predict_proba(prepare_features(calibration))[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        calibration_raw_probability, calibration[LABEL_COLUMN]
    )
    validation_raw_probability = pipeline.predict_proba(prepare_features(validation))[:, 1]
    validation_probability = calibrator.predict(validation_raw_probability)

    false_negative_cost = 500.0
    false_positive_cost = 100.0
    review_cost = 5.0
    target_intervention_recall = 0.70
    minimum_block_precision = 0.20
    minimum_block_recall = 0.35
    block_threshold = select_threshold(
        validation[LABEL_COLUMN].to_numpy(),
        validation_probability,
        minimum_precision=minimum_block_precision,
        minimum_recall=minimum_block_recall,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
    )
    review_threshold = select_review_threshold(
        validation[LABEL_COLUMN].to_numpy(),
        validation_probability,
        block_threshold,
        target_recall=target_intervention_recall,
    )
    policy = DecisionPolicy(
        review_threshold=review_threshold,
        block_threshold=block_threshold,
        target_intervention_recall=target_intervention_recall,
        minimum_block_precision=minimum_block_precision,
        minimum_block_recall=minimum_block_recall,
        false_negative_cost=false_negative_cost,
        false_positive_cost=false_positive_cost,
        review_cost=review_cost,
    )

    holdout_raw_probability = pipeline.predict_proba(prepare_features(holdout))[:, 1]
    holdout_probability = calibrator.predict(holdout_raw_probability)
    metrics = evaluate(holdout[LABEL_COLUMN].to_numpy(), holdout_probability, block_threshold)
    validation_metrics = evaluate(
        validation[LABEL_COLUMN].to_numpy(), validation_probability, block_threshold
    )
    created_at = datetime.now(UTC).isoformat()
    model_version = datetime.now(UTC).strftime("%Y%m%d.%H%M%S")
    fingerprint = data_fingerprint(frame)
    bundle = ModelBundle(
        pipeline=pipeline,
        calibrator=calibrator,
        policy=policy,
        model_version=model_version,
        created_at=created_at,
        training_data_sha256=fingerprint,
        reference_profile=build_reference_profile(fit_frame),
        metrics={key: value for key, value in metrics.items() if isinstance(value, float)},
    )
    report = {
        "model_version": model_version,
        "created_at": created_at,
        "artifact_format_version": bundle.artifact_format_version,
        "feature_schema_version": bundle.feature_schema_version,
        "training_data_sha256": fingerprint,
        "dataset": {
            "rows": len(frame),
            "fraud_prevalence": round(float(frame[LABEL_COLUMN].mean()), 4),
            "source": "reproducible chronological synthetic generator",
            "splits": {
                "fit": split_summary(fit_frame),
                "calibration": split_summary(calibration),
                "validation": split_summary(validation),
                "holdout": split_summary(holdout),
            },
        },
        "calibration": {
            "method": "isotonic regression on a future calibration window",
            "holdout_raw_brier_score": round(
                float(brier_score_loss(holdout[LABEL_COLUMN], holdout_raw_probability)), 4
            ),
            "holdout_calibrated_brier_score": metrics["brier_score"],
            "holdout_expected_calibration_error": metrics["expected_calibration_error"],
        },
        "decision_policy": {
            "review_threshold": round(review_threshold, 6),
            "block_threshold": round(block_threshold, 6),
            "target_validation_intervention_recall": target_intervention_recall,
            "minimum_validation_block_precision": minimum_block_precision,
            "minimum_validation_block_recall": minimum_block_recall,
            "cost_assumptions": {
                "false_negative": false_negative_cost,
                "false_positive_block": false_positive_cost,
                "manual_review": review_cost,
            },
            "holdout": policy_metrics(
                holdout[LABEL_COLUMN].to_numpy(), holdout_probability, policy
            ),
        },
        "validation_metrics": validation_metrics,
        "holdout_metrics": metrics,
        "limitations": [
            "Synthetic data does not represent production payment traffic.",
            "The model must not be used for real financial decisions.",
            "Cost values are explicit benchmark assumptions, not measured business costs.",
            "Production validation requires fairness review and delayed-label monitoring.",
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
