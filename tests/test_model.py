import pytest

from fraudshield.data import generate_transactions
from fraudshield.features import RAW_FEATURES
from fraudshield.model import ModelBundle
from fraudshield.train import temporal_split, train_model


def test_training_quality_and_artifact_round_trip(tmp_path):
    frame = generate_transactions(20_000, seed=11)
    bundle, report = train_model(frame, seed=11)

    metrics = report["holdout_metrics"]
    assert metrics["roc_auc"] >= 0.70
    assert metrics["pr_auc"] > report["dataset"]["fraud_prevalence"] * 2
    assert report["decision_policy"]["holdout"]["fraud_capture_rate"] >= 0.60
    assert (
        report["calibration"]["holdout_calibrated_brier_score"]
        < report["calibration"]["holdout_raw_brier_score"]
    )

    path = tmp_path / "model.joblib"
    bundle.save(path)
    restored = ModelBundle.load(path)
    probabilities = restored.predict_probability(frame.head(3))
    assert len(probabilities) == 3
    assert all(0 <= probability <= 1 for probability in probabilities)
    assert restored.artifact_format_version == 2
    assert restored.training_data_sha256 == report["training_data_sha256"]
    assert restored.policy.review_threshold <= restored.policy.block_threshold
    assert not path.with_suffix(".joblib.tmp").exists()

    restored.raw_features = (*RAW_FEATURES[:-1], "unexpected_feature")
    restored.save(path)
    with pytest.raises(ValueError, match="raw-feature contract"):
        ModelBundle.load(path)


def test_temporal_split_prevents_future_leakage():
    fit, calibration, validation, holdout = temporal_split(
        generate_transactions(2_000, seed=19).sample(frac=1, random_state=19)
    )
    assert fit["event_time"].max() <= calibration["event_time"].min()
    assert calibration["event_time"].max() <= validation["event_time"].min()
    assert validation["event_time"].max() <= holdout["event_time"].min()
