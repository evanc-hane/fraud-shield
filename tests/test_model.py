from fraudshield.data import generate_transactions
from fraudshield.model import ModelBundle
from fraudshield.train import train_model


def test_training_quality_and_artifact_round_trip(tmp_path):
    frame = generate_transactions(8_000, seed=11)
    bundle, report = train_model(frame, seed=11)

    metrics = report["holdout_metrics"]
    assert metrics["roc_auc"] >= 0.70
    assert metrics["recall"] >= 0.70
    assert metrics["pr_auc"] > report["dataset"]["fraud_prevalence"] * 2

    path = tmp_path / "model.joblib"
    bundle.save(path)
    restored = ModelBundle.load(path)
    probabilities = restored.predict_probability(frame.head(3))
    assert len(probabilities) == 3
    assert all(0 <= probability <= 1 for probability in probabilities)
