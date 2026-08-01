import pandas as pd
import pytest

from fraudshield.data import generate_transactions
from fraudshield.features import prepare_features


def test_generator_is_reproducible_and_imbalanced():
    first = generate_transactions(1_000, seed=7)
    second = generate_transactions(1_000, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert 0.01 < first["is_fraud"].mean() < 0.20
    assert first["event_time"].is_monotonic_increasing
    assert first["event_time"].dt.tz is not None


def test_prepare_features_derives_risk_signals():
    row = generate_transactions(100, seed=1).iloc[[0]].copy()
    row["amount"] = 500
    row["avg_amount_30d"] = 50
    row["hour"] = 2
    prepared = prepare_features(row)
    assert prepared.iloc[0]["amount_to_average_ratio"] == 10
    assert prepared.iloc[0]["is_night"] == 1


def test_generator_rejects_tiny_dataset():
    with pytest.raises(ValueError):
        generate_transactions(99)
