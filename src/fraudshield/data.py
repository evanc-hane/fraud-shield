import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_transactions(size: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Create chronological, imbalanced transactions with nonlinear fraud patterns."""
    if size < 100:
        raise ValueError("size must be at least 100")

    rng = np.random.default_rng(seed)
    event_offsets = np.sort(rng.integers(0, 180 * 24 * 60 * 60, size=size))
    event_time = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(event_offsets, unit="s")
    lifecycle = event_offsets / event_offsets.max()
    late_period = lifecycle >= 0.80

    avg_amount = np.maximum(rng.lognormal(mean=3.7, sigma=0.75, size=size), 5)
    amount = np.maximum(
        avg_amount
        * rng.lognormal(mean=0, sigma=0.75, size=size)
        * np.where(late_period, 1.12, 1.0),
        1,
    )
    categories = rng.choice(
        ["grocery", "electronics", "travel", "entertainment", "fuel", "other"],
        size=size,
        p=[0.30, 0.12, 0.08, 0.15, 0.20, 0.15],
    )
    countries = rng.choice(
        ["CA", "US", "GB", "FR", "IN", "CN"], size=size, p=[0.76, 0.12, 0.03, 0.03, 0.03, 0.03]
    )
    is_foreign = countries != "CA"
    device = rng.choice(["ios", "android", "web", "unknown"], size=size, p=[0.36, 0.34, 0.27, 0.03])
    channel = rng.choice(["chip", "contactless", "online"], size=size, p=[0.25, 0.38, 0.37])
    hour = rng.integers(0, 24, size=size)
    account_age = np.minimum(rng.exponential(900, size=size).astype(int), 10_000)
    velocity = rng.poisson(np.where(late_period, 3.4, 3.0), size=size)
    distance = np.maximum(rng.lognormal(mean=2.0, sigma=1.25, size=size) - 1, 0)
    saved_card = rng.random(size) < np.where(channel == "online", 0.70, 0.25)

    ratio = amount / avg_amount
    logit = (
        -5.2
        + 2.0 * (ratio > 3)
        + 1.8 * (ratio > 7)
        + 1.5 * is_foreign
        + 1.35 * ((hour <= 4) | (hour == 23))
        + 1.45 * (account_age < 30)
        + 2.0 * (velocity >= 10)
        + 1.25 * (distance > 100)
        + 0.9 * np.isin(categories, ["electronics", "travel"])
        + 1.0 * ((channel == "online") & ~saved_card)
        + 1.2 * ((device == "unknown") & (channel == "online"))
        + 0.35 * late_period
    )
    fraud_probability = 1 / (1 + np.exp(-logit))
    is_fraud = rng.random(size) < fraud_probability

    return pd.DataFrame(
        {
            "transaction_id": [f"txn_{index:08d}" for index in range(size)],
            "event_time": event_time,
            "user_id": [f"user_{value:06d}" for value in rng.integers(0, max(size // 4, 1), size)],
            "amount": amount.round(2),
            "merchant_category": categories,
            "country": countries,
            "device_type": device,
            "channel": channel,
            "hour": hour,
            "account_age_days": account_age,
            "transactions_last_24h": velocity,
            "avg_amount_30d": avg_amount.round(2),
            "distance_from_home_km": distance.round(2),
            "has_saved_card": saved_card,
            "is_foreign": is_foreign,
            "is_fraud": is_fraud.astype(int),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FraudShield development data.")
    parser.add_argument("--size", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    args = parser.parse_args()

    frame = generate_transactions(args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame):,} transactions to {args.output}")
    print(f"Fraud prevalence: {frame['is_fraud'].mean():.2%}")


if __name__ == "__main__":
    main()
