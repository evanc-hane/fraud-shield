from collections.abc import Mapping

import pandas as pd

RAW_FEATURES = [
    "amount",
    "merchant_category",
    "country",
    "device_type",
    "channel",
    "hour",
    "account_age_days",
    "transactions_last_24h",
    "avg_amount_30d",
    "distance_from_home_km",
    "has_saved_card",
    "is_foreign",
]

CATEGORICAL_FEATURES = ["merchant_category", "country", "device_type", "channel"]
NUMERIC_FEATURES = [
    "amount",
    "hour",
    "account_age_days",
    "transactions_last_24h",
    "avg_amount_30d",
    "distance_from_home_km",
    "amount_to_average_ratio",
    "is_night",
    "is_new_account",
    "high_velocity",
    "has_saved_card",
    "is_foreign",
]
DRIFT_FEATURES = [
    "amount",
    "transactions_last_24h",
    "distance_from_home_km",
    "amount_to_average_ratio",
]


def prepare_features(records: pd.DataFrame | list[Mapping[str, object]]) -> pd.DataFrame:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    missing = set(RAW_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")

    result = frame[RAW_FEATURES].copy()
    safe_average = result["avg_amount_30d"].clip(lower=1.0)
    result["amount_to_average_ratio"] = (result["amount"] / safe_average).clip(upper=100)
    result["is_night"] = ((result["hour"] <= 5) | (result["hour"] >= 23)).astype(int)
    result["is_new_account"] = (result["account_age_days"] < 30).astype(int)
    result["high_velocity"] = (result["transactions_last_24h"] >= 10).astype(int)
    result["has_saved_card"] = result["has_saved_card"].astype(int)
    result["is_foreign"] = result["is_foreign"].astype(int)
    return result[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
