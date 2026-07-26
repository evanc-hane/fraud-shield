from fraudshield.data import generate_transactions
from fraudshield.monitoring import (
    DriftMonitor,
    build_reference_profile,
    population_stability_index,
)


def test_psi_is_near_zero_for_reference_distribution():
    frame = generate_transactions(2_000, seed=5)
    profile = build_reference_profile(frame)
    values = frame["amount"].to_numpy()
    assert population_stability_index(values, profile["amount"]) < 0.01


def test_monitor_detects_large_shift():
    frame = generate_transactions(2_000, seed=5)
    monitor = DriftMonitor(build_reference_profile(frame), minimum_samples=20)
    shifted = generate_transactions(100, seed=9).head(30).copy()
    shifted["amount"] *= 100
    shifted["distance_from_home_km"] += 5_000
    for record in shifted.to_dict(orient="records"):
        monitor.observe(record)
    report = monitor.report()
    assert report.warning
    assert any(item.status == "significant" for item in report.features)
