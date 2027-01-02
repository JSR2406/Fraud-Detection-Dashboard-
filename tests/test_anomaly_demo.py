"""Bounded synthetic tests; no real-world model quality assertion."""
import pytest
from fraud_ml.models.anomaly_demo import evaluate_demo_anomalies


def test_anomaly_report_is_reproducible_and_labeled():
    first = evaluate_demo_anomalies(2000, seed=42)
    second = evaluate_demo_anomalies(2000, seed=42)
    assert first == second
    assert "Synthetic" in first["scope"]
    assert "isFraud" not in first["features"]
    assert first["threshold_source"] == "validation scores only, no target used"
    assert first["training_rows"] + first["validation"]["rows"] + first["held_out"]["rows"] == 2000
    for key in ("validation", "held_out"):
        assert 0 <= first[key]["anomaly_average_precision"] <= 1
        assert 0 <= first[key]["flag_fraction"] <= 1
        assert 0 <= first[key]["amount_only_average_precision"] <= 1


@pytest.mark.parametrize("rows, fraction", [(999, 0.05), (10001, 0.05), (1000, 0), (1000, 0.3)])
def test_anomaly_rejects_unbounded_or_invalid_parameters(rows, fraction):
    with pytest.raises(ValueError):
        evaluate_demo_anomalies(rows, review_fraction=fraction)
