"""Continuous MAD score must reproduce default classification."""

from preflight.anomaly_model import INLIER_LABEL, OUTLIER_LABEL, RobustAnomalyDetector
from preflight.config import DEFAULT_MAD_THRESHOLD


def test_anomaly_score_matches_default_classification():
    samples = [[10.0, 100.0, 1000.0, 28.0] for _ in range(20)]
    detector = RobustAnomalyDetector(
        ("rpm", "temperature", "pressure", "voltage"),
        mad_threshold=DEFAULT_MAD_THRESHOLD,
        min_features_over_threshold=1,
    ).fit(samples)

    normal = [10.0, 100.0, 1000.0, 28.0]
    outlier = [10_000.0, 100.0, 1000.0, 28.0]

    assert detector.classify_row(normal) == INLIER_LABEL
    assert detector.anomaly_score(normal) <= DEFAULT_MAD_THRESHOLD

    assert detector.classify_row(outlier) == OUTLIER_LABEL
    assert detector.anomaly_score(outlier) > DEFAULT_MAD_THRESHOLD


def test_in_range_frozen_value_stays_normal_under_pointwise_mad():
    """A sensor stuck at a mid-band value should not trip pointwise MAD."""
    samples = []
    for i in range(40):
        samples.append([1500.0 + (i % 5), 75.0, 3000.0, 28.0 + 0.01 * (i % 3)])
    detector = RobustAnomalyDetector(
        ("rpm", "temperature", "pressure", "voltage"),
        mad_threshold=DEFAULT_MAD_THRESHOLD,
        min_features_over_threshold=1,
    ).fit(samples)

    frozen = [1500.0, 75.0, 3000.0, 28.0]
    for _ in range(10):
        assert detector.classify_row(frozen) == INLIER_LABEL
        assert detector.anomaly_score(frozen) <= DEFAULT_MAD_THRESHOLD
