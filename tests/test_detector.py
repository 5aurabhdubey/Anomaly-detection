import numpy as np
import pandas as pd
import pytest

from app.detector import MIN_RECORDS, AnomalyDetector


def _make_dataset(n=200, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=50, scale=2, size=n)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min"),
        "value": values,
    })
    # inject a handful of obvious anomalies
    anomaly_idx = [50, 120, 121, 180]
    df.loc[anomaly_idx, "value"] = [150, -50, -55, 200]
    return df, anomaly_idx


def test_fit_requires_minimum_records():
    df = pd.DataFrame({"value": list(range(MIN_RECORDS - 1))})
    detector = AnomalyDetector()
    with pytest.raises(ValueError):
        detector.fit(df, ["value"])


def test_fit_and_score_batch_flags_injected_anomalies():
    df, anomaly_idx = _make_dataset()
    detector = AnomalyDetector(contamination=0.05, rolling_window=12)
    result = detector.fit(df, ["value"])

    flags = result["flags"]
    # every injected anomaly should be among the flagged points
    for idx in anomaly_idx:
        assert flags[idx], f"row {idx} (injected anomaly) was not flagged"

    # flagged rate should roughly match the requested contamination
    rate = flags.mean()
    assert 0.02 <= rate <= 0.10


def test_score_batch_matches_fit_on_same_data():
    df, _ = _make_dataset()
    detector = AnomalyDetector(contamination=0.05, rolling_window=12)
    fit_result = detector.fit(df, ["value"])
    batch_result = detector.score_batch(df)

    np.testing.assert_allclose(fit_result["scores"], batch_result["scores"], atol=1e-9)
    np.testing.assert_array_equal(fit_result["flags"], batch_result["flags"])


def test_score_single_flags_extreme_new_record_and_passes_typical_one():
    df, _ = _make_dataset()
    detector = AnomalyDetector(contamination=0.05, rolling_window=12)
    detector.fit(df, ["value"])

    extreme = detector.score_single({"timestamp": "2024-01-02 00:00:00", "value": 500.0})
    assert extreme["anomaly"] is True
    assert extreme["baseline_flag"] is True
    assert extreme["anomaly_score"] > 0.5

    typical = detector.score_single({"timestamp": "2024-01-02 00:05:00", "value": 50.2})
    assert typical["anomaly"] is False
    assert typical["baseline_flag"] is False


def test_score_single_missing_column_raises():
    df, _ = _make_dataset()
    detector = AnomalyDetector(contamination=0.05, rolling_window=12)
    detector.fit(df, ["value"])
    with pytest.raises(KeyError):
        detector.score_single({"timestamp": "2024-01-02 00:00:00"})


def test_score_before_fit_raises():
    detector = AnomalyDetector()
    with pytest.raises(RuntimeError):
        detector.score_single({"value": 1.0})
    with pytest.raises(RuntimeError):
        detector.score_batch(pd.DataFrame({"value": [1.0]}))


def test_multivariate_tabular_without_timestamp():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "cpu": rng.normal(0.5, 0.05, 100),
        "mem": rng.normal(0.6, 0.05, 100),
    })
    df.loc[99] = [0.99, 0.01]  # injected anomaly

    detector = AnomalyDetector(contamination=0.05, rolling_window=10)
    result = detector.fit(df, ["cpu", "mem"])
    assert detector.has_timestamp is False
    assert result["flags"][99]


def test_info_returns_metadata():
    df, _ = _make_dataset()
    detector = AnomalyDetector(contamination=0.07, rolling_window=15)
    detector.fit(df, ["value"])
    info = detector.info()
    assert info["contamination"] == 0.07
    assert info["rolling_window"] == 15
    assert info["value_cols"] == ["value"]
    assert info["has_timestamp"] is True
    assert isinstance(info["threshold"], float)
