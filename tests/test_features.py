import numpy as np
import pandas as pd

from app.features import engineer_features, has_timestamp, robust_zscore_flags


def test_has_timestamp():
    assert has_timestamp(pd.DataFrame({"timestamp": ["t"], "value": [1]}))
    assert not has_timestamp(pd.DataFrame({"value": [1]}))


def test_engineer_features_columns_without_timestamp():
    df = pd.DataFrame({"cpu": [0.1, 0.2, 0.15], "mem": [0.5, 0.5, 0.6]})
    feats = engineer_features(df, ["cpu", "mem"], rolling_window=2)

    # no cyclical time features when there's no timestamp column
    assert "hour_sin" not in feats.columns
    for col in ["cpu", "mem"]:
        for suffix in ["", "_roll_mean", "_roll_std", "_diff", "_robust_z"]:
            assert f"{col}{suffix}" in feats.columns
    assert len(feats) == len(df)


def test_engineer_features_adds_cyclical_time_features_with_timestamp():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
        "value": [1, 2, 3, 4, 5],
    })
    feats = engineer_features(df, ["value"], rolling_window=2)
    for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
        assert col in feats.columns
        assert feats[col].between(-1, 1).all()


def test_robust_zscore_flags_catches_spike_off_flat_baseline():
    """Regression test: a flat series with one large spike must be flagged,
    even though the local MAD is exactly 0 everywhere except the spike."""
    values = [10.0] * 20 + [1000.0] + [10.0] * 5
    df = pd.DataFrame({"value": values})

    flags, scores = robust_zscore_flags(df, ["value"], rolling_window=12, z_threshold=3.5)

    spike_idx = 20
    assert flags[spike_idx], "the 100x spike off a perfectly flat baseline must be flagged"
    assert scores[spike_idx] > 3.5
    # points within the flat region should not be flagged
    assert not flags[:20].any()


def test_robust_zscore_flags_no_false_positive_on_constant_series():
    df = pd.DataFrame({"value": [5.0] * 30})
    flags, scores = robust_zscore_flags(df, ["value"], rolling_window=12)
    assert not flags.any()
    assert np.allclose(scores, 0.0)


def test_engineer_features_no_lookahead():
    """Rolling features at row i must only depend on rows <= i (causal)."""
    values = list(range(30))
    df_full = pd.DataFrame({"value": values})
    df_prefix = df_full.iloc[:15].copy()

    feats_full = engineer_features(df_full, ["value"], rolling_window=5)
    feats_prefix = engineer_features(df_prefix, ["value"], rolling_window=5)

    cols = ["value_roll_mean", "value_roll_std", "value_diff", "value_robust_z"]
    pd.testing.assert_frame_equal(
        feats_full.iloc[:15][cols].reset_index(drop=True),
        feats_prefix[cols].reset_index(drop=True),
    )
