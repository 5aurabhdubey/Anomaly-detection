"""
Feature engineering for anomaly detection.

Design notes
------------
The service is built to handle two shapes of input:

1. Time-series records: a `timestamp` column plus one or more numeric value
   columns (this is the NAB format: timestamp, value).
2. Plain tabular numeric records: no timestamp, just numeric columns.

For (1) we add cyclical time-of-day / day-of-week features (captures
seasonality, e.g. CPU usage that's naturally higher on weekdays) plus rolling
statistics and a robust rolling z-score (median/MAD based, so a handful of
outliers don't distort the baseline).

For (2) we skip the time-based features entirely and just pass the raw
numeric columns through to the model — IsolationForest handles multivariate
tabular data natively.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIMESTAMP_COL = "timestamp"

# 1.4826 is the constant that makes MAD a consistent estimator of the
# standard deviation for normally distributed data.
MAD_SCALE = 1.4826

# Floor for MAD when the local window is exactly flat (MAD == 0). Scaled
# relative to the local rolling mean (1% of |mean|) so the resulting
# z-scores stay on a sensible, interpretable scale regardless of the
# series' units (percent, bytes, ms, ...). MAD_EPSILON is the absolute
# fallback for series whose mean is itself ~0.
RELATIVE_MAD_FLOOR = 0.01
MAD_EPSILON = 1e-6

# Cap on robust z so a floor-driven score doesn't print as an absurdly
# large float; anything above this is "extremely anomalous" regardless
# of the exact value.
MAX_ROBUST_Z = 1e4


def has_timestamp(df: pd.DataFrame) -> bool:
    return TIMESTAMP_COL in df.columns


def engineer_features(
    df: pd.DataFrame,
    value_cols: list[str],
    rolling_window: int = 12,
) -> pd.DataFrame:
    """Build a feature matrix from raw records.

    Parameters
    ----------
    df : raw input data, optionally containing a `timestamp` column.
    value_cols : numeric columns to engineer features from.
    rolling_window : window size (in rows) for rolling statistics. For NAB's
        5-minute-interval data, 12 rows = 1 hour of local context.

    Returns
    -------
    DataFrame of engineered features, same row order/index as `df`.
    """
    feature_df = pd.DataFrame(index=df.index)

    if has_timestamp(df):
        ts = pd.to_datetime(df[TIMESTAMP_COL])
        feature_df["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
        feature_df["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
        feature_df["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
        feature_df["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)

    for col in value_cols:
        series = df[col].astype(float)
        feature_df[col] = series

        roll_mean = series.rolling(rolling_window, min_periods=1).mean()
        roll_std = series.rolling(rolling_window, min_periods=1).std().fillna(0.0)
        feature_df[f"{col}_roll_mean"] = roll_mean
        feature_df[f"{col}_roll_std"] = roll_std
        feature_df[f"{col}_diff"] = series.diff().fillna(0.0)

        roll_median = series.rolling(rolling_window, min_periods=1).median()
        abs_dev = (series - roll_median).abs()
        mad = abs_dev.rolling(rolling_window, min_periods=1).median()
        # Guard against MAD == 0, which happens whenever the local window is
        # flat/quantized (very common for metrics like CPU% sampled every
        # 5 min). Previously this was replaced with NaN and the resulting
        # z-score filled with 0 -- which silently turns "huge spike off a
        # flat baseline" into "perfectly normal". Instead, floor MAD at a
        # small fraction of the local mean's magnitude (RELATIVE_MAD_FLOOR),
        # with an absolute floor for near-zero series. This keeps a
        # genuine deviation from a flat window correctly large (>3.5) while
        # still producing differentiated, interpretable z-scores rather
        # than every flagged point reporting the same capped value.
        rel_floor = (roll_mean.abs() * RELATIVE_MAD_FLOOR).clip(lower=MAD_EPSILON)
        mad_safe = mad.clip(lower=rel_floor)
        robust_z = abs_dev / (MAD_SCALE * mad_safe)
        feature_df[f"{col}_robust_z"] = robust_z.clip(upper=MAX_ROBUST_Z)

    return feature_df


def robust_zscore_flags(
    df: pd.DataFrame,
    value_cols: list[str],
    rolling_window: int = 12,
    z_threshold: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple statistical baseline: flag a row if ANY value column's robust
    rolling z-score exceeds `z_threshold`.

    This is the cheap, fully-interpretable baseline the README compares the
    IsolationForest model against. Returns (flags, max_abs_z_per_row).
    """
    feats = engineer_features(df, value_cols, rolling_window)
    z_cols = [f"{c}_robust_z" for c in value_cols]
    z = feats[z_cols].abs()
    max_z = z.max(axis=1).to_numpy()
    flags = max_z > z_threshold
    return flags, max_z
