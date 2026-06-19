"""
Core anomaly detection model.

Approach
--------
Primary model: IsolationForest on an engineered feature matrix (raw value +
rolling mean/std/diff + robust z-score + cyclical time features when a
timestamp is present). IsolationForest is chosen because:

  * It's unsupervised — fits the "no single correct answer / we provide
    unlabeled-at-inference data" framing of the task.
  * It handles multivariate, non-Gaussian data without distributional
    assumptions (unlike a pure z-score approach).
  * It's fast to train and score, which matters for an API that fits a model
    per request.
  * It naturally produces a continuous anomaly score (path length in the
    trees), which we expose to the caller.

Secondary / baseline model: a robust rolling z-score (median + MAD). This is
cheap, fully interpretable, and serves two purposes:
  1. A sanity-check baseline to compare the IsolationForest against in the
     README (trade-off discussion).
  2. Exposed in the response as `baseline_flag` / `baseline_score` so a
     caller can see *why* something might be flagged even when the
     IsolationForest score alone isn't self-explanatory.

Scoring
-------
IsolationForest's `score_samples` returns higher = more normal. We negate it
so higher = more anomalous, then min-max normalize against the training
score distribution so `anomaly_score` is roughly in [0, 1] (can exceed 1
slightly for points more extreme than anything seen during training — this
is intentional and documented in the README).

The anomaly threshold is the `1 - contamination` quantile of the training
raw scores, i.e. contamination is treated as "expected anomaly rate in the
training data", consistent with sklearn's IsolationForest semantics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .features import TIMESTAMP_COL, engineer_features, has_timestamp, robust_zscore_flags

DEFAULT_CONTAMINATION = 0.05
DEFAULT_ROLLING_WINDOW = 12
MIN_RECORDS = 10


class AnomalyDetector:
    def __init__(
        self,
        contamination: float = DEFAULT_CONTAMINATION,
        rolling_window: int = DEFAULT_ROLLING_WINDOW,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.rolling_window = rolling_window
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )

        self.value_cols: list[str] | None = None
        self.feature_cols: list[str] | None = None
        self.has_timestamp: bool = False
        self.threshold_: float | None = None
        self._train_score_min: float = 0.0
        self._train_score_max: float = 1.0
        # Tail of the training data, kept so single-record scoring can
        # compute rolling features with realistic local context.
        self._history: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, value_cols: list[str]) -> dict:
        if len(df) < MIN_RECORDS:
            raise ValueError(
                f"Need at least {MIN_RECORDS} records to fit a model, got {len(df)}."
            )

        self.value_cols = value_cols
        self.has_timestamp = has_timestamp(df)

        features = engineer_features(df, value_cols, self.rolling_window)
        self.feature_cols = features.columns.tolist()

        X = self.scaler.fit_transform(features)
        self.model.fit(X)

        raw_scores = -self.model.score_samples(X)
        self._train_score_min = float(raw_scores.min())
        self._train_score_max = float(raw_scores.max())
        self.threshold_ = float(np.quantile(raw_scores, 1 - self.contamination))

        flags = raw_scores > self.threshold_
        norm_scores = self._normalize(raw_scores)

        baseline_flags, baseline_z = robust_zscore_flags(df, value_cols, self.rolling_window)

        history_cols = value_cols + ([TIMESTAMP_COL] if self.has_timestamp else [])
        self._history = df[history_cols].tail(self.rolling_window).reset_index(drop=True)

        return {
            "flags": flags,
            "scores": norm_scores,
            "raw_scores": raw_scores,
            "baseline_flags": baseline_flags,
            "baseline_scores": baseline_z,
        }

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _normalize(self, raw_scores: np.ndarray) -> np.ndarray:
        rng = self._train_score_max - self._train_score_min
        if rng <= 1e-12:
            return np.full_like(raw_scores, 0.5)
        return (raw_scores - self._train_score_min) / rng

    def score_batch(self, df: pd.DataFrame) -> dict:
        """Score a *new* batch of records using the already-fitted model."""
        self._check_fitted()
        features = engineer_features(df, self.value_cols, self.rolling_window)
        features = features[self.feature_cols]
        X = self.scaler.transform(features)
        raw_scores = -self.model.score_samples(X)
        flags = raw_scores > self.threshold_
        norm_scores = self._normalize(raw_scores)
        baseline_flags, baseline_z = robust_zscore_flags(df, self.value_cols, self.rolling_window)
        return {
            "flags": flags,
            "scores": norm_scores,
            "raw_scores": raw_scores,
            "baseline_flags": baseline_flags,
            "baseline_scores": baseline_z,
        }

    def score_single(self, record: dict) -> dict:
        """Score one new record by appending it to the trailing history so
        rolling features have realistic local context, then scoring only the
        last row."""
        self._check_fitted()

        row = {col: float(record[col]) for col in self.value_cols}
        if self.has_timestamp:
            if TIMESTAMP_COL not in record:
                raise ValueError(f"Record is missing required '{TIMESTAMP_COL}' field.")
            row[TIMESTAMP_COL] = record[TIMESTAMP_COL]

        combined = pd.concat([self._history, pd.DataFrame([row])], ignore_index=True)
        features = engineer_features(combined, self.value_cols, self.rolling_window)
        features = features[self.feature_cols]
        last_feature = features.iloc[[-1]]

        X = self.scaler.transform(last_feature)
        raw_score = float(-self.model.score_samples(X)[0])
        norm_score = float(self._normalize(np.array([raw_score]))[0])
        flag = bool(raw_score > self.threshold_)

        baseline_flags, baseline_z = robust_zscore_flags(combined, self.value_cols, self.rolling_window)

        return {
            "anomaly": flag,
            "anomaly_score": norm_score,
            "raw_score": raw_score,
            "baseline_flag": bool(baseline_flags[-1]),
            "baseline_score": float(baseline_z[-1]),
        }

    def _check_fitted(self):
        if self.threshold_ is None or self.value_cols is None:
            raise RuntimeError("Detector has not been fitted yet.")

    # ------------------------------------------------------------------
    # Serialization helpers (for the in-memory model store)
    # ------------------------------------------------------------------
    def info(self) -> dict:
        return {
            "contamination": self.contamination,
            "rolling_window": self.rolling_window,
            "value_cols": self.value_cols,
            "feature_cols": self.feature_cols,
            "has_timestamp": self.has_timestamp,
            "threshold": self.threshold_,
        }
