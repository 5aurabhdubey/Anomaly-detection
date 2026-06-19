"""Pydantic models for request/response bodies.

Two ways to submit a dataset:
  * POST /detect            -> JSON body (DetectRequest)
  * POST /detect/upload      -> multipart CSV file upload

Both paths converge on the same DetectResponse shape.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DetectRequest(BaseModel):
    """JSON payload for /detect.

    `records` is a list of flat dicts. Each dict should contain the same
    numeric field(s) (e.g. {"timestamp": "...", "value": 12.3}), or for
    non-time-series data, just numeric fields (e.g. {"cpu": 0.5, "mem": 0.7}).
    """

    records: list[dict[str, Any]] = Field(..., min_length=10)
    value_cols: list[str] | None = Field(
        default=None,
        description=(
            "Which fields are the numeric values to analyze. If omitted, all "
            "numeric fields other than 'timestamp' are used."
        ),
    )
    contamination: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        description="Expected proportion of anomalies in the training data.",
    )
    rolling_window: int = Field(
        default=12,
        ge=2,
        description="Window size (in rows) for rolling statistics / robust z-score.",
    )


class RecordResult(BaseModel):
    index: int
    anomaly: bool
    anomaly_score: float = Field(description="IsolationForest-based score, ~0-1, higher = more unusual.")
    baseline_flag: bool = Field(description="Flagged by the simple robust-z-score baseline.")
    baseline_score: float = Field(description="Robust z-score magnitude from the baseline method.")


class DetectResponse(BaseModel):
    # `model_id` collides with Pydantic's reserved "model_" prefix (used for
    # things like model_config / model_dump). It's harmless here since we
    # don't use any model_* methods as field names, so we just disable the
    # protected-namespace warning rather than rename a perfectly clear field.
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    n_records: int
    n_anomalies: int
    anomaly_rate: float
    contamination: float
    rolling_window: int
    value_cols: list[str]
    has_timestamp: bool
    threshold: float
    results: list[RecordResult]


class ScoreRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    record: dict[str, Any] = Field(
        ..., description="A single new record, e.g. {'timestamp': '...', 'value': 12.3}"
    )


class ScoreResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    anomaly: bool
    anomaly_score: float
    threshold: float
    baseline_flag: bool
    baseline_score: float


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    contamination: float
    rolling_window: int
    value_cols: list[str]
    has_timestamp: bool
    threshold: float
    n_training_records: int
