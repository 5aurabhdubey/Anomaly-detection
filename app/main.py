"""
Anomaly Detection Service
=========================

Endpoints
---------
POST /detect         JSON body -> fit a model on the dataset, return
                      per-record anomaly flags/scores + a model_id.
POST /detect/upload  Same as /detect, but the dataset is a CSV file upload.
POST /score          Score a single new record against a previously fitted
                      model (returned as `model_id` from /detect).
GET  /models/{id}    Inspect a fitted model's metadata.
GET  /health         Liveness check.

See README.md for the modeling approach and design trade-offs.
"""

from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .detector import AnomalyDetector
from .schemas import (
    DetectRequest,
    DetectResponse,
    ModelInfoResponse,
    RecordResult,
    ScoreRequest,
    ScoreResponse,
)
from .store import get_model, save_model

app = FastAPI(
    title="Anomaly Detection Service",
    description="Fit an unsupervised anomaly detector on a numeric dataset and score records.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _infer_value_cols(df: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested:
        missing = [c for c in requested if c not in df.columns]
        if missing:
            raise HTTPException(400, f"value_cols not found in data: {missing}")
        return requested

    numeric_cols = [
        c for c in df.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric_cols:
        raise HTTPException(400, "No numeric columns found to analyze.")
    return numeric_cols


def _run_detection(df: pd.DataFrame, value_cols: list[str], contamination: float, rolling_window: int) -> DetectResponse:
    # Coerce value columns to numeric, surfacing bad data early.
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[value_cols].isna().any().any():
        raise HTTPException(400, "One or more value columns contain non-numeric or missing values.")

    detector = AnomalyDetector(contamination=contamination, rolling_window=rolling_window)
    try:
        result = detector.fit(df, value_cols)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    model_id = save_model(detector, n_training_records=len(df))

    results = [
        RecordResult(
            index=i,
            anomaly=bool(result["flags"][i]),
            anomaly_score=float(result["scores"][i]),
            baseline_flag=bool(result["baseline_flags"][i]),
            baseline_score=float(result["baseline_scores"][i]),
        )
        for i in range(len(df))
    ]
    n_anomalies = sum(r.anomaly for r in results)

    return DetectResponse(
        model_id=model_id,
        n_records=len(df),
        n_anomalies=n_anomalies,
        anomaly_rate=n_anomalies / len(df),
        contamination=contamination,
        rolling_window=rolling_window,
        value_cols=value_cols,
        has_timestamp=detector.has_timestamp,
        threshold=detector.threshold_,
        results=results,
    )


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------


@app.get("/")
def root():
    return {
        "message": "Anomaly Detection API Running",
        "docs": "/docs",
        "health": "/health"
    }
    
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest):
    """Fit a model on the given records and return per-record anomaly
    results. The fitted model is cached and returned as `model_id` for use
    with /score."""
    df = pd.DataFrame(request.records)
    value_cols = _infer_value_cols(df, request.value_cols)
    return _run_detection(df, value_cols, request.contamination, request.rolling_window)


@app.post("/detect/upload", response_model=DetectResponse)
async def detect_upload(
    file: UploadFile = File(..., description="CSV file with a header row."),
    contamination: float = 0.05,
    rolling_window: int = 12,
    value_cols: str | None = None,
):
    """Same as /detect, but accepts a CSV file upload.

    `value_cols`, if provided, should be a comma-separated list of column
    names, e.g. `value_cols=cpu,memory`.
    """
    if not (0.0 < contamination < 0.5):
        raise HTTPException(400, "contamination must be between 0 and 0.5.")
    if rolling_window < 2:
        raise HTTPException(400, "rolling_window must be >= 2.")

    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}") from e

    requested_cols = value_cols.split(",") if value_cols else None
    cols = _infer_value_cols(df, requested_cols)
    return _run_detection(df, cols, contamination, rolling_window)


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest):
    """Score a single new record against a previously fitted model."""
    entry = get_model(request.model_id)
    if entry is None:
        raise HTTPException(404, f"Unknown model_id: {request.model_id}")

    detector: AnomalyDetector = entry["detector"]
    missing = [c for c in detector.value_cols if c not in request.record]
    if missing:
        raise HTTPException(400, f"Record is missing required field(s): {missing}")

    try:
        result = detector.score_single(request.record)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    return ScoreResponse(
        model_id=request.model_id,
        anomaly=result["anomaly"],
        anomaly_score=result["anomaly_score"],
        threshold=detector.threshold_,
        baseline_flag=result["baseline_flag"],
        baseline_score=result["baseline_score"],
    )


@app.get("/models/{model_id}", response_model=ModelInfoResponse)
def model_info(model_id: str):
    entry = get_model(model_id)
    if entry is None:
        raise HTTPException(404, f"Unknown model_id: {model_id}")
    detector: AnomalyDetector = entry["detector"]
    info = detector.info()
    return ModelInfoResponse(
        model_id=model_id,
        contamination=info["contamination"],
        rolling_window=info["rolling_window"],
        value_cols=info["value_cols"],
        has_timestamp=info["has_timestamp"],
        threshold=info["threshold"],
        n_training_records=entry["n_training_records"],
    )
