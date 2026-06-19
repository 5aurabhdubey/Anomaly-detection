"""In-memory store mapping model_id -> fitted AnomalyDetector.

This is intentionally simple (a process-local dict). For a production
deployment you'd swap this for something persistent (e.g. pickle the
detector to S3/disk or a model registry) — noted as a follow-up in the
README. Since the assignment scope is "small service" and detectors are
cheap to refit, in-memory is a reasonable trade-off for this exercise.
"""

from __future__ import annotations

import uuid

from .detector import AnomalyDetector

_MODELS: dict[str, dict] = {}


def save_model(detector: AnomalyDetector, n_training_records: int) -> str:
    model_id = str(uuid.uuid4())
    _MODELS[model_id] = {
        "detector": detector,
        "n_training_records": n_training_records,
    }
    return model_id


def get_model(model_id: str) -> dict | None:
    return _MODELS.get(model_id)


def model_count() -> int:
    return len(_MODELS)
