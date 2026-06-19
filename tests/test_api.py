import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _synthetic_records(n=120, seed=0, anomaly_idx=60):
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=50, scale=2, size=n)
    if anomaly_idx is not None and anomaly_idx < n:
        values[anomaly_idx] = 500.0  # injected anomaly
    timestamps = pd.date_range("2024-01-01", periods=n, freq="5min")
    return [
        {"timestamp": ts.isoformat(), "value": float(v)}
        for ts, v in zip(timestamps, values)
    ]


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_detect_json_flags_injected_anomaly_and_returns_model_id():
    resp = client.post("/detect", json={"records": _synthetic_records()})
    assert resp.status_code == 200
    data = resp.json()

    assert data["n_records"] == 120
    assert data["value_cols"] == ["value"]
    assert data["has_timestamp"] is True
    assert data["results"][60]["anomaly"] is True
    assert data["n_anomalies"] >= 1
    assert "model_id" in data and len(data["model_id"]) > 0


def test_detect_rejects_too_few_records():
    resp = client.post("/detect", json={"records": _synthetic_records(n=5, anomaly_idx=None)})
    assert resp.status_code == 422  # pydantic min_length validation


@pytest.mark.parametrize("bad_contamination", [0.0, 0.5, -0.1, 1.0])
def test_detect_rejects_invalid_contamination(bad_contamination):
    resp = client.post(
        "/detect",
        json={"records": _synthetic_records(), "contamination": bad_contamination},
    )
    assert resp.status_code == 422


def test_detect_rejects_unknown_value_cols():
    resp = client.post(
        "/detect",
        json={"records": _synthetic_records(), "value_cols": ["does_not_exist"]},
    )
    assert resp.status_code == 400


def test_detect_rejects_non_numeric_value_column():
    records = [{"timestamp": "2024-01-01T00:00:00", "value": "not-a-number"}] * 15
    resp = client.post("/detect", json={"records": records})
    assert resp.status_code == 400


def test_detect_upload_csv():
    records = _synthetic_records(n=60, anomaly_idx=30)
    df = pd.DataFrame(records)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    resp = client.post(
        "/detect/upload",
        files={"file": ("data.csv", buf, "text/csv")},
        params={"rolling_window": 10},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["n_records"] == 60
    assert data["value_cols"] == ["value"]


def test_score_with_valid_and_invalid_model_id():
    detect_resp = client.post("/detect", json={"records": _synthetic_records()})
    model_id = detect_resp.json()["model_id"]

    ok = client.post(
        "/score",
        json={"model_id": model_id, "record": {"timestamp": "2024-01-05T00:00:00", "value": 50.1}},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert set(body) >= {"anomaly", "anomaly_score", "threshold", "baseline_flag", "baseline_score"}

    bad = client.post(
        "/score",
        json={"model_id": "does-not-exist", "record": {"timestamp": "2024-01-05T00:00:00", "value": 50.1}},
    )
    assert bad.status_code == 404


def test_score_missing_required_field():
    detect_resp = client.post("/detect", json={"records": _synthetic_records()})
    model_id = detect_resp.json()["model_id"]

    resp = client.post("/score", json={"model_id": model_id, "record": {"timestamp": "2024-01-05T00:00:00"}})
    assert resp.status_code == 400


def test_model_info_endpoint():
    detect_resp = client.post("/detect", json={"records": _synthetic_records(), "contamination": 0.1})
    model_id = detect_resp.json()["model_id"]

    resp = client.get(f"/models/{model_id}")
    assert resp.status_code == 200
    info = resp.json()
    assert info["contamination"] == 0.1
    assert info["value_cols"] == ["value"]
    assert info["n_training_records"] == 120

    missing = client.get("/models/does-not-exist")
    assert missing.status_code == 404


def test_multivariate_tabular_request_without_timestamp():
    rng = np.random.default_rng(2)
    records = [
        {"cpu": float(c), "mem": float(m)}
        for c, m in zip(rng.normal(0.5, 0.05, 50), rng.normal(0.6, 0.05, 50))
    ]
    records.append({"cpu": 0.99, "mem": 0.01})

    resp = client.post("/detect", json={"records": records, "rolling_window": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["has_timestamp"] is False
    assert set(data["value_cols"]) == {"cpu", "mem"}
    assert data["results"][-1]["anomaly"] is True
