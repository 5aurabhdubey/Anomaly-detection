"""
Generate synthetic server metrics (CPU%, memory%, p95 latency ms) with
injected anomalies, as a fallback/bonus dataset option alongside NAB.

We used the real NAB dataset as our primary evaluation set (see README),
but the assignment asks for the generation script to be included if
synthetic data is used, so this is provided for completeness and as an
easy way to stress-test the API with a clean, fully reproducible series
that has multivariate anomalies (NAB's CSVs are single-column).

Usage:
    python scripts/generate_synthetic_data.py
    python scripts/generate_synthetic_data.py --n 5000 --seed 7 --out data/synthetic_metrics.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate(n: int = 2000, seed: int = 42, freq: str = "1min") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2024-01-01", periods=n, freq=freq)

    t = np.arange(n)
    # Daily seasonality (period depends on the sampling frequency).
    period = pd.Timedelta("1D") / pd.Timedelta(freq)
    daily_cycle = np.sin(2 * np.pi * t / period)

    cpu = 35 + 10 * daily_cycle + rng.normal(0, 3, n)
    mem = 55 + 5 * daily_cycle + rng.normal(0, 2, n)
    # Latency is correlated with cpu (a realistic dependency between metrics).
    latency = 80 + 1.5 * (cpu - 35) + rng.normal(0, 5, n)

    cpu = np.clip(cpu, 0, 100)
    mem = np.clip(mem, 0, 100)
    latency = np.clip(latency, 1, None)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_pct": cpu.round(2),
        "mem_pct": mem.round(2),
        "latency_ms": latency.round(2),
    })

    # --- Inject anomalies -------------------------------------------------
    anomaly_mask = np.zeros(n, dtype=bool)

    # 1) Sharp CPU spike (e.g. runaway process) - short burst
    spike_start = rng.integers(int(n * 0.15), int(n * 0.30))
    spike_len = rng.integers(3, 8)
    df.loc[spike_start:spike_start + spike_len, "cpu_pct"] = rng.uniform(92, 100, spike_len + 1)
    anomaly_mask[spike_start:spike_start + spike_len + 1] = True

    # 2) Memory leak - gradual ramp that doesn't recover (level shift)
    leak_start = rng.integers(int(n * 0.45), int(n * 0.55))
    leak_len = min(int(n * 0.1), n - leak_start)
    ramp = np.linspace(0, 35, leak_len)
    df.loc[leak_start:leak_start + leak_len - 1, "mem_pct"] = np.clip(
        df.loc[leak_start:leak_start + leak_len - 1, "mem_pct"].values + ramp, 0, 100
    )
    anomaly_mask[leak_start:leak_start + leak_len] = True

    # 3) Latency anomaly decoupled from CPU (e.g. downstream dependency
    #    slowdown) - this is a "contextual" anomaly: latency is high while
    #    CPU stays normal, breaking the usual correlation.
    lat_start = rng.integers(int(n * 0.7), int(n * 0.85))
    lat_len = rng.integers(5, 12)
    df.loc[lat_start:lat_start + lat_len, "latency_ms"] = rng.uniform(400, 600, lat_len + 1)
    anomaly_mask[lat_start:lat_start + lat_len + 1] = True

    # 4) A few isolated single-point outliers scattered through the series.
    n_point_outliers = max(3, n // 500)
    candidate_idx = rng.choice(n, size=n_point_outliers, replace=False)
    for idx in candidate_idx:
        if anomaly_mask[idx]:
            continue
        col = rng.choice(["cpu_pct", "mem_pct", "latency_ms"])
        df.loc[idx, col] = df[col].mean() + rng.choice([-1, 1]) * df[col].std() * rng.uniform(6, 10)
        anomaly_mask[idx] = True

    df["is_anomaly"] = anomaly_mask
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freq", default="1min", help="Pandas frequency string, e.g. '1min', '5min'.")
    parser.add_argument("--out", default=str(DATA_DIR / "synthetic_metrics.csv"))
    args = parser.parse_args()

    df = generate(n=args.n, seed=args.seed, freq=args.freq)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows ({df['is_anomaly'].sum()} labeled anomalies) to {out_path}")


if __name__ == "__main__":
    main()
