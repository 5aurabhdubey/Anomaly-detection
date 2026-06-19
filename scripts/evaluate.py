"""
Evaluate the AnomalyDetector against NAB's labeled ground truth.

NAB ships `combined_windows.json`: for each data file, a list of
[start_timestamp, end_timestamp] windows during which a real anomaly was
occurring. We score every row in a NAB CSV with our detector and check
how many flagged points fall inside a labeled window (true positives)
vs. outside one (false positives), then report precision/recall/F1.

This is NOT the official NAB scoring algorithm (which uses a custom
time-decayed reward function described in the NAB whitepaper). It is a
simpler point-level approximation, which is appropriate for a one-week
take-home: it's transparent, easy to defend in an interview, and good
enough to demonstrate the model has signal. The README is explicit
about this simplification.

Usage:
    python scripts/evaluate.py --file ec2_cpu_utilization_24ae8d.csv
    python scripts/evaluate.py --all
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detector import AnomalyDetector  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LABELS_PATH = DATA_DIR / "combined_windows.json"
NAB_KEY_PREFIX = "realAWSCloudwatch/"


def load_windows(filename: str):
    with open(LABELS_PATH) as f:
        all_windows = json.load(f)
    key = f"{NAB_KEY_PREFIX}{filename}"
    windows = all_windows.get(key, [])
    return [(pd.Timestamp(start), pd.Timestamp(end)) for start, end in windows]


def in_any_window(ts: pd.Timestamp, windows) -> bool:
    return any(start <= ts <= end for start, end in windows)


def evaluate_file(filename: str, rolling_window: int = 12, contamination: float = 0.05,
                   verbose: bool = True) -> dict:
    df = pd.read_csv(DATA_DIR / filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    windows = load_windows(filename)

    detector = AnomalyDetector(rolling_window=rolling_window, contamination=contamination)
    fit_result = detector.fit(df, ["value"])
    flags = fit_result["flags"]

    ground_truth = df["timestamp"].apply(lambda ts: in_any_window(ts, windows)).values

    tp = int((flags & ground_truth).sum())
    fp = int((flags & ~ground_truth).sum())
    fn = int((~flags & ground_truth).sum())
    tn = int((~flags & ~ground_truth).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # "Did we flag at least one point inside each labeled window?" is a
    # more forgiving, NAB-style notion of recall: in production, catching
    # an anomalous *episode* at all matters more than flagging every
    # single point within it.
    windows_detected = 0
    for start, end in windows:
        mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
        if flags[mask.values].any():
            windows_detected += 1
    window_recall = windows_detected / len(windows) if windows else None

    result = {
        "file": filename,
        "n_records": len(df),
        "n_labeled_windows": len(windows),
        "n_points_in_windows": int(ground_truth.sum()),
        "n_flagged": int(flags.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "windows_detected": windows_detected,
        "window_recall": round(window_recall, 3) if window_recall is not None else None,
    }

    if verbose:
        print(f"\n=== {filename} ===")
        print(f"records={result['n_records']}  labeled_windows={result['n_labeled_windows']}  "
              f"points_in_windows={result['n_points_in_windows']}  flagged={result['n_flagged']}")
        print(f"point-level   precision={result['precision']}  recall={result['recall']}  f1={result['f1']}")
        print(f"window-level  detected {windows_detected}/{len(windows)} labeled anomaly windows "
              f"(window_recall={result['window_recall']})")

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="Single NAB CSV filename in data/ to evaluate")
    parser.add_argument("--all", action="store_true", help="Evaluate all CSVs in data/")
    parser.add_argument("--rolling-window", type=int, default=12)
    parser.add_argument("--contamination", type=float, default=0.05)
    args = parser.parse_args()

    files = []
    if args.all:
        files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
    elif args.file:
        files = [args.file]
    else:
        parser.error("Pass --file <name.csv> or --all")

    results = [
        evaluate_file(f, rolling_window=args.rolling_window, contamination=args.contamination)
        for f in files
    ]

    if len(results) > 1:
        print("\n=== Summary ===")
        avg_p = sum(r["precision"] for r in results) / len(results)
        avg_r = sum(r["recall"] for r in results) / len(results)
        avg_f1 = sum(r["f1"] for r in results) / len(results)
        total_windows = sum(r["n_labeled_windows"] for r in results)
        total_detected = sum(r["windows_detected"] for r in results)
        print(f"mean point-precision={avg_p:.3f}  mean point-recall={avg_r:.3f}  mean f1={avg_f1:.3f}")
        print(f"labeled-window detection rate: {total_detected}/{total_windows}")


if __name__ == "__main__":
    main()
