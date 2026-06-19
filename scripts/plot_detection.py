"""
Plot detector output against NAB ground-truth anomaly windows.

Produces one PNG per file in `data/`, saved to `scripts/plots/`. Useful for
sanity-checking the model visually and for including a figure in the README.

Usage:
    python scripts/plot_detection.py --file ec2_cpu_utilization_24ae8d.csv
    python scripts/plot_detection.py --all
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detector import AnomalyDetector  # noqa: E402
from scripts.evaluate import DATA_DIR, load_windows  # noqa: E402

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def plot_file(filename: str, rolling_window: int = 12, contamination: float = 0.05):
    df = pd.read_csv(DATA_DIR / filename)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    windows = load_windows(filename)

    detector = AnomalyDetector(rolling_window=rolling_window, contamination=contamination)
    fit_result = detector.fit(df, ["value"])
    flags = fit_result["flags"]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["timestamp"], df["value"], color="#4C72B0", linewidth=0.8, label="value")

    for i, (start, end) in enumerate(windows):
        ax.axvspan(start, end, color="orange", alpha=0.25,
                   label="labeled anomaly window" if i == 0 else None)

    flagged_points = df[flags]
    ax.scatter(flagged_points["timestamp"], flagged_points["value"],
               color="red", s=14, zorder=5, label="model-flagged point")

    ax.set_title(filename)
    ax.set_xlabel("time")
    ax.set_ylabel("value")
    ax.legend(loc="upper right")
    fig.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)
    out_path = PLOTS_DIR / f"{Path(filename).stem}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="Single NAB CSV filename in data/")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--rolling-window", type=int, default=12)
    parser.add_argument("--contamination", type=float, default=0.05)
    args = parser.parse_args()

    if args.all:
        files = sorted(p.name for p in DATA_DIR.glob("*.csv"))
    elif args.file:
        files = [args.file]
    else:
        parser.error("Pass --file <name.csv> or --all")

    for f in files:
        plot_file(f, rolling_window=args.rolling_window, contamination=args.contamination)


if __name__ == "__main__":
    main()
