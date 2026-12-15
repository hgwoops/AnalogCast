"""Predict one hourly time series with RA-TabPFN."""

import argparse
from pathlib import Path

import pandas as pd

from .model import HORIZONS, HourlyRA


def main():
    parser = argparse.ArgumentParser(prog="python -m ra_tabpfn", description=__doc__)
    parser.add_argument("csv", help="Observed hourly history through the forecast origin")
    parser.add_argument("--time", default="date", help="Timestamp column")
    parser.add_argument("--target", default="target", help="Observed target column")
    parser.add_argument("--horizon", type=int, required=True, choices=HORIZONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--first-origin",
        type=int,
        help="Number of rows available at the first rolling origin (default: all rows)",
    )
    parser.add_argument("--out", required=True, type=Path, help="New forecast CSV")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    try:
        y = pd.read_csv(args.csv, parse_dates=[args.time], index_col=args.time)[
            args.target
        ]
        n = len(y) if args.first_origin is None else args.first_origin
        if not 0 < n <= len(y):
            parser.error("First origin must be a valid history length")
        model = HourlyRA(y.iloc[:n], args.horizon, seed=args.seed)
        predictions = model.forecast(y)
        predictions.to_csv(args.out, mode="x")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(predictions)} forecast rows to {args.out}. Point estimate: q50.")


if __name__ == "__main__":
    main()
