"""Forecast a synthetic series with retrieval-augmented features.

    python scripts/retrieval_forecast.py --featurize-only   # no model weights needed
    python scripts/retrieval_forecast.py                    # full forecast
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from tabpfn_time_series.features import RetrievalFeatureGenerator


def make_series(n: int, period: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 10 + 0.01 * t + 3 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.3, n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--featurize-only", action="store_true")
    parser.add_argument("--context", type=int, default=24 * 60)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline, TimeSeriesDataFrame
    from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

    values = make_series(args.context + args.horizon)
    frame = pd.DataFrame(
        {
            "item_id": ["synthetic"] * len(values),
            "timestamp": pd.date_range("2021-01-01", periods=len(values), freq="h"),
            "target": values,
        }
    )
    context = frame.iloc[: args.context].copy()
    future = frame.iloc[args.context :].drop(columns="target")
    actual = values[args.context :]

    retrieval = RetrievalFeatureGenerator(window=args.window, k=args.k)
    pipeline = TabPFNTSPipeline(
        temporal_features=[retrieval, *TABPFN_TS_DEFAULT_FEATURES],
        tabpfn_mode=TabPFNMode.LOCAL,
    )

    if args.featurize_only:
        train, test = pipeline.featurize(
            TimeSeriesDataFrame(
                context, id_column="item_id", timestamp_column="timestamp"
            ),
            TimeSeriesDataFrame(
                future, id_column="item_id", timestamp_column="timestamp"
            ),
        )
        names = retrieval.column_names()
        print(f"added columns: {names}")
        print(
            "context rows with retrieval values: "
            f"{train[names].notna().all(axis=1).sum()}"
        )
        print(
            "horizon rows with retrieval values: "
            f"{test[names].notna().all(axis=1).sum()}"
        )
        print(test[names].head(3).to_string())
        return

    forecast = pipeline.predict_df(context, prediction_length=args.horizon)
    predicted = forecast["target"].to_numpy()
    naive = values[args.context - args.horizon : args.context]

    print(f"MAE (retrieval): {np.abs(predicted - actual).mean():.4f}")
    print(f"MAE (seasonal naive): {np.abs(naive - actual).mean():.4f}")
    print(pd.DataFrame({"actual": actual, "predicted": predicted}).head(8).to_string())


if __name__ == "__main__":
    main()
