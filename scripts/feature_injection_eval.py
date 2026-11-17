"""Why does TabPFN ignore an informative retrieval column?

A linear map fitted on context rows reaches MAE 0.36 on CO2 using the same
column, while TabPFN with the full feature set reaches 0.53. These arms test
the three cheap explanations -- NaN imputation, ensemble median, and the
column changing meaning between context and horizon rows -- plus a column
whose meaning is identical on both sides of the split.

    python scripts/feature_injection_eval.py --dry-run
    python scripts/feature_injection_eval.py --datasets co2_weekly
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle_attribution import Case, ExternalColumn, _multi_index, load_cases  # noqa: E402

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features import RetrievalFeatureGenerator
from tabpfn_time_series.features.feature_generator_base import FeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

K = 5


class FillNa(FeatureGenerator):
    """Forward-fill a generated column so TabPFN never has to impute it."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for name in self.columns:
            df[name] = df.groupby(level="item_id", sort=False)[name].transform(
                lambda series: series.ffill().bfill()
            )
        return df


class ContextPrediction(FeatureGenerator):
    """Per-row retrieval forecast, so the column means the same thing on both sides.

    On a context row the column is the one-step-ahead analogue forecast made at
    that row's own origin; on a horizon row it is the analogue forecast made at
    the split. Both read "the expected value of this row", unlike the replay
    column whose context rows are lagged values.

    Costs one segment match per context row, so this is a diagnostic, not a
    feature for long series.
    """

    def __init__(
        self,
        window: int,
        k: int = K,
        name: str = "retrieval_pred",
        metric: str = "pearson",
    ) -> None:
        self.window = window
        self.k = k
        self.name = name
        self.metric = metric

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        target = df["target"].to_numpy(dtype=float)
        timestamps = df.index.get_level_values("timestamp").to_numpy()
        is_train = df["_is_train"].to_numpy(dtype=bool)
        column = np.full(len(df), np.nan)

        for _item_id, positions in df.groupby(level="item_id", sort=False).indices.items():
            order = np.argsort(timestamps[positions], kind="stable")
            positions = positions[order]
            values = target[positions]
            n_context = int(is_train[positions].sum())
            horizon = len(values) - n_context
            column[positions] = self._series(values, n_context, horizon)

        df[self.name] = column
        return df

    def _series(self, values: np.ndarray, n_context: int, horizon: int) -> np.ndarray:
        generator = RetrievalFeatureGenerator(
            window=self.window, k=self.k, metric=self.metric
        )
        result = np.full(len(values), np.nan)

        for row in range(n_context):
            # Row `row` is one step after its own origin, which is row - 1.
            result[row] = self._forecast(generator, values, row, 1, 1)

        for step in range(horizon):
            # Row n_context + step is step + 1 positions after the anchor.
            result[n_context + step] = self._forecast(
                generator, values, n_context, horizon, step + 1
            )
        return result

    @staticmethod
    def _forecast(
        generator: RetrievalFeatureGenerator,
        values: np.ndarray,
        n_context: int,
        horizon: int,
        relative: int,
    ) -> float:
        match = generator._match(values, n_context, horizon)
        if len(match["idx"]) == 0:
            return float("nan")

        estimates = []
        for index in match["idx"]:
            source = int(index) + generator.window - 1 + relative
            if 0 <= source < n_context:
                estimates.append(
                    values[source]
                    - match["mean_segment"][index]
                    + match["mean_query"]
                )
        return float(np.median(estimates)) if estimates else float("nan")


def make_frame(case: Case) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": case.name,
            "timestamp": case.timestamps,
            "target": case.values,
        }
    )


def build_arms(case: Case) -> dict[str, tuple[list[FeatureGenerator], str]]:
    window = case.period or 24

    def retrieval(**kwargs) -> RetrievalFeatureGenerator:
        kwargs.setdefault("k", K)
        return RetrievalFeatureGenerator(window=window, **kwargs)

    index = _multi_index(case.name, case.timestamps)
    lag = np.full(len(case.values), np.nan)
    lag[case.horizon :] = case.values[: len(case.values) - case.horizon]
    lag_column = ExternalColumn(pd.Series(lag, index=index), "lag_horizon")

    defaults = list(TABPFN_TS_DEFAULT_FEATURES)
    return {
        "base": (defaults, "median"),
        "base + ret": ([*defaults, retrieval(k=1)], "median"),
        "base + ret (ffill)": (
            [*defaults, retrieval(k=1), FillNa(["retrieval_0"])],
            "median",
        ),
        "base + ret (mean)": ([*defaults, retrieval(k=1)], "mean"),
        "base + ret (mode)": ([*defaults, retrieval(k=1)], "mode"),
        "base + ret_pred": ([*defaults, ContextPrediction(window)], "median"),
        "base + lag": ([*defaults, lag_column], "median"),
        "base + lag + ret": ([*defaults, lag_column, retrieval(k=1)], "median"),
    }


def run_arm(
    case: Case, features: list[FeatureGenerator], output_selection: str
) -> np.ndarray:
    frame = make_frame(case)
    pipeline = TabPFNTSPipeline(
        temporal_features=features,
        tabpfn_mode=TabPFNMode.LOCAL,
        tabpfn_output_selection=output_selection,
    )
    forecast = pipeline.predict_df(
        frame.iloc[: case.n_context].copy(), prediction_length=case.horizon
    )
    return forecast["target"].to_numpy()


def count_columns(case: Case, features: list[FeatureGenerator]) -> int:
    from tabpfn_time_series import TimeSeriesDataFrame

    frame = make_frame(case)
    context = TimeSeriesDataFrame(
        frame.iloc[: case.n_context], id_column="item_id", timestamp_column="timestamp"
    )
    future = TimeSeriesDataFrame(
        frame.iloc[case.n_context :].drop(columns="target"),
        id_column="item_id",
        timestamp_column="timestamp",
    )
    pipeline = TabPFNTSPipeline(
        temporal_features=features, tabpfn_mode=TabPFNMode.LOCAL
    )
    train, _ = pipeline.featurize(context, future)
    return train.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    for case in load_cases():
        if args.datasets and case.name not in args.datasets:
            continue
        arms = build_arms(case)
        print(f"\n{case.name}: context={case.n_context} horizon={case.horizon}")

        if args.dry_run:
            for name, (features, selection) in arms.items():
                print(
                    f"  {name}: {count_columns(case, features)} columns, "
                    f"selection={selection}"
                )
            continue

        actual = case.values[case.n_context :]
        rows = []
        for name, (features, selection) in arms.items():
            predicted = run_arm(case, features, selection)
            rows.append(
                {
                    "arm": name,
                    "columns": count_columns(case, features),
                    "MAE": float(np.abs(predicted - actual).mean()),
                }
            )

        table = pd.DataFrame(rows)
        base = table.loc[table["arm"] == "base", "MAE"].iloc[0]
        table["improvement vs base"] = 1.0 - table["MAE"] / base
        print(table.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()
