"""Attribute forecast error to missing information with oracle features.

Each arm adds one column carrying information the model cannot normally see.
Comparing arms says where the error lives: if ``oracle_trend`` closes most of
the gap to ``oracle_leak`` (the target itself as a feature, an information
ceiling), the missing piece is trend extrapolation; if nothing but
``oracle_leak`` helps, the bottleneck is model capacity. The legal counterparts
(``trend_anchor``, ``seasonal_anchor``, ``lag_horizon``) use only context data
and bound what the model can capture without leaking the future.

    python scripts/oracle_attribution.py --dry-run      # featurize only, no weights
    python scripts/oracle_attribution.py                # full run
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features.feature_generator_base import FeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES


@dataclass
class Case:
    name: str
    values: np.ndarray
    timestamps: pd.DatetimeIndex
    n_context: int
    horizon: int
    period: int


class ExternalColumn(FeatureGenerator):
    """Attach externally computed values, keyed by (item_id, timestamp).

    Diagnostics only: some arms intentionally write values the model could not
    know at forecast time.
    """

    def __init__(self, values: pd.Series, name: str) -> None:
        self.values = values
        self.name = name

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.name] = self.values.reindex(df.index).to_numpy()
        return df


def _multi_index(item_id: str, timestamps: pd.DatetimeIndex) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [np.array([item_id] * len(timestamps), dtype=object), timestamps],
        names=["item_id", "timestamp"],
    )


def _yearly_case(
    name: str,
    years: np.ndarray,
    values: np.ndarray,
    n_context: int,
    horizon: int,
    period: int,
) -> Case:
    keep = n_context + horizon
    years = np.asarray(years, dtype=float)[-keep:]
    values = np.asarray(values, dtype=float)[-keep:]
    timestamps = pd.to_datetime([f"{int(year)}-01-01" for year in years])
    return Case(name, values, pd.DatetimeIndex(timestamps), n_context, horizon, period)


def load_cases() -> list[Case]:
    import statsmodels.api as sm

    co2 = sm.datasets.co2.load_pandas().data["co2"].dropna()
    keep = co2.tail(312)
    assert len(keep) == 312

    sunspots = sm.datasets.sunspots.load_pandas().data
    nile = sm.datasets.nile.load_pandas().data

    return [
        Case(
            "co2_weekly",
            keep.to_numpy(dtype=float),
            pd.DatetimeIndex(keep.index),
            n_context=260,
            horizon=52,
            period=52,
        ),
        _yearly_case(
            "sunspots_yearly",
            sunspots["YEAR"].to_numpy(),
            sunspots["SUNACTIVITY"].to_numpy(),
            n_context=200,
            horizon=22,
            period=11,
        ),
        _yearly_case(
            "nile_yearly",
            nile["year"].to_numpy(),
            nile["volume"].to_numpy(),
            n_context=70,
            horizon=30,
            period=0,
        ),
    ]


def build_arms(case: Case) -> dict[str, list[FeatureGenerator]]:
    n = len(case.values)
    index = _multi_index(case.name, case.timestamps)
    t = np.arange(n, dtype=float)
    n_context = case.n_context

    def column(values: np.ndarray, name: str) -> ExternalColumn:
        return ExternalColumn(pd.Series(values, index=index), name)

    def fitted_line(rows: slice) -> np.ndarray:
        coefficients = np.polyfit(t[rows], case.values[rows], 1)
        return np.polyval(coefficients, t)

    arms: dict[str, list[FeatureGenerator]] = {"base": []}

    # Information ceiling: the target itself, present on every row so the
    # column is not ignored in-context. Expected MAE near zero.
    arms["oracle_leak"] = [column(case.values, "oracle_leak")]

    arms["oracle_trend"] = [column(fitted_line(slice(None)), "oracle_trend")]
    arms["trend_anchor"] = [column(fitted_line(slice(None, n_context)), "trend_anchor")]

    # Legal "repeat last period": row p sees the value exactly one horizon back.
    lag_horizon = np.full(n, np.nan)
    lag_horizon[case.horizon :] = case.values[: n - case.horizon]
    arms["lag_horizon"] = [column(lag_horizon, "lag_horizon")]

    if case.period and n >= 2 * case.period:
        from statsmodels.tsa.seasonal import STL

        seasonal = STL(
            pd.Series(case.values), period=case.period, robust=True
        ).fit().seasonal
        arms["oracle_seasonal"] = [
            column(seasonal.to_numpy(), "oracle_seasonal")
        ]

        # Legal counterpart: decompose context only, then tile the last cycle.
        context_seasonal = STL(
            pd.Series(case.values[:n_context]), period=case.period, robust=True
        ).fit().seasonal.to_numpy()
        anchor = np.empty(n)
        anchor[:n_context] = context_seasonal
        offsets = np.arange(n - n_context) % case.period
        anchor[n_context:] = context_seasonal[n_context - case.period + offsets]
        arms["seasonal_anchor"] = [column(anchor, "seasonal_anchor")]

    return arms


def seasonal_naive(case: Case) -> np.ndarray:
    horizon = case.horizon
    if case.period:
        offsets = np.arange(horizon) % case.period
        return case.values[case.n_context - case.period + offsets]
    return np.full(horizon, case.values[case.n_context - 1])


def featurize_only(case: Case, extras: list[FeatureGenerator]) -> None:
    from tabpfn_time_series import TimeSeriesDataFrame

    frame = pd.DataFrame(
        {
            "item_id": case.name,
            "timestamp": case.timestamps,
            "target": case.values,
        }
    )
    context = TimeSeriesDataFrame(
        frame.iloc[: case.n_context],
        id_column="item_id",
        timestamp_column="timestamp",
    )
    future = TimeSeriesDataFrame(
        frame.iloc[case.n_context :].drop(columns="target"),
        id_column="item_id",
        timestamp_column="timestamp",
    )
    pipeline = TabPFNTSPipeline(
        temporal_features=[*TABPFN_TS_DEFAULT_FEATURES, *extras],
        tabpfn_mode=TabPFNMode.LOCAL,
    )
    train, test = pipeline.featurize(context, future)
    names = []
    for generator in extras:
        if hasattr(generator, "column_names"):
            names.extend(generator.column_names())
        else:
            names.append(generator.name)
    print(f"  {case.name}: train={train.shape} test={test.shape} added={names}")
    for name in names:
        on_context = int(train[name].notna().sum())
        on_horizon = int(test[name].notna().sum())
        print(f"    {name}: context rows with values {on_context}, horizon {on_horizon}")


def run(case: Case, extras: list[FeatureGenerator]) -> np.ndarray:
    frame = pd.DataFrame(
        {
            "item_id": case.name,
            "timestamp": case.timestamps,
            "target": case.values,
        }
    )
    pipeline = TabPFNTSPipeline(
        temporal_features=[*TABPFN_TS_DEFAULT_FEATURES, *extras],
        tabpfn_mode=TabPFNMode.LOCAL,
    )
    forecast = pipeline.predict_df(
        frame.iloc[: case.n_context].copy(), prediction_length=case.horizon
    )
    return forecast["target"].to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    for case in load_cases():
        if args.datasets and case.name not in args.datasets:
            continue
        actual = case.values[case.n_context :]
        naive_mae = float(np.abs(seasonal_naive(case) - actual).mean())
        arms = build_arms(case)
        print(f"\n{case.name}: context={case.n_context} horizon={case.horizon}")

        if args.dry_run:
            for extras in arms.values():
                featurize_only(case, extras)
            continue

        rows = []
        for name, extras in arms.items():
            predicted = run(case, extras)
            mae = float(np.abs(predicted - actual).mean())
            rows.append(
                {
                    "arm": name,
                    "MAE": mae,
                    "vs naive": mae / naive_mae,
                    "improvement vs base": np.nan,
                }
            )
        table = pd.DataFrame(rows)
        base = table.loc[table["arm"] == "base", "MAE"].iloc[0]
        table["improvement vs base"] = 1.0 - table["MAE"] / base
        print(table.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()
