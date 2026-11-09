"""Is the retrieval column diluted by the rest of the feature set?

On CO2 the retrieval column tracks the future better than the full model does,
yet adding it makes the forecast worse. These arms separate the explanations:
adding the same column four times tests whether it is a weighting problem,
while dropping calendar or Fourier features tests which block is crowding it out.

    python scripts/feature_budget_eval.py --dry-run
    python scripts/feature_budget_eval.py --datasets co2_weekly
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle_attribution import Case, load_cases  # noqa: E402

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features import (
    AutoSeasonalFeature,
    CalendarFeature,
    RetrievalFeatureGenerator,
    RunningIndexFeature,
)
from tabpfn_time_series.features.feature_generator_base import FeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES


class DuplicateColumns(FeatureGenerator):
    """Copy an already generated column under new names."""

    def __init__(self, source: str, names: list[str]) -> None:
        self.source = source
        self.names = names

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for name in self.names:
            df[name] = df[self.source]
        return df


def build_arms(case: Case) -> dict[str, list[FeatureGenerator]]:
    window = case.period or 24

    def one_column() -> RetrievalFeatureGenerator:
        return RetrievalFeatureGenerator(window=window, k=1)

    return {
        "base": list(TABPFN_TS_DEFAULT_FEATURES),
        "base + 1 col": [*TABPFN_TS_DEFAULT_FEATURES, one_column()],
        "base + aggregate(4)": [
            *TABPFN_TS_DEFAULT_FEATURES,
            RetrievalFeatureGenerator(window=window, k=5, organization="aggregate"),
        ],
        "base + 1 col x4": [
            *TABPFN_TS_DEFAULT_FEATURES,
            one_column(),
            DuplicateColumns("retrieval_0", ["retrieval_b1", "retrieval_b2", "retrieval_b3"]),
        ],
        "no fourier": [RunningIndexFeature(), CalendarFeature(), one_column()],
        "no calendar": [RunningIndexFeature(), AutoSeasonalFeature(), one_column()],
        "minimal": [RunningIndexFeature(), one_column()],
    }


def make_frame(case: Case) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": case.name,
            "timestamp": case.timestamps,
            "target": case.values,
        }
    )


def run_arm(case: Case, features: list[FeatureGenerator]) -> np.ndarray:
    frame = make_frame(case)
    pipeline = TabPFNTSPipeline(
        temporal_features=features, tabpfn_mode=TabPFNMode.LOCAL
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
            for name, features in arms.items():
                print(f"  {name}: {count_columns(case, features)} columns")
            continue

        actual = case.values[case.n_context :]
        rows = []
        for name, features in arms.items():
            predicted = run_arm(case, features)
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
