"""Does similarity weighting beat equal-weight aggregation of retrieved segments?

The aggregate organization collapses the k aligned analogue columns into four
statistics. Uniform weights waste the fact that some analogues are much better
matches than others; similarity weighting lets the strongest match dominate.
``lag_horizon`` stays in the table because it is the control that decides whether
retrieval adds anything the simplest legal feature does not already carry.

    python scripts/aggregation_weighting_eval.py --dry-run
    python scripts/aggregation_weighting_eval.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle_attribution import (  # noqa: E402
    Case,
    ExternalColumn,
    _multi_index,
    featurize_only,
    load_cases,
    run,
    seasonal_naive,
)

from tabpfn_time_series.features import RetrievalFeatureGenerator

K = 5


def build_arms(case: Case) -> dict[str, list]:
    window = case.period or 24
    index = _multi_index(case.name, case.timestamps)

    lag = np.full(len(case.values), np.nan)
    lag[case.horizon :] = case.values[: len(case.values) - case.horizon]

    return {
        "base": [],
        "lag_horizon": [ExternalColumn(pd.Series(lag, index=index), "lag_horizon")],
        "retrieval aligned": [RetrievalFeatureGenerator(window=window, k=K)],
        "aggregate uniform": [
            RetrievalFeatureGenerator(window=window, k=K, organization="aggregate")
        ],
        "aggregate similarity": [
            RetrievalFeatureGenerator(
                window=window,
                k=K,
                organization="aggregate",
                weighting="similarity",
            )
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    for case in load_cases():
        if args.datasets and case.name not in args.datasets:
            continue
        arms = build_arms(case)
        print(
            f"\n{case.name}: context={case.n_context} horizon={case.horizon} "
            f"period={case.period} window={case.period or 24}"
        )

        if args.dry_run:
            for extras in arms.values():
                featurize_only(case, extras)
            continue

        actual = case.values[case.n_context :]
        naive_mae = float(np.abs(seasonal_naive(case) - actual).mean())
        rows = []
        for name, extras in arms.items():
            predicted = run(case, extras)
            mae = float(np.abs(predicted - actual).mean())
            rows.append({"arm": name, "MAE": mae, "vs naive": mae / naive_mae})

        table = pd.DataFrame(rows)
        base = table.loc[table["arm"] == "base", "MAE"].iloc[0]
        table["improvement vs base"] = 1.0 - table["MAE"] / base
        print(table.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))


if __name__ == "__main__":
    main()
