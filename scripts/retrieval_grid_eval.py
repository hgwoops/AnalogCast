"""The RQ2/RQ3 grid: retrieval metric x feature organization.

The proposal asks two questions -- which similarity measure picks better
analogues, and how the retrieved segment should enter the table. Earlier
diagnostics pinned the organization: the replay column is row-heterogeneous and
the host ignores it, while the per-row prediction column fixes that. This script
holds organization fixed by metric (and vice versa) so the comparison the
proposal promises is finally run:

    python scripts/retrieval_grid_eval.py --dry-run
    python scripts/retrieval_grid_eval.py --datasets co2_weekly
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_injection_eval import ContextPrediction  # noqa: E402
from oracle_attribution import Case, ExternalColumn, _multi_index, load_cases  # noqa: E402

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features import RetrievalFeatureGenerator
from tabpfn_time_series.features.feature_generator_base import FeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

K = 5
METRICS = ("pearson", "euclidean", "dtw")
ORGANIZATIONS = ("aligned", "aggregate", "per_row")


def build_arms(case: Case) -> dict[str, list[FeatureGenerator]]:
    window = case.period or 24
    index = _multi_index(case.name, case.timestamps)

    lag = np.full(len(case.values), np.nan)
    lag[case.horizon :] = case.values[: len(case.values) - case.horizon]

    defaults = list(TABPFN_TS_DEFAULT_FEATURES)
    arms: dict[str, list[FeatureGenerator]] = {
        "base": defaults,
        "lag": [*defaults, ExternalColumn(pd.Series(lag, index=index), "lag_horizon")],
    }
    for metric in METRICS:
        for organization in ("aligned", "aggregate"):
            arms[f"{metric}/{organization}"] = [
                *defaults,
                RetrievalFeatureGenerator(
                    window=window, k=K, metric=metric, organization=organization
                ),
            ]
        arms[f"{metric}/per_row"] = [
            *defaults,
            ContextPrediction(window, k=K, metric=metric),
        ]
    return arms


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
            print(f"  {len(arms)} arms: {list(arms)}")
            continue

        actual = case.values[case.n_context :]
        rows = []
        for name, features in arms.items():
            predicted = run_arm(case, features)
            rows.append(
                {"arm": name, "MAE": float(np.abs(predicted - actual).mean())}
            )

        table = pd.DataFrame(rows)
        base = table.loc[table["arm"] == "base", "MAE"].iloc[0]
        table["improvement vs base"] = 1.0 - table["MAE"] / base
        table[["metric", "organization"]] = [
            tuple(name.split("/")) if "/" in name else ("-", name)
            for name in table["arm"]
        ]
        print(
            table[["arm", "metric", "organization", "MAE", "improvement vs base"]]
            .to_string(index=False, float_format=lambda x: f"{x:8.3f}")
        )


if __name__ == "__main__":
    main()
