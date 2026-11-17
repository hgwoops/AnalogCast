"""The RQ2/RQ3 grid: retrieval metric x feature organization.

The proposal asks two questions -- which similarity measure picks better
analogues, and how the retrieved segment should enter the table. Earlier
diagnostics pinned the organization: the replay column is row-heterogeneous and
the host ignores it, while the per-row prediction column fixes that. This script
holds organization fixed by metric (and vice versa) so the comparison the
proposal promises is finally run:

    python scripts/retrieval_grid_eval.py --dry-run
    python scripts/retrieval_grid_eval.py --datasets co2_weekly
    python scripts/retrieval_grid_eval.py --origins 20 --arms base lag dtw/per_row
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
from rolling_origin_eval import origin_indices  # noqa: E402

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features import RetrievalFeatureGenerator
from tabpfn_time_series.features.feature_generator_base import FeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

K = 5
METRICS = ("pearson", "euclidean", "dtw")
ORGANIZATIONS = ("aligned", "aggregate", "per_row")
ARM_NAMES = ("base", "lag") + tuple(
    f"{metric}/{organization}"
    for metric in METRICS
    for organization in ORGANIZATIONS
)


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
        for organization in ORGANIZATIONS:
            if organization == "per_row":
                feature: FeatureGenerator = ContextPrediction(
                    window, k=K, metric=metric
                )
            else:
                feature = RetrievalFeatureGenerator(
                    window=window, k=K, metric=metric, organization=organization
                )
            arms[f"{metric}/{organization}"] = [*defaults, feature]
    return arms


def sub_case(case: Case, origin: int) -> Case:
    """The series truncated so ``origin`` is the last context row."""
    stop = origin + 1 + case.horizon
    return Case(
        case.name,
        case.values[:stop],
        case.timestamps[:stop],
        n_context=origin + 1,
        horizon=case.horizon,
        period=case.period,
    )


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


def evaluate_single(case: Case, names: list[str]) -> pd.DataFrame:
    arms = build_arms(case)
    actual = case.values[case.n_context :]
    rows = []
    for name in names:
        predicted = run_arm(case, arms[name])
        rows.append({"arm": name, "MAE": float(np.abs(predicted - actual).mean())})

    table = pd.DataFrame(rows)
    base = table.loc[table["arm"] == "base", "MAE"]
    table["improvement vs base"] = (
        1.0 - table["MAE"] / base.iloc[0] if len(base) else np.nan
    )
    return table


def evaluate_rolling(case: Case, names: list[str], count: int) -> pd.DataFrame:
    origins = origin_indices(case, count)
    if not origins:
        return pd.DataFrame()

    scores = {name: [] for name in names}
    for origin in origins:
        sub = sub_case(case, origin)
        arms = build_arms(sub)
        actual = case.values[origin + 1 : origin + 1 + case.horizon]
        for name in names:
            predicted = run_arm(sub, arms[name])
            scores[name].append(float(np.abs(predicted - actual).mean()))

    base = np.asarray(scores["base"]) if "base" in scores else None
    rows = []
    for name in names:
        values = np.asarray(scores[name])
        rows.append(
            {
                "arm": name,
                "mean MAE": values.mean(),
                "std": values.std(ddof=1),
                "median": float(np.median(values)),
                "mean gain": (
                    float((1.0 - values / base).mean()) if base is not None else np.nan
                ),
                "win rate": (
                    float((values < base).mean()) if base is not None else np.nan
                ),
            }
        )
    print(f"  {len(origins)} origins ({origins[0]}..{origins[-1]})")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--origins",
        type=int,
        default=None,
        help="evaluate at this many rolling origins instead of one horizon",
    )
    parser.add_argument("--arms", nargs="*", default=None, help="subset of arm names")
    args = parser.parse_args()

    names = [name for name in ARM_NAMES if not args.arms or name in args.arms]
    for case in load_cases():
        if args.datasets and case.name not in args.datasets:
            continue
        print(f"\n{case.name}: context={case.n_context} horizon={case.horizon}")
        if args.dry_run:
            print(f"  {len(names)} arms: {names}")
            continue

        table = (
            evaluate_rolling(case, names, args.origins)
            if args.origins
            else evaluate_single(case, names)
        )
        if table.empty:
            print("  series too short for a rolling evaluation")
            continue

        table[["metric", "organization"]] = [
            tuple(name.split("/")) if "/" in name else ("-", name)
            for name in table["arm"]
        ]
        front = ["arm", "metric", "organization"]
        print(
            table[front + [c for c in table if c not in front]]
            .to_string(index=False, float_format=lambda x: f"{x:8.3f}")
        )


if __name__ == "__main__":
    main()
