"""Paired comparison over many forecast origins instead of one.

Every earlier table rests on a single horizon, so it carries no variance: one
MAE per arm, no way to say whether a gap is larger than run-to-run noise. Slide
the forecast origin along the series and score each arm at every origin, then
report the paired win rate and the distribution of per-origin improvements.

    python scripts/rolling_origin_eval.py --dry-run
    python scripts/rolling_origin_eval.py --origins 20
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


def build_arms(case: Case) -> dict[str, list[FeatureGenerator]]:
    window = case.period or 24
    index = _multi_index(case.name, case.timestamps)

    lag = np.full(len(case.values), np.nan)
    lag[case.horizon :] = case.values[: len(case.values) - case.horizon]

    defaults = list(TABPFN_TS_DEFAULT_FEATURES)
    return {
        "base": defaults,
        "lag": [*defaults, ExternalColumn(pd.Series(lag, index=index), "lag_horizon")],
        "ret_replay": [*defaults, RetrievalFeatureGenerator(window=window, k=K)],
        "ret_pred": [*defaults, ContextPrediction(window, k=K)],
    }


def origin_indices(case: Case, count: int) -> list[int]:
    """Last-context-row positions that leave a full horizon of actuals."""
    window = case.period or 24
    low = window + case.horizon
    high = len(case.values) - 1 - case.horizon
    if high < low:
        return []
    return sorted({int(origin) for origin in np.linspace(low, high, count)})


def run_at(case: Case, origin: int, features: list[FeatureGenerator]) -> np.ndarray:
    horizon = case.horizon
    sub = Case(
        case.name,
        case.values[: origin + 1 + horizon],
        case.timestamps[: origin + 1 + horizon],
        n_context=origin + 1,
        horizon=horizon,
        period=case.period,
    )
    frame = pd.DataFrame(
        {
            "item_id": sub.name,
            "timestamp": sub.timestamps,
            "target": sub.values,
        }
    )
    pipeline = TabPFNTSPipeline(
        temporal_features=features, tabpfn_mode=TabPFNMode.LOCAL
    )
    forecast = pipeline.predict_df(
        frame.iloc[: sub.n_context].copy(), prediction_length=horizon
    )
    return forecast["target"].to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--origins", type=int, default=20)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save", action="store_true", help="write per-origin CSV")
    args = parser.parse_args()

    details = []
    for case in load_cases():
        if args.datasets and case.name not in args.datasets:
            continue
        origins = origin_indices(case, args.origins)
        arms = build_arms(case)
        print(f"\n{case.name}: {len(origins)} origins, horizon={case.horizon}")
        if not origins:
            print("  series too short for a rolling evaluation")
            continue
        if args.dry_run:
            print(f"  origins {origins[0]}..{origins[-1]}, arms {list(arms)}")
            continue

        scores = {name: [] for name in arms}
        for origin in origins:
            actual = case.values[origin + 1 : origin + 1 + case.horizon]
            for name, features in arms.items():
                predicted = run_at(case, origin, features)
                scores[name].append(float(np.abs(predicted - actual).mean()))

        base = np.asarray(scores["base"])
        rows = []
        for name, values in scores.items():
            values = np.asarray(values)
            rows.append(
                {
                    "arm": name,
                    "mean MAE": values.mean(),
                    "std": values.std(ddof=1),
                    "median": float(np.median(values)),
                    "mean gain": float((1.0 - values / base).mean()),
                    "win rate": float((values < base).mean()),
                }
            )
            for origin, mae in zip(origins, values):
                details.append(
                    {"dataset": case.name, "origin": origin, "arm": name, "MAE": mae}
                )
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda x: f"{x:8.4f}"
            )
        )

    if args.save and details:
        path = Path(__file__).resolve().parent.parent / "rolling_origin_results.csv"
        pd.DataFrame(details).to_csv(path, index=False)
        print(f"\nper-origin results written to {path}")


if __name__ == "__main__":
    main()
