"""Paired rolling forecast diagnostics for the RA-TabPFN experiments.

From an installed checkout with local weights:
    python scripts/paired_retrieval_eval.py --out results/paired
    python scripts/paired_retrieval_eval.py --dataset sunspots_yearly --window 6 --out results/w6

Use a fresh output directory for each run. --non-overlap selects disjoint test
intervals from the original grid. --audit-only needs no model weights.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def direct_forecasts(values, n, horizon, generator):
    match = generator._match(values, n, horizon)
    starts = np.asarray(match["idx"], dtype=int)
    if not starts.size:
        raise ValueError("No legal neighbour at this origin")
    rows = starts[:, None] + generator.window + np.arange(horizon)
    if rows.max() >= n:
        raise AssertionError("Neighbour continuation crosses forecast origin")
    paths = values[rows] - match["mean_segment"][starts, None] + match["mean_query"]
    return paths.mean(axis=0), np.median(paths, axis=0)


def add_gate(table):
    """At each origin, use only earlier, fully observed forecast windows."""
    wide = table.pivot(index=["origin", "lead"], columns="arm", values="forecast")
    observed = table.drop_duplicates(["origin", "lead"]).set_index(["origin", "lead"])
    errors = wide[["base", "per_row"]].sub(observed.actual, axis=0).abs()
    result = []
    horizon = wide.index.get_level_values("lead").max()
    for origin, forecasts in wide.groupby(level="origin"):
        mature = errors.index.get_level_values("origin") + horizon <= origin
        past = errors[mature].groupby(level="lead").mean()
        use_ret = (past.per_row < past.base).reindex(
            forecasts.index.get_level_values("lead"), fill_value=False
        )
        rows = observed.loc[forecasts.index].reset_index()
        rows["forecast"] = np.where(use_ret, forecasts.per_row, forecasts.base)
        rows["arm"] = "historical_gate"
        rows["selected"] = np.where(use_ret, "per_row", "base")
        result.append(rows)
    return pd.concat([table, *result], ignore_index=True)


def evaluate(case, args):
    from feature_injection_eval import ContextPrediction
    from retrieval_grid_eval import build_arms, run_arm, sub_case
    from rolling_origin_eval import origin_indices
    from tabpfn_time_series.features import RetrievalFeatureGenerator

    window = args.window or case.period or 24
    feature = ContextPrediction(window, k=args.k, metric=args.metric)
    generator = RetrievalFeatureGenerator(window=window, k=args.k, metric=args.metric)
    origins = origin_indices(case, args.origins)
    kept = []
    for origin in origins:
        if origin < window + case.horizon:
            continue
        if not args.non_overlap or not kept or origin >= kept[-1] + case.horizon:
            kept.append(origin)
    if not kept:
        raise ValueError(f"No eligible origins for {case.name}, window={window}")
    rows, timings = [], []
    for origin in kept:
        sub = sub_case(case, origin)
        n, h = sub.n_context, sub.horizon
        start = perf_counter()
        mean, median = direct_forecasts(sub.values, n, h, generator)
        timings.append((origin, n, "direct", perf_counter() - start))
        column = feature._series(sub.values, n, h)
        poisoned = sub.values.copy()
        poisoned[n:] = np.random.default_rng(origin).normal(size=h)
        np.testing.assert_array_equal(column, feature._series(poisoned, n, h))
        np.testing.assert_allclose(column[n:], median)
        if args.audit_only:
            continue
        arms = build_arms(sub)
        predictions = {"direct_mean": mean, "direct_median": median}
        for name, features in [
            ("base", arms["base"]), ("lag", arms["lag"]),
            ("per_row", [*arms["base"], feature]),
        ]:
            start = perf_counter()
            predictions[name] = run_arm(sub, features)
            timings.append((origin, n, name, perf_counter() - start))
        predictions["blend"] = (predictions["base"] + mean) / 2
        for name, pred in predictions.items():
            if np.shape(pred) != (h,) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid forecast: {case.name}/{origin}/{name}")
            rows.extend((origin, j, name, actual, forecast)
                        for j, (actual, forecast) in enumerate(zip(sub.values[n:], pred), 1))
    print(f"{case.name}: checked {len(kept)} origins; horizon={case.horizon}; origins={kept}")
    if args.audit_only:
        return
    dest = args.out / case.name
    dest.mkdir(parents=True, exist_ok=False)
    settings = {"dataset": case.name, "window": window, "k": args.k, "metric": args.metric,
                "horizon": case.horizon, "origins": kept, "non_overlap": args.non_overlap}
    (dest / "settings.json").write_text(json.dumps(settings, indent=2))
    table = add_gate(pd.DataFrame(rows, columns=["origin", "lead", "arm", "actual", "forecast"]))
    table["abs_error"] = (table.forecast - table.actual).abs()
    table.to_csv(dest / "forecasts.csv", index=False)
    table.groupby(["lead", "arm"]).abs_error.mean().unstack().to_csv(dest / "by_lead.csv")
    scores = table.groupby(["origin", "arm"]).abs_error.mean().unstack()
    scores.to_csv(dest / "by_origin.csv")
    pairs = []
    for ref in ("base", "lag", "direct_mean", "direct_median", "blend"):
        for arm in scores:
            delta = scores[arm] - scores[ref]
            pairs.append((ref, arm, delta.mean(), (delta < 0).mean(), len(delta)))
    pd.DataFrame(pairs, columns=["reference", "arm", "mean_mae_difference", "win_rate",
                                 "origins"]).to_csv(dest / "paired.csv", index=False)
    pd.DataFrame(timings, columns=["origin", "context", "arm", "seconds"]).to_csv(
        dest / "timing.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/paired"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset")
    source.add_argument("--csv", type=Path, help="Held-out regular series: timestamp,target")
    parser.add_argument("--horizon", type=int, help="Forecast length for --csv")
    parser.add_argument("--period", type=int, default=0, help="Seasonal period for --csv")
    parser.add_argument("--window", type=int)
    parser.add_argument("--origins", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--metric", choices=["pearson", "euclidean", "dtw"], default="pearson")
    parser.add_argument("--non-overlap", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if min(args.origins, args.k, args.window if args.window is not None else 1) < 1:
        parser.error("origins, k and window must be positive")
    from oracle_attribution import Case, load_cases
    if args.csv:
        if not args.horizon or args.horizon < 1 or args.period < 0:
            parser.error("--csv requires positive --horizon and nonnegative --period")
        frame = pd.read_csv(args.csv)
        ts = pd.DatetimeIndex(pd.to_datetime(frame.timestamp))
        values = frame.target.to_numpy(dtype=float)
        if (len(ts) < 3 or not ts.is_monotonic_increasing or ts.has_duplicates
                or pd.infer_freq(ts) is None or not np.isfinite(values).all()):
            parser.error("CSV requires regular, ordered timestamps and finite targets")
        cases = [Case(args.csv.stem, values, ts, len(ts) - args.horizon,
                      args.horizon, args.period)]
    else:
        cases = [c for c in load_cases() if args.dataset in (None, c.name)]
    if not cases:
        parser.error("unknown dataset")
    for case in cases:
        evaluate(case, args)


if __name__ == "__main__":
    main()
