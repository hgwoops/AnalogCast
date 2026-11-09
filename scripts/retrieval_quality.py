"""How informative are the retrieved analogues, before TabPFN sees them?

The end-to-end runs say retrieval barely helps, but not whether the analogues
are bad or the host ignores them. This measures the signal directly: correlate
each retrieval column on the horizon rows with the actual future, and compare
against ``lag_horizon`` (the simplest legal feature). No model weights needed.

    python scripts/retrieval_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle_attribution import Case, load_cases  # noqa: E402

from tabpfn_time_series.features import RetrievalFeatureGenerator

K = 5


def build_frame(case: Case) -> pd.DataFrame:
    target = case.values.copy()
    target[case.n_context :] = np.nan
    frame = pd.DataFrame(
        {
            "item_id": [case.name] * len(case.values),
            "timestamp": case.timestamps,
            "target": target,
            "_is_train": np.arange(len(case.values)) < case.n_context,
        }
    )
    return frame.set_index(["item_id", "timestamp"])


def score(column: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(column)
    if valid.sum() < 3 or np.std(column[valid]) < 1e-12:
        return float("nan"), float("nan")
    corr = float(np.corrcoef(column[valid], actual[valid])[0, 1])
    mae = float(np.abs(column[valid] - actual[valid]).mean())
    return corr, mae


def evaluate(case: Case, frame: pd.DataFrame, window: int) -> dict | None:
    generator = RetrievalFeatureGenerator(
        window=window, k=K, organization="aggregate"
    )
    out = generator.generate(frame)
    actual = case.values[case.n_context :]

    ends, scores = generator.select_segments(
        case.values, case.n_context, case.horizon
    )
    if len(ends) == 0:
        return None

    horizon = slice(case.n_context, None)
    column = out["retrieval_median"].to_numpy()
    corr, mae = score(column[horizon], actual)
    context_rows = np.arange(case.n_context)
    context_corr, _ = score(
        column[context_rows], case.values[context_rows]
    )

    lag = np.full(len(case.values), np.nan)
    lag[case.horizon :] = case.values[: len(case.values) - case.horizon]
    lag_corr, lag_mae = score(lag[horizon], actual)

    return {
        "window": window,
        "ratio": round(window / case.period, 2) if case.period else np.nan,
        "n": len(ends),
        "top sim": float(scores[0]),
        "ctx corr": context_corr,
        "ret corr": corr,
        "ret MAE": mae,
        "lag corr": lag_corr,
        "lag MAE": lag_mae,
    }


def main() -> None:
    for case in load_cases():
        frame = build_frame(case)
        period = case.period
        windows = (
            sorted({max(4, round(period * r)) for r in (0.5, 1.0, 2.0)})
            if period
            else [12, 24, 36]
        )
        rows = [
            row
            for window in windows
            if (row := evaluate(case, frame, window)) is not None
        ]
        print(f"\n{case.name}: period={period} context={case.n_context}")
        if not rows:
            print("  no legal segment at any window")
            continue
        print(
            pd.DataFrame(rows).to_string(
                index=False, float_format=lambda x: f"{x:8.3f}"
            )
        )


if __name__ == "__main__":
    main()
