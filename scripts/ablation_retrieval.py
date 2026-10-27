"""Compare retrieval configurations against plain TabPFN-TS on a synthetic series.

    python scripts/ablation_retrieval.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline
from tabpfn_time_series.features import RetrievalFeatureGenerator
from tabpfn_time_series.pipeline import TABPFN_TS_DEFAULT_FEATURES

HORIZON = 24
WINDOW = 24
K = 3
N_CONTEXT = 24 * 60


def make_series(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(N_CONTEXT + HORIZON)
    return 10 + 0.01 * t + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, len(t))


def forecast_mae(values: np.ndarray, features: list) -> float:
    frame = pd.DataFrame(
        {
            "item_id": ["synthetic"] * len(values),
            "timestamp": pd.date_range("2021-01-01", periods=len(values), freq="h"),
            "target": values,
        }
    )
    pipeline = TabPFNTSPipeline(
        temporal_features=features, tabpfn_mode=TabPFNMode.LOCAL
    )
    predicted = pipeline.predict_df(
        frame.iloc[:N_CONTEXT], prediction_length=HORIZON
    )["target"].to_numpy()
    return float(np.abs(predicted - values[N_CONTEXT:]).mean())


def main() -> None:
    arms = {
        "tabpfn-ts": TABPFN_TS_DEFAULT_FEATURES,
        "retrieval pearson/aligned": [
            RetrievalFeatureGenerator(window=WINDOW, k=K),
            *TABPFN_TS_DEFAULT_FEATURES,
        ],
        "retrieval euclidean/aligned": [
            RetrievalFeatureGenerator(window=WINDOW, k=K, metric="euclidean"),
            *TABPFN_TS_DEFAULT_FEATURES,
        ],
        "retrieval pearson/aggregate": [
            RetrievalFeatureGenerator(
                window=WINDOW, k=K, organization="aggregate"
            ),
            *TABPFN_TS_DEFAULT_FEATURES,
        ],
    }

    rows = []
    for seed in (0, 1, 2):
        values = make_series(seed)
        row = {
            "seed": seed,
            "seasonal naive": float(
                np.abs(values[N_CONTEXT - HORIZON : N_CONTEXT] - values[N_CONTEXT:]).mean()
            ),
        }
        for name, features in arms.items():
            row[name] = forecast_mae(values, features)
        rows.append(row)
        print(f"seed {seed} done", flush=True)

    print(
        pd.DataFrame(rows).to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )


if __name__ == "__main__":
    main()
