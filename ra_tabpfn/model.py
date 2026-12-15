"""Forecast an hourly series from the history available at the forecast origin."""

import numpy as np
import pandas as pd

from .retrieval import N, Task, context, fit, queries

HORIZONS = (96, 192, 336, 720)
QUANTILES = [i / 10 for i in range(1, 10)]


def _history(y: pd.Series) -> pd.Series:
    if not isinstance(y, pd.Series) or not isinstance(y.index, pd.DatetimeIndex):
        raise ValueError("Provide a pandas Series with a DatetimeIndex")
    if len(y) < N:
        raise ValueError(f"Provide at least {N} hours of history")
    if y.index.hasnans or not y.index.equals(
        pd.date_range(y.index[0], periods=len(y), freq="h")
    ):
        raise ValueError("Timestamps must form a continuous increasing hourly grid")
    y = y.astype(float)
    if np.isinf(y.to_numpy()).any():
        raise ValueError("Infinite values in history")
    return y


class HourlyRA:
    """Fit a ranker at the first origin and reuse it for later forecasts."""

    def __init__(self, first_history: pd.Series, h: int, *, seed: int = 0):
        if h not in HORIZONS:
            raise ValueError("Use a horizon of 96, 192, 336 or 720 hours")
        y = _history(first_history)
        if len(y) < N + 13 * h:
            raise ValueError(f"Need at least {N + 13 * h} rows at the first origin")
        self.h = h
        self.seed = seed
        self.first = y.copy()
        # Leave twelve complete horizons between fitting labels and test targets.
        cut = len(y) - 12 * h
        self.beta, _, self.fit_end, _ = fit(y.iloc[:cut], Task("series", h))
        if self.fit_end > cut:
            raise RuntimeError("Ranker cutoff violation")

    def features(self, y: pd.Series):
        """Return context, timestamps, the two added columns and neighbor offsets."""
        y = _history(y)
        if not y.iloc[: len(self.first)].equals(self.first):
            raise ValueError("History must extend the unmodified first prefix")
        h = self.h
        x = y.ffill().to_numpy()[-N:]
        if not np.isfinite(x).all():
            raise ValueError("Unavailable values at the start of the forecast context")

        paths, weekly, stops = queries(x, h, self.beta)
        retrieval = np.r_[context(x), (paths + weekly) * 0.5]
        lag = np.r_[np.full(h, np.nan), x]
        if not np.isfinite(retrieval[-h:]).all() or np.any(stops + h >= N):
            raise RuntimeError("Invalid continuation")
        dates = pd.date_range(y.index[-N], periods=N + h, freq="h")
        columns = {"lag_horizon": lag, "retrieval_pred": retrieval}
        return x, dates, columns, stops

    def forecast(self, y: pd.Series) -> pd.DataFrame:
        """Predict the next h hours. The point forecast is the q50 column."""
        from tabpfn_time_series import (
            TABPFN_TS_DEFAULT_FEATURES,
            TabPFNMode,
            TabPFNTSPipeline,
        )
        from tabpfn_time_series.features.feature_generator_base import FeatureGenerator

        x, dates, columns, _ = self.features(y)
        key = pd.MultiIndex.from_product(
            [["series"], dates], names=["item_id", "timestamp"]
        )

        class HistoryColumn(FeatureGenerator):
            def __init__(self, name, values):
                self.name = name
                self.values = pd.Series(values, index=key)

            def generate(self, df):
                if not df.index.isin(key).all():
                    raise ValueError("Unexpected prediction timestamps")
                out = df.copy()
                out[self.name] = self.values.reindex(df.index).to_numpy()
                return out

        features = [
            *TABPFN_TS_DEFAULT_FEATURES,
            *(HistoryColumn(k, v) for k, v in columns.items()),
        ]
        host = TabPFNTSPipeline(
            temporal_features=features,
            tabpfn_mode=TabPFNMode.LOCAL,
            tabpfn_model_config={"random_state": self.seed},
        )
        history = pd.DataFrame(
            {"item_id": "series", "timestamp": dates[:N], "target": x}
        )
        out = host.predict_df(history, prediction_length=self.h, quantiles=QUANTILES)
        out.columns = out.columns.map(str)
        q = out[[str(v) for v in QUANTILES]].to_numpy()
        if q.shape != (self.h, 9) or not np.isfinite(q).all():
            raise RuntimeError("Invalid model output")
        np.testing.assert_allclose(
            q[:, 4], out["target"].to_numpy(), rtol=1e-5, atol=1e-5
        )
        return pd.DataFrame(
            q, index=dates[-self.h :], columns=[f"q{j * 10}" for j in range(1, 10)]
        ).rename_axis("timestamp")
