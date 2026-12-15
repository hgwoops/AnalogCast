"""CPU-only checks for the hourly RA-TabPFN forecaster."""

import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ra_tabpfn import HourlyRA
from ra_tabpfn.model import HORIZONS, QUANTILES
from ra_tabpfn.retrieval import N, context


def history(length):
    t = np.arange(length)
    data = np.sin(t / 4.0) + 0.2 * np.cos(t / 23) + t / 1000
    return pd.Series(data, index=pd.date_range("2022-01-01", periods=length, freq="h"))


class TestHourlyRA(unittest.TestCase):
    def test_every_horizon(self):
        for h in HORIZONS:
            with self.subTest(h=h):
                y = history(N + 13 * h)
                model = HourlyRA(y, h)
                x, dates, cols, ends = model.features(y)
                self.assertEqual(model.fit_end, len(y) - 12 * h)
                self.assertEqual(len(dates), N + h)
                self.assertEqual(dates[N], y.index[-1] + pd.Timedelta(hours=1))
                np.testing.assert_array_equal(cols["lag_horizon"][-h:], x[-h:])
                self.assertTrue(np.isnan(cols["retrieval_pred"][:26]).all())
                self.assertTrue(np.isfinite(cols["retrieval_pred"][26:]).all())
                self.assertEqual(len(ends), 5)
                self.assertTrue((ends + h < N).all())
                self.assertTrue((np.diff(np.sort(ends)) >= 24).all())

    def test_target_does_not_enter_its_own_historical_feature(self):
        x = history(160).to_numpy()
        changed = x.copy()
        changed[90:] += 100
        np.testing.assert_array_equal(context(x)[:91], context(changed)[:91])

    def test_rolling_origin_keeps_the_first_fit(self):
        y = history(N + 13 * 96 + 96)
        model = HourlyRA(y.iloc[:-96], 96)
        before = model.beta.copy()
        model.features(y)
        np.testing.assert_array_equal(before, model.beta)
        with self.assertRaisesRegex(ValueError, "prefix"):
            model.features(y + 1)

    def test_bad_inputs(self):
        y = history(N + 13 * 96)
        with self.assertRaisesRegex(ValueError, "hourly grid"):
            HourlyRA(y.drop(y.index[20]), 96)
        with self.assertRaisesRegex(ValueError, "first origin"):
            HourlyRA(y.iloc[:-1], 96)
        with self.assertRaisesRegex(ValueError, "horizon"):
            HourlyRA(y, 95)

    def test_single_prediction_call_with_both_features(self):
        y = history(N + 13 * 96)
        calls = []

        class Pipeline:
            def __init__(self, temporal_features, **config):
                self.features = temporal_features

            def predict_df(self, history, prediction_length, quantiles):
                calls.append((len(history), prediction_length, quantiles))
                dates = pd.date_range(history.timestamp.iloc[0], periods=N + 96, freq="h")
                frame = pd.DataFrame(
                    index=pd.MultiIndex.from_product(
                        [["series"], dates], names=["item_id", "timestamp"]
                    )
                )
                for feature in self.features:
                    frame = feature.generate(frame)
                np.testing.assert_array_equal(frame.lag_horizon.iloc[-96:], y.iloc[-96:])
                assert np.isfinite(frame.retrieval_pred.iloc[-96:]).all()
                df = pd.DataFrame(np.tile(quantiles, (96, 1)), columns=quantiles)
                df["target"] = df[0.5]
                return df

        host = types.SimpleNamespace(
            TABPFN_TS_DEFAULT_FEATURES=[],
            TabPFNMode=types.SimpleNamespace(LOCAL="local"),
            TabPFNTSPipeline=Pipeline,
        )
        with patch.dict(
            "sys.modules",
            {
                "tabpfn_time_series": host,
                "tabpfn_time_series.features.feature_generator_base": types.SimpleNamespace(
                    FeatureGenerator=object
                ),
            },
        ):
            answer = HourlyRA(y, 96).forecast(y)
        self.assertEqual(calls, [(N, 96, QUANTILES)])
        self.assertEqual(answer.shape, (96, 9))
        self.assertTrue((answer.q50 == 0.5).all())
        self.assertEqual(answer.index[0], y.index[-1] + pd.Timedelta(hours=1))


if __name__ == "__main__":
    unittest.main()
