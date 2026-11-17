import numpy as np
import pandas as pd
import pytest

from tabpfn_time_series.features import RetrievalFeatureGenerator

WINDOW = 32
HORIZON = 16
N_CONTEXT = 400


def build_frame(series, n_context, item_id="a"):
    """Mirror the frame FeatureTransformer hands to a generator."""
    series = np.asarray(series, dtype=float)
    n = len(series)
    target = series.copy()
    target[n_context:] = np.nan
    frame = pd.DataFrame(
        {
            "item_id": [item_id] * n,
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="h"),
            "target": target,
            "_is_train": np.arange(n) < n_context,
        }
    )
    return frame.set_index(["item_id", "timestamp"])


def motif_series(seed=0):
    """Query window repeats a past motif; that episode's continuation is known."""
    rng = np.random.default_rng(seed)
    n = N_CONTEXT + HORIZON
    values = rng.normal(size=n)
    motif = np.linspace(-3.0, 3.0, WINDOW) + 0.1 * rng.normal(size=WINDOW)
    continuation = rng.normal(size=HORIZON) + 2.0

    start = 100
    values[start : start + WINDOW] = motif
    values[start + WINDOW : start + WINDOW + HORIZON] = continuation
    values[N_CONTEXT - WINDOW : N_CONTEXT] = motif
    return values, continuation


def test_periodic_series_recovers_future():
    period = 24
    n_context = period * 8
    t = np.arange(n_context + period)
    values = np.sin(2 * np.pi * t / period)

    out = RetrievalFeatureGenerator(window=period, k=1).generate(
        build_frame(values, n_context)
    )

    assert np.allclose(out["retrieval_0"].to_numpy()[n_context:], values[n_context:])


def test_continuation_matches_the_matched_episode():
    values, continuation = motif_series()
    out = RetrievalFeatureGenerator(window=WINDOW, k=1).generate(
        build_frame(values, N_CONTEXT)
    )

    horizon_values = out["retrieval_0"].to_numpy()[N_CONTEXT:]
    assert np.allclose(horizon_values, continuation)


def test_context_rows_carry_values():
    """Without signal on context rows TabPFN has nothing to fit these columns on."""
    values, _ = motif_series()
    out = RetrievalFeatureGenerator(window=WINDOW, k=1).generate(
        build_frame(values, N_CONTEXT)
    )
    column = out["retrieval_0"].to_numpy()

    assert np.isfinite(column).sum() >= 100
    assert np.isfinite(column[N_CONTEXT - 1])
    assert np.isfinite(column[N_CONTEXT:]).all()


def test_segments_never_read_at_or_after_origin():
    values, _ = motif_series()
    generator = RetrievalFeatureGenerator(window=WINDOW, k=5, min_gap=WINDOW)

    ends, _ = generator.select_segments(values, N_CONTEXT, HORIZON)

    assert len(ends) > 0
    assert (ends + HORIZON <= N_CONTEXT - 1).all()


def test_min_gap_keeps_matches_apart():
    values, _ = motif_series()
    generator = RetrievalFeatureGenerator(window=WINDOW, k=5, min_gap=64)

    ends, _ = generator.select_segments(values, N_CONTEXT, HORIZON)

    gaps = np.abs(np.subtract.outer(ends, ends))
    np.fill_diagonal(gaps, np.iinfo(gaps.dtype).max)
    assert gaps.min() >= 64


def test_similarity_floor_skips_weak_matches():
    values, _ = motif_series()
    generator = RetrievalFeatureGenerator(
        window=WINDOW, k=5, similarity_floor=0.999
    )
    ends, scores = generator.select_segments(values, N_CONTEXT, HORIZON)

    assert len(ends) == 1
    assert scores[0] > 0.999


def test_column_names():
    assert RetrievalFeatureGenerator(window=8, k=3).column_names() == [
        "retrieval_0",
        "retrieval_1",
        "retrieval_2",
    ]
    aggregate = RetrievalFeatureGenerator(
        window=8, k=3, organization="aggregate", include_similarity=True
    )
    assert aggregate.column_names() == [
        "retrieval_mean",
        "retrieval_median",
        "retrieval_q10",
        "retrieval_q90",
        "retrieval_sim_0",
        "retrieval_sim_1",
        "retrieval_sim_2",
    ]


def test_aggregate_columns_are_populated():
    values, _ = motif_series()
    generator = RetrievalFeatureGenerator(
        window=WINDOW, k=3, organization="aggregate"
    )
    out = generator.generate(build_frame(values, N_CONTEXT))

    for name in generator.column_names():
        assert name in out.columns
    assert np.isfinite(out["retrieval_mean"].to_numpy()[N_CONTEXT:]).all()


def test_similarity_weighting_is_populated():
    values, _ = motif_series()
    generator = RetrievalFeatureGenerator(
        window=WINDOW, k=3, organization="aggregate", weighting="similarity"
    )
    out = generator.generate(build_frame(values, N_CONTEXT))

    for name in generator.column_names():
        assert name in out.columns
        assert np.isfinite(out[name].to_numpy()[N_CONTEXT:]).all()


def test_similarity_weighting_tracks_the_best_match():
    """A weak analogue must not drag the aggregate away from the closest one."""
    values, _ = motif_series()
    frame = build_frame(values, N_CONTEXT)

    aligned = RetrievalFeatureGenerator(window=WINDOW, k=3).generate(frame)
    uniform = RetrievalFeatureGenerator(
        window=WINDOW, k=3, organization="aggregate"
    ).generate(frame)
    weighted = RetrievalFeatureGenerator(
        window=WINDOW, k=3, organization="aggregate", weighting="similarity"
    ).generate(frame)

    horizon = slice(N_CONTEXT, None)
    best = aligned["retrieval_0"].to_numpy()[horizon]
    uniform_gap = np.abs(uniform["retrieval_mean"].to_numpy()[horizon] - best).mean()
    weighted_gap = np.abs(weighted["retrieval_mean"].to_numpy()[horizon] - best).mean()

    assert weighted_gap < uniform_gap


def test_dtw_metric_recovers_the_matched_episode():
    values, continuation = motif_series()
    out = RetrievalFeatureGenerator(window=WINDOW, k=1, metric="dtw").generate(
        build_frame(values, N_CONTEXT)
    )

    assert np.allclose(out["retrieval_0"].to_numpy()[N_CONTEXT:], continuation)


def test_dtw_distance_is_zero_for_identical_windows():
    generator = RetrievalFeatureGenerator(window=8, k=1, metric="dtw")
    window = np.linspace(0.0, 1.0, 16)

    assert generator._dtw_distance(window, window) == pytest.approx(0.0)


def test_rejects_unknown_metric():
    with pytest.raises(ValueError, match="unknown metric"):
        RetrievalFeatureGenerator(window=8, k=2, metric="cosine")


def test_rejects_unknown_weighting():
    with pytest.raises(ValueError, match="unknown weighting"):
        RetrievalFeatureGenerator(window=8, k=2, weighting="kernel")


def test_too_short_context_leaves_columns_empty():
    values = np.arange(20, dtype=float)
    out = RetrievalFeatureGenerator(window=32, k=2).generate(build_frame(values, 10))

    assert out["retrieval_0"].isna().all()


def test_rejects_interleaved_horizon_rows():
    values = np.arange(60, dtype=float)
    frame = build_frame(values, 40)
    frame["_is_train"] = np.arange(60) % 10 != 0

    with pytest.raises(ValueError, match="horizon rows must follow"):
        RetrievalFeatureGenerator(window=8, k=1).generate(frame)


def test_feature_transformer_integration():
    from tabpfn_time_series import TimeSeriesDataFrame
    from tabpfn_time_series.features.feature_transformer import FeatureTransformer

    values, continuation = motif_series()
    frame = build_frame(values, N_CONTEXT)
    train = TimeSeriesDataFrame(frame[frame["_is_train"]].drop(columns="_is_train"))
    test = TimeSeriesDataFrame(frame[~frame["_is_train"]].drop(columns="_is_train"))

    transformer = FeatureTransformer(
        [RetrievalFeatureGenerator(window=WINDOW, k=2)]
    )
    train_out, test_out = transformer.transform(train, test)

    assert "retrieval_0" in train_out.columns
    assert train_out["retrieval_0"].notna().any()
    assert np.allclose(test_out["retrieval_0"].to_numpy(), continuation)
