"""Top-k analogue segments as feature columns for TabPFN-TS."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd

from .feature_generator_base import FeatureGenerator

__all__ = ["RetrievalFeatureGenerator"]

Metric = Literal["pearson", "euclidean", "dtw"]
Normalization = Literal["level", "zscore"]
Organization = Literal["aligned", "aggregate"]
Weighting = Literal["uniform", "similarity"]

AGGREGATE_STATS = ("mean", "median", "q10", "q90")


class RetrievalFeatureGenerator(FeatureGenerator):
    """Append the top-k historical segments that resemble the query window.

    TabPFN-TS is a direct multi-step forecaster: horizon rows carry calendar and
    Fourier features only, so the target's own lags -- the most local signal there
    is -- are unavailable exactly where they are needed. Earlier segments of the
    same series do have a legal value for every horizon offset, and this generator
    adds those values as feature columns.

    With the series' last context row at position ``anchor``, a matched segment
    ending at position ``e`` contributes, for the row at position ``p``, the value
    ``values[e + (p - anchor)]`` rescaled to the query window's level. Horizon rows
    (``p > anchor``) therefore read the analogue's continuation; context rows read
    the same relative offset, which is what makes the column vary over the context
    and lets TabPFN's in-context regression learn how much to trust it.

    Matched segments must end at least ``horizon`` steps before ``anchor``, so a
    column can never read a value at or after the forecast origin.

    With ``organization="aggregate"`` the k aligned columns are collapsed into four
    statistics. ``weighting="uniform"`` treats every analogue alike;
    ``weighting="similarity"`` weights them by their match score, so a weak match
    cannot drag the aggregate away from the strongest one.
    """

    def __init__(
        self,
        window: int = 96,
        k: int = 5,
        *,
        metric: Metric = "pearson",
        normalization: Normalization = "level",
        organization: Organization = "aligned",
        weighting: Weighting = "uniform",
        min_gap: int | None = None,
        similarity_floor: float | None = None,
        include_similarity: bool = False,
        prefix: str = "retrieval",
        target_column: str = "target",
    ) -> None:
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if metric not in ("pearson", "euclidean", "dtw"):
            raise ValueError(f"unknown metric {metric!r}")
        if normalization not in ("level", "zscore"):
            raise ValueError(f"unknown normalization {normalization!r}")
        if organization not in ("aligned", "aggregate"):
            raise ValueError(f"unknown organization {organization!r}")
        if weighting not in ("uniform", "similarity"):
            raise ValueError(f"unknown weighting {weighting!r}")
        if min_gap is not None and min_gap < 1:
            raise ValueError(f"min_gap must be >= 1, got {min_gap}")

        self.window = window
        self.k = k
        self.metric = metric
        self.normalization = normalization
        self.organization = organization
        self.weighting = weighting
        self.min_gap = min_gap
        self.similarity_floor = similarity_floor
        self.include_similarity = include_similarity
        self.prefix = prefix
        self.target_column = target_column

    def column_names(self) -> list[str]:
        """Names of the columns this generator adds, in output order."""
        if self.organization == "aligned":
            names = [f"{self.prefix}_{rank}" for rank in range(self.k)]
        else:
            names = [f"{self.prefix}_{stat}" for stat in AGGREGATE_STATS]
        if self.include_similarity:
            names += [f"{self.prefix}_sim_{rank}" for rank in range(self.k)]
        return names

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        target = df[self.target_column].to_numpy(dtype=np.float64)
        if "_is_train" in df.columns:
            is_train = df["_is_train"].to_numpy(dtype=bool)
        else:
            is_train = np.ones(len(df), dtype=bool)
        timestamps = df.index.get_level_values("timestamp").to_numpy()

        columns = {
            name: np.full(len(df), np.nan, dtype=np.float32)
            for name in self.column_names()
        }

        grouped = df.groupby(level="item_id", sort=False)
        for item_id, positions in grouped.indices.items():
            order = np.argsort(timestamps[positions], kind="stable")
            positions = positions[order]
            series_columns = self._series_columns(
                target[positions], is_train[positions], item_id
            )
            for name, values in series_columns.items():
                columns[name][positions] = values.astype(np.float32)

        for name, values in columns.items():
            df[name] = values
        return df

    def select_segments(
        self, values: np.ndarray, n_context: int, horizon: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """End positions and similarity scores of the selected segments.

        Exposed for the retrieval-metric comparisons: both the choice and the score
        are what those analyses vary.
        """
        match = self._match(np.asarray(values, dtype=np.float64), n_context, horizon)
        return match["idx"] + self.window - 1, match["scores"]

    def _series_columns(
        self, values: np.ndarray, is_train: np.ndarray, item_id: object
    ) -> dict[str, np.ndarray]:
        n = len(values)
        n_context = int(is_train.sum())
        horizon = n - n_context
        columns = {name: np.full(n, np.nan) for name in self.column_names()}

        if horizon < 1 or n_context < self.window + 1:
            return columns
        if not is_train[:n_context].all() or is_train[n_context:].any():
            raise ValueError(
                f"item_id={item_id!r}: horizon rows must follow all context rows "
                "within a series (expected a prefix of context rows)."
            )

        match = self._match(values, n_context, horizon)
        if len(match["idx"]) == 0:
            return columns

        anchor = n_context - 1
        relative = np.arange(n) - anchor
        aligned = []
        for segment_index in match["idx"]:
            segment_end = int(segment_index) + self.window - 1
            source = segment_end + relative
            valid = (source >= 0) & (source < n_context)
            column = np.full(n, np.nan)
            if valid.any():
                column[valid] = self._to_query_level(
                    values[source[valid]], segment_index, match
                )
            aligned.append(column)

        if self.organization == "aligned":
            for rank, column in enumerate(aligned):
                columns[f"{self.prefix}_{rank}"] = column
        elif aligned:
            matrix = np.vstack(aligned)
            columns.update(self._aggregate_columns(matrix, match["scores"]))

        if self.include_similarity:
            for rank, score in enumerate(match["scores"]):
                columns[f"{self.prefix}_sim_{rank}"] = np.full(n, float(score))

        return columns

    def _aggregate_columns(
        self, matrix: np.ndarray, scores: np.ndarray
    ) -> dict[str, np.ndarray]:
        names = [f"{self.prefix}_{stat}" for stat in AGGREGATE_STATS]

        if self.weighting == "uniform":
            with warnings.catch_warnings():
                # Rows before the earliest matched segment are all-NaN by design.
                warnings.simplefilter("ignore", RuntimeWarning)
                return dict(
                    zip(
                        names,
                        (
                            np.nanmean(matrix, axis=0),
                            np.nanmedian(matrix, axis=0),
                            np.nanquantile(matrix, 0.1, axis=0),
                            np.nanquantile(matrix, 0.9, axis=0),
                        ),
                    )
                )

        # Negative correlations carry no analogue information; drop them rather
        # than letting them cancel a good match out.
        weights = np.clip(np.asarray(scores, dtype=float), 0.0, None)
        if weights.sum() <= 1e-12:
            weights = np.ones_like(weights)
        weights = weights / weights.sum()

        valid = ~np.isnan(matrix)
        weighted = np.where(valid, weights[:, None], 0.0)
        denominator = weighted.sum(axis=0)
        numerator = np.sum(np.where(valid, matrix, 0.0) * weighted, axis=0)
        mean = np.divide(
            numerator,
            denominator,
            out=np.full(matrix.shape[1], np.nan),
            where=denominator > 0,
        )

        return {
            names[0]: mean,
            names[1]: self._weighted_quantile(matrix, weights, 0.5),
            names[2]: self._weighted_quantile(matrix, weights, 0.1),
            names[3]: self._weighted_quantile(matrix, weights, 0.9),
        }

    @staticmethod
    def _weighted_quantile(
        matrix: np.ndarray, weights: np.ndarray, q: float
    ) -> np.ndarray:
        # Ascending sort puts NaN last, so the leading entries carry all the mass.
        order = np.argsort(matrix, axis=0, kind="stable")
        sorted_values = np.take_along_axis(matrix, order, axis=0)
        valid = ~np.isnan(sorted_values)
        cumulative = np.cumsum(np.where(valid, weights[:, None], 0.0), axis=0)
        hits = cumulative >= q * cumulative[-1]
        any_hit = hits.any(axis=0)
        index = np.argmax(hits, axis=0)
        index = np.where(any_hit, index, len(weights) - 1)
        picked = np.take_along_axis(sorted_values, index[None, :], axis=0)[0]
        return np.where(any_hit, picked, np.nan)

    def _match(
        self, values: np.ndarray, n_context: int, horizon: int
    ) -> dict[str, object]:
        window = self.window
        last_end = n_context - 1 - horizon
        n_segments = last_end - window + 1
        if n_segments <= 0:
            return {
                "idx": np.empty(0, dtype=int),
                "scores": np.empty(0),
                "mean_segment": None,
                "std_segment": None,
                "mean_query": 0.0,
                "std_query": 1.0,
            }

        context = values[:n_context]
        segments = np.lib.stride_tricks.sliding_window_view(context, window)[
            :n_segments
        ]
        mean_segment = segments.mean(axis=1)
        std_segment = segments.std(axis=1)
        std_segment[std_segment < 1e-12] = 1.0

        query = context[n_context - window :]
        mean_query = float(query.mean())
        std_query = float(query.std())
        if std_query < 1e-12:
            std_query = 1.0

        if self.normalization == "zscore":
            normalized_segments = (segments - mean_segment[:, None]) / std_segment[
                :, None
            ]
            normalized_query = (query - mean_query) / std_query
        else:
            normalized_segments = segments - mean_segment[:, None]
            normalized_query = query - mean_query

        # Plain sums rather than BLAS: Accelerate raises spurious FPE warnings for
        # matmul/norm on some inputs, and these windows are small enough not to care.
        if self.metric == "pearson":
            segment_norm = np.sqrt(np.sum(normalized_segments * normalized_segments, axis=1))
            segment_norm[segment_norm < 1e-12] = 1.0
            query_norm = max(float(np.sqrt(np.sum(normalized_query * normalized_query))), 1e-12)
            dot = np.sum(normalized_segments * normalized_query, axis=1)
            scores = dot / (segment_norm * query_norm)
        elif self.metric == "dtw":
            scores = -np.asarray(
                [
                    self._dtw_distance(normalized_query, segment)
                    for segment in normalized_segments
                ]
            )
        else:
            difference = normalized_segments - normalized_query
            scores = -np.sqrt(np.sum(difference * difference, axis=1))

        idx = self._select(scores)
        return {
            "idx": idx,
            "scores": scores[idx],
            "mean_segment": mean_segment,
            "std_segment": std_segment,
            "mean_query": mean_query,
            "std_query": std_query,
        }

    def _dtw_distance(self, query: np.ndarray, segment: np.ndarray) -> float:
        """Sakoe-Chiba banded DTW distance, averaged over the alignment path.

        A narrow band keeps the cost at O(window * band) per segment; unconstrained
        DTW lets any timestep match any other, which for seasonal windows erases
        exactly the phase lag the retrieval is supposed to measure.
        """
        n = len(query)
        band = max(2, n // 10)
        previous = np.full(n + 1, np.inf)
        previous[0] = 0.0
        for i in range(1, n + 1):
            current = np.full(n + 1, np.inf)
            low = max(1, i - band)
            high = min(n, i + band)
            for j in range(low, high + 1):
                cost = abs(segment[j - 1] - query[i - 1])
                current[j] = cost + min(previous[j], previous[j - 1], current[j - 1])
            previous = current
        distance = float(previous[n])
        return distance / n if np.isfinite(distance) else np.inf

    def _select(self, scores: np.ndarray) -> np.ndarray:
        # Adjacent segments overlap almost completely, so a plain top-k would return
        # k near-copies of one episode. Non-maximum suppression keeps the matches
        # at least `min_gap` (default: one window) apart.
        gap = self.window if self.min_gap is None else self.min_gap
        chosen: list[int] = []
        for index in np.argsort(-scores, kind="stable"):
            score = float(scores[index])
            if self.similarity_floor is not None and score < self.similarity_floor:
                break
            if not chosen or min(abs(int(index) - other) for other in chosen) >= gap:
                chosen.append(int(index))
                if len(chosen) == self.k:
                    break
        return np.asarray(chosen, dtype=int)

    def _to_query_level(
        self, source_values: np.ndarray, segment_index: int, match: dict
    ) -> np.ndarray:
        mean_segment = match["mean_segment"][segment_index]
        if self.normalization == "zscore":
            scale = match["std_query"] / match["std_segment"][segment_index]
            return (source_values - mean_segment) * scale + match["mean_query"]
        return source_values - mean_segment + match["mean_query"]
