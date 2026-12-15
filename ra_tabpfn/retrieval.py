"""Numerical components of the frozen hourly RA method. Fit from a pre-test prefix."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

N = 2304


@dataclass(frozen=True)
class Task:
    name: str
    h: int
    window: int = 24
    block: int = 24
    context: int = 2304
    stride: int = 96

    @property
    def season(self):
        return 168 if self.window == 24 else self.window


def template(x, period, h):
    cycles = min(4, len(x) // period)
    past = x[-cycles * period:].reshape(cycles, period)
    return np.resize(np.median(past, axis=0), h)


def scale_of(x, window):
    return max(np.abs(x[window:] - x[:-window]).mean(), 1e-8)


def pool(x, task):
    # During fitting the protocol selects candidates by 24-hour Pearson correlation.
    w, h = task.window, task.h
    seg = sliding_window_view(x, w)[: len(x) - h - w]
    query = x[-w:]
    z = seg - seg.mean(axis=1, keepdims=True)
    q = query - query.mean()
    norm = np.sqrt(np.sum(z * z, axis=1))
    norm[norm < 1e-12] = 1.0
    sim = (z * q).sum(axis=1) / (norm * max(float(np.sqrt(np.sum(q * q))), 1e-12))
    starts = select(sim)
    if len(starts) != 5 or np.max(starts) + w + h >= len(x):
        raise ValueError("Insufficient historical neighbours")
    segments = x[starts[:, None] + np.arange(w)]
    centered = segments - segments.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1) * np.linalg.norm(query - query.mean())
    corr = (centered * (query - query.mean())).sum(axis=1) / np.maximum(norms, 1e-12)
    paths = (
        x[starts[:, None] + w + np.arange(h)]
        - segments.mean(axis=1, keepdims=True)
        + query.mean()
    )
    return starts, corr, paths


def design(x, task):
    starts, corr, paths = pool(x, task)
    k = len(paths)
    w, h, block = task.window, task.h, task.block
    scale = scale_of(x, w)
    weekly = template(x, task.season, h)
    daily = np.resize(x[-w:], h)
    med = np.median(paths, axis=0)
    cubes = paths.reshape(k, -1, block)

    def distance(reference):
        return np.abs(cubes - reference.reshape(1, -1, block)).mean(axis=2) / scale

    gap = len(x) - starts - w
    features = np.broadcast_arrays(
        corr[:, None],
        np.cos(2 * np.pi * gap[:, None] / w),
        np.cos(2 * np.pi * gap[:, None] / task.season),
        distance(weekly),
        distance(daily),
        distance(med),
        np.abs(cubes.mean(axis=2) - x[-w:].mean()) / scale,
        np.abs(cubes.std(axis=2) - x[-w:].std()) / scale,
    )
    features = np.stack(features, axis=-1)
    features -= features.mean(axis=0, keepdims=True)
    return features, cubes, starts


def fit(prefix, task):
    """Fit one model on labels ending before the fixed exclusion interval."""
    ends = np.arange(len(prefix) - task.h, task.context - 1, -task.stride)[:48][::-1]
    if len(ends) == 0:
        raise ValueError("Need at least 2304 + 13*H rows at the first origin")
    values = prefix.ffill().to_numpy()
    if not np.isfinite(values[ends[0] - task.context :]).all():
        raise ValueError("Insufficient observed history for fitting")
    features, targets = [], []
    for end in ends:
        x = values[end - task.context : end]
        X, paths, _ = design(x, task)
        y = prefix.iloc[end : end + task.h].to_numpy().reshape(-1, task.block)
        valid = np.isfinite(y).any(axis=1)
        loss = np.nanmean(np.abs(paths[:, valid] - y[valid]), axis=2)
        relative = (loss - loss.mean(axis=0)) / np.maximum(loss.std(axis=0), 1e-8)
        features.append(X[:, valid].reshape(-1, X.shape[-1]))
        targets.append(relative.ravel())
    X, y = np.vstack(features), np.concatenate(targets)
    if not len(y):
        raise ValueError("No usable training labels in the pre-test prefix")
    scale = np.maximum(X.std(axis=0), 1e-8)
    Z = X / scale
    gram = np.einsum("ij,ik->jk", Z, Z)
    rhs = np.einsum("ij,i->j", Z, y)
    beta = np.linalg.solve(gram + 0.1 * len(y) * np.eye(Z.shape[1]), rhs) / scale
    if ends[-1] + task.h > len(prefix) or not np.isfinite(beta).all():
        raise RuntimeError("Invalid ranker fit")
    return beta, int(ends[0]), int(ends[-1] + task.h), len(ends)


def select(scores):
    """Keep up to five maxima with at least 24 hours between endpoints."""
    scores = scores.copy()
    chosen = []
    for _ in range(5):
        j = int(np.argmax(scores))
        if not np.isfinite(scores[j]):
            break
        chosen.append(j)
        scores[max(0, j - 23) : j + 24] = -np.inf
    return np.array(chosen, dtype=int)


def moments(x, w):
    segments = sliding_window_view(x, w)
    means = segments.mean(axis=1)
    centered = segments - means[:, None]
    norms = np.sqrt(np.sum(centered * centered, axis=1))
    norms[norms < 1e-12] = 1
    return centered, means, norms


def context(x):
    """Build causal one-step entries, never reaching the target row."""
    result = np.full(len(x), np.nan)
    centered, means, norms = moments(x, 24)
    for row in range(26, len(x)):
        q = row - 24
        similarity = np.einsum("ij,j->i", centered[: q - 1], centered[q]) / (
            norms[: q - 1] * norms[q]
        )
        neighbors = select(similarity)
        result[row] = np.median(x[neighbors + 24] - means[neighbors] + means[q])
    return result


def queries(x, h, beta):
    """Retrieve complete multiscale continuations and weight by forecast day."""
    if len(x) != N or not np.isfinite(x).all():
        raise ValueError("Expected a complete forecast context")
    ends = np.arange(720, N - h)
    scores = []
    for width in (24, 168, 720):
        z, _, norms = moments(x, width)
        corr = np.einsum("ij,j->i", z, z[-1]) / (norms * norms[-1])
        scores.append(corr[ends - width])
    keep = select(np.mean(scores, axis=0))
    stops = ends[keep]
    if len(stops) != 5 or not (stops + h < N).all():
        raise ValueError("Insufficient complete historical continuations")
    query = x[-24:]
    past = x[stops[:, None] + np.arange(-24, 0)]
    aligned = x[stops[:, None] + np.arange(h)] - past.mean(axis=1, keepdims=True)
    paths = (aligned + query.mean()).reshape(5, -1, 24)
    season = template(x, 168, h)
    scale = scale_of(x, 24)

    def gap(reference):
        return np.abs(paths - reference.reshape(1, -1, 24)).mean(axis=2) / scale

    distances = N - stops
    features = np.broadcast_arrays(
        scores[0][keep, None],
        np.cos(2 * np.pi * distances[:, None] / 24),
        np.cos(2 * np.pi * distances[:, None] / 168),
        gap(season),
        gap(np.resize(query, h)),
        gap(np.median(paths, axis=0)),
        np.abs(paths.mean(axis=2) - query.mean()) / scale,
        np.abs(paths.std(axis=2) - query.std()) / scale,
    )
    features = np.stack(features, axis=-1)
    cost = np.einsum("ijk,k->ij", features - features.mean(axis=0, keepdims=True), beta)
    w = np.exp(cost.min(axis=0) - cost)
    w /= w.sum(axis=0)
    return (paths * w[:, :, None]).sum(axis=0).ravel(), season, stops
