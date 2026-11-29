from __future__ import annotations

import numpy as np

from alphaforge.validation.bootstrap import draw_indices


def holm(p: np.ndarray) -> np.ndarray:
    """Step-down Bonferroni: family-wise error control under any dependence."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """False discovery rate, valid under independence or positive dependence."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.minimum.accumulate(p[order] * m / np.arange(m, 0, -1))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out


def max_t(block_means: np.ndarray, n_draws: int = 2000, seed: int = 0, run: int = 2):
    """Romano-Wolf style step-down over the columns of per-block values, testing mean > 0.

    The joint bootstrap keeps the correlation between strategies, so fifty near-copies of one idea
    are not charged as fifty independent attempts. Returns (t statistics, adjusted p-values)."""
    x = np.asarray(block_means, float)
    n, m = x.shape
    rng = np.random.default_rng(seed)
    idx = draw_indices(n, n_draws, rng, run)
    mu = x.mean(axis=0)
    draws = x[idx].mean(axis=1)
    se = draws.std(axis=0, ddof=1)
    se = np.where(se > 0, se, np.inf)
    t = mu / se
    null = (draws - mu) / se
    order = np.argsort(t)[::-1]
    adj = np.empty(m)
    floor = 0.0
    for k in range(m):
        rest = order[k:]
        p = (1 + np.sum(null[:, rest].max(axis=1) >= t[order[k]])) / (n_draws + 1)
        floor = max(floor, p)
        adj[order[k]] = floor
    return t, adj
