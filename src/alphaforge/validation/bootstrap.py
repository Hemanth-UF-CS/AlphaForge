"""Inference for dependent data.

Neighbouring rows share most of their label, and rows of different symbols at the same moment share
the market. So the resampling unit is a block of clock time with every symbol in it. Statistics that
are functions of sums are computed from per-block sums, which makes thousands of draws cheap.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    estimate: float
    lo: float
    hi: float
    se: float
    p: float  # two-sided, for a true value of zero
    blocks: int

    def row(self) -> dict:
        return {k: float(getattr(self, k)) for k in ("estimate", "lo", "hi", "se", "p")} | {
            "blocks": self.blocks
        }


def block_ids(ts: np.ndarray, block_ns: int) -> np.ndarray:
    _, inv = np.unique((ts - ts.min()) // block_ns, return_inverse=True)
    return inv


def block_sums(ids: np.ndarray, cols: np.ndarray) -> np.ndarray:
    cols = np.asarray(cols, float).reshape(len(ids), -1)
    out = np.zeros((ids.max() + 1, cols.shape[1]))
    np.add.at(out, ids, cols)
    return out


def draw_indices(n_blocks: int, n_draws: int, rng: np.random.Generator, run: int = 1) -> np.ndarray:
    """Circular bootstrap over blocks: `run` consecutive blocks stay together, which covers
    dependence that outlasts one block."""
    k = int(np.ceil(n_blocks / run))
    starts = rng.integers(0, n_blocks, (n_draws, k))
    idx = (starts[:, :, None] + np.arange(run)) % n_blocks
    return idx.reshape(n_draws, -1)[:, :n_blocks]


def bootstrap(
    sums: np.ndarray,
    statistic: Callable[[np.ndarray], np.ndarray],
    n_draws: int = 2000,
    seed: int = 0,
    run: int = 2,
    level: float = 0.95,
) -> Interval:
    """`statistic` maps [..., columns] of summed columns to [...]. Percentile interval, and a
    p-value from the draws recentred on the estimate."""
    rng = np.random.default_rng(seed)
    idx = draw_indices(len(sums), n_draws, rng, run)
    draws = statistic(sums[idx].sum(axis=1))
    est = float(statistic(sums.sum(axis=0)))
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a])
    p = (1 + np.sum(np.abs(draws - est) >= abs(est))) / (n_draws + 1)
    return Interval(est, float(lo), float(hi), float(draws.std(ddof=1)), float(p), len(sums))


def _safe(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, float)), where=np.asarray(b) > 0)


def corr_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x, y, x * x, y * y, x * y])


def corr_stat(s: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = np.moveaxis(s, -1, 0)
    cov = sxy - sx * sy / n
    return _safe(cov, np.sqrt(np.maximum((sxx - sx**2 / n) * (syy - sy**2 / n), 0)))


def r2_columns(y: np.ndarray, pred: np.ndarray, base: np.ndarray | float = 0.0) -> np.ndarray:
    return np.column_stack([(y - pred) ** 2, (y - base) ** 2])


def r2_stat(s: np.ndarray) -> np.ndarray:
    """Out-of-sample R^2 against a benchmark forecast, zero unless told otherwise."""
    return 1 - _safe(s[..., 0], s[..., 1])


def mean_columns(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x])


def mean_stat(s: np.ndarray) -> np.ndarray:
    return _safe(s[..., 1], s[..., 0])


def ic(ts, x, y, block_ns, **kw) -> Interval:
    return bootstrap(block_sums(block_ids(ts, block_ns), corr_columns(x, y)), corr_stat, **kw)


def oos_r2(ts, y, pred, block_ns, **kw) -> Interval:
    return bootstrap(block_sums(block_ids(ts, block_ns), r2_columns(y, pred)), r2_stat, **kw)


def mean(ts, x, block_ns, **kw) -> Interval:
    return bootstrap(block_sums(block_ids(ts, block_ns), mean_columns(x)), mean_stat, **kw)


def total(ts, x, block_ns, t0=None, t1=None, **kw) -> Interval:
    """Sum of x over a fixed span of blocks, counting blocks where nothing happened."""
    t0 = ts.min() if t0 is None else t0
    t1 = ts.max() if t1 is None else t1
    n = int((t1 - t0) // block_ns) + 1
    s = np.zeros((n, 1))
    np.add.at(s, ((ts - t0) // block_ns).astype(int), np.asarray(x, float).reshape(-1, 1))
    return bootstrap(s, lambda v: v[..., 0], **kw)


def diebold_mariano(ts, loss_a, loss_b, block_ns, **kw) -> Interval:
    """Mean of loss_b - loss_a per row, positive when a is better, with block inference in place of
    the usual HAC variance."""
    return mean(ts, np.asarray(loss_b) - np.asarray(loss_a), block_ns, **kw)
