"""Losses are positive numbers: VaR and CVaR of a P&L sample."""

from __future__ import annotations

import numpy as np
from scipy import stats


def historical_var(pnl: np.ndarray, alpha: float) -> float:
    """The ceil(alpha n)-th smallest loss."""
    loss = np.sort(-np.asarray(pnl))
    return float(loss[int(np.ceil(alpha * len(loss) - 1e-12)) - 1])


def historical_cvar(pnl: np.ndarray, alpha: float) -> float:
    """Expected shortfall with the fractional observation at the quantile handled exactly, equal to
    the Rockafellar-Uryasev minimum for this sample."""
    loss = -np.asarray(pnl)
    z = historical_var(pnl, alpha)
    return float(z + np.maximum(loss - z, 0).mean() / (1 - alpha))


def gaussian_var(mean: float, sd: float, alpha: float) -> float:
    return float(-mean + sd * stats.norm.ppf(alpha))


def gaussian_cvar(mean: float, sd: float, alpha: float) -> float:
    return float(-mean + sd * stats.norm.pdf(stats.norm.ppf(alpha)) / (1 - alpha))


def cornish_fisher_var(pnl: np.ndarray, alpha: float) -> float:
    s, k = stats.skew(pnl), stats.kurtosis(pnl)
    z = stats.norm.ppf(1 - alpha)
    zz = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return float(-(np.mean(pnl) + zz * np.std(pnl)))


def kupiec(breaches: np.ndarray, alpha: float) -> float:
    """p-value that the breach rate is 1 - alpha (likelihood ratio, one degree of freedom)."""
    n, x, p = len(breaches), int(np.sum(breaches)), 1 - alpha
    ph = x / n

    def ll(q):
        return (x * np.log(q) if x else 0.0) + ((n - x) * np.log(1 - q) if n - x else 0.0)

    return float(stats.chi2.sf(2 * (ll(ph) - ll(p)), 1))


def christoffersen(breaches: np.ndarray) -> float:
    """p-value that breaches are independent from one period to the next."""
    b = np.asarray(breaches).astype(int)
    n = np.zeros((2, 2))
    np.add.at(n, (b[:-1], b[1:]), 1)

    def ll(p, zero, one):
        return (zero * np.log(1 - p) if zero else 0.0) + (one * np.log(p) if one else 0.0)

    rows = n.sum(axis=1)
    if rows[1] == 0:
        return 1.0
    p0, p1 = n[0, 1] / rows[0], n[1, 1] / rows[1]
    p = n[:, 1].sum() / n.sum()
    lr = 2 * (
        ll(p0, n[0, 0], n[0, 1]) + ll(p1, n[1, 0], n[1, 1]) - ll(p, n[:, 0].sum(), n[:, 1].sum())
    )
    return float(stats.chi2.sf(max(lr, 0), 1))


def stress(weights: np.ndarray, cov: np.ndarray, scenarios: dict[str, dict]) -> dict[str, dict]:
    """Each scenario fixes the shocks of some assets (index -> return); the rest move by their
    conditional expectation given those shocks."""
    out = {}
    for name, shock in scenarios.items():
        k = np.array(list(shock))
        v = np.array(list(shock.values()))
        full = cov[:, k] @ np.linalg.solve(cov[np.ix_(k, k)], v)
        out[name] = {"pnl": float(weights @ full), "shocks": full}
    return out
