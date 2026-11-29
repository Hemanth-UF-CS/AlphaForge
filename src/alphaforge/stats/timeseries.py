from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


def acf(x: np.ndarray, lags: int) -> np.ndarray:
    x = x - x.mean()
    v = x @ x
    return np.array([1.0] + [(x[k:] @ x[:-k]) / v for k in range(1, lags + 1)])


def ljung_box(x: np.ndarray, lags: int) -> tuple[float, float]:
    n = len(x)
    r = acf(x, lags)[1:]
    q = n * (n + 2) * (r**2 / (n - np.arange(1, lags + 1))).sum()
    return float(q), float(stats.chi2.sf(q, lags))


def ar_fit(x: np.ndarray, p: int) -> np.ndarray:
    """Yule-Walker."""
    r = acf(x, p)
    idx = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    return np.linalg.solve(r[idx], r[1:])


def ewma_var(r: np.ndarray, half_life: float, init: float | None = None) -> np.ndarray:
    """One-step-ahead variance: element t uses returns up to t-1."""
    a = 0.5 ** (1.0 / half_life)
    out = np.empty(len(r))
    v = float(np.mean(r[:20] ** 2)) if init is None else init
    for i, x in enumerate(r):
        out[i] = v
        v = a * v + (1 - a) * x * x
    return out


@dataclass
class Garch:
    omega: float
    alpha: float
    beta: float
    loglik: float

    def variance(self, r: np.ndarray, v0: float) -> np.ndarray:
        v = np.empty(len(r))
        v[0] = v0
        for t in range(1, len(r)):
            v[t] = self.omega + self.alpha * r[t - 1] ** 2 + self.beta * v[t - 1]
        return v


def garch11(r: np.ndarray) -> Garch:
    """Gaussian quasi-maximum likelihood. Parametrised so that alpha + beta < 1 always holds."""
    s2 = float(r.var())

    def unpack(th):
        persist = 1 / (1 + np.exp(-th[0]))
        share = 1 / (1 + np.exp(-th[1]))
        a, b = persist * share, persist * (1 - share)
        return s2 * np.exp(th[2]) * (1 - persist), a, b

    def nll(th):
        om, a, b = unpack(th)
        v, total = s2, 0.0
        for x in r:
            total += np.log(v) + x * x / v
            v = om + a * x * x + b * v
        return 0.5 * total

    best = min(
        (
            optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4})
            for x0 in ([3.0, -2.5, 0.0], [1.0, -1.0, 0.0])
        ),
        key=lambda o: o.fun,
    )
    return Garch(*unpack(best.x), loglik=-best.fun)


@dataclass
class LocalLevel:
    """y_t = x_t + e_t, x_t = x_{t-1} + w_t: efficient price plus noise."""

    q: float  # var(w)
    r: float  # var(e)

    def filter(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Filtered means and variances, and the log-likelihood, from a diffuse start."""
        x, p = y[0], self.r
        m, v = np.empty(len(y)), np.empty(len(y))
        m[0], v[0] = x, p
        ll = 0.0
        for t in range(1, len(y)):
            p += self.q
            s = p + self.r
            innov = y[t] - x
            ll -= 0.5 * (np.log(2 * np.pi * s) + innov**2 / s)
            k = p / s
            x += k * innov
            p *= 1 - k
            m[t], v[t] = x, p
        return m, v, ll

    @staticmethod
    def fit(y: np.ndarray) -> LocalLevel:
        d = float(np.var(np.diff(y))) or 1.0

        def nll(th):
            return -LocalLevel(*np.exp(th)).filter(y)[2]

        o = optimize.minimize(nll, np.log([d / 2, d / 4]), method="Nelder-Mead")
        return LocalLevel(*np.exp(o.x))


def realized_vol(mid: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.diff(mid) ** 2)))


def two_scale_rv(p: np.ndarray, k: int) -> float:
    """Zhang, Mykland and Ait-Sahalia's estimator: subsampled realised variance minus the noise term
    estimated from the finest grid."""
    n = len(p) - 1
    avg = np.mean([np.sum(np.diff(p[i::k]) ** 2) for i in range(k)])
    nbar = (n - k + 1) / k
    return float(avg - nbar / n * np.sum(np.diff(p) ** 2))
