"""Linear models written out. scikit-learn fits the same ones in the tests as a check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OLS:
    beta: np.ndarray  # intercept first
    cov: np.ndarray
    r2: float
    resid: np.ndarray

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def t(self) -> np.ndarray:
        return self.beta / self.se


def ols(x: np.ndarray, y: np.ndarray, hac_lags: int = 0) -> OLS:
    """Least squares with a heteroskedasticity-consistent covariance (White), or Newey-West with
    Bartlett weights 1 - l/(L+1) when `hac_lags` > 0."""
    x = np.column_stack([np.ones(len(y)), x])
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    e = y - x @ beta
    g = x * e[:, None]
    s = g.T @ g
    for lag in range(1, hac_lags + 1):
        c = g[lag:].T @ g[:-lag]
        s += (1 - lag / (hac_lags + 1)) * (c + c.T)
    n, k = x.shape
    cov = xtx_inv @ s @ xtx_inv * n / (n - k)
    tss = ((y - y.mean()) ** 2).sum()
    return OLS(beta, cov, 1 - (e @ e) / tss if tss > 0 else 0.0, e)


def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """argmin ||y - X b||^2 + lam ||b||^2, no intercept, columns assumed centred."""
    p = x.shape[1]
    return np.linalg.solve(x.T @ x + lam * np.eye(p), x.T @ y)


def lasso(
    x: np.ndarray, y: np.ndarray, lam: float, beta: np.ndarray | None = None, tol=1e-8, iters=2000
) -> np.ndarray:
    """argmin ||y - X b||^2 / (2n) + lam ||b||_1 by cyclic coordinate descent on the Gram matrix."""
    n, p = x.shape
    gram, xy = x.T @ x / n, x.T @ y / n
    b = np.zeros(p) if beta is None else beta.copy()
    d = np.diag(gram).copy()
    for _ in range(iters):
        biggest = 0.0
        for j in range(p):
            if d[j] == 0:
                continue
            rho = xy[j] - gram[j] @ b + d[j] * b[j]
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / d[j]
            biggest = max(biggest, abs(new - b[j]) * np.sqrt(d[j]))
            b[j] = new
        if biggest < tol:
            break
    return b


def logistic(x: np.ndarray, y: np.ndarray, lam: float = 0.0, iters: int = 50) -> np.ndarray:
    """Penalised log-likelihood by Newton's method (IRLS); intercept first and not penalised."""
    x = np.column_stack([np.ones(len(y)), x])
    b = np.zeros(x.shape[1])
    pen = lam * np.eye(len(b))
    pen[0, 0] = 0.0

    def loss(v):
        z = x @ v
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * v @ pen @ v

    cur = loss(b)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ b)))
        grad = x.T @ (p - y) + pen @ b
        h = (x * (p * (1 - p))[:, None]).T @ x + pen + 1e-10 * np.eye(len(b))
        step = np.linalg.solve(h, grad)
        scale = 1.0
        while loss(b - scale * step) > cur + 1e-12 and scale > 1e-8:
            scale /= 2
        b = b - scale * step
        new = loss(b)
        if cur - new < 1e-10 * (1 + abs(cur)):
            break
        cur = new
    return b


def pca(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, components [k, p] and explained variance ratio, from the SVD of centred data. Signs are
    fixed so that each component's largest loading is positive."""
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    v = vt[:k]
    v = v * np.sign(v[np.arange(k), np.abs(v).argmax(axis=1)])[:, None]
    return mean, v, (s**2 / (s**2).sum())[:k]
