from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


def min_variance(cov: np.ndarray) -> np.ndarray:
    w = np.linalg.solve(cov, np.ones(len(cov)))
    return w / w.sum()


def mean_variance(mu: np.ndarray, cov: np.ndarray, gamma: float, budget: float | None = None):
    """argmax mu'w - gamma/2 w'Sw, optionally with sum(w) = budget. Closed form."""
    si_mu = np.linalg.solve(cov, mu)
    if budget is None:
        return si_mu / gamma
    si_1 = np.linalg.solve(cov, np.ones(len(mu)))
    nu = (si_mu.sum() - gamma * budget) / si_1.sum()
    return (si_mu - nu * si_1) / gamma


@dataclass
class Problem:
    """max mu'w - gamma/2 w'Sw - c'|w - w0| - eta' |w - w0|^1.5, with optional bounds.

    The linear term is spread and fees; the 3/2 power is the square-root impact law integrated over
    the trade."""

    mu: np.ndarray
    cov: np.ndarray
    gamma: float
    w0: np.ndarray
    linear: np.ndarray
    impact: np.ndarray | None = None
    max_weight: float | None = None
    dollar_neutral: bool = False
    gross: float | None = None

    def objective(self, w: np.ndarray) -> float:
        d = np.abs(w - self.w0)
        cost = self.linear @ d + (self.impact @ d**1.5 if self.impact is not None else 0.0)
        return float(self.mu @ w - 0.5 * self.gamma * w @ self.cov @ w - cost)

    def solve(self) -> np.ndarray:
        n = len(self.mu)
        w = cp.Variable(n)
        d = w - self.w0
        chol = np.linalg.cholesky(self.cov + 1e-14 * np.trace(self.cov) / n * np.eye(n))
        obj = self.mu @ w - 0.5 * self.gamma * cp.sum_squares(chol.T @ w)
        obj -= self.linear @ cp.abs(d)
        if self.impact is not None:
            obj -= self.impact @ cp.power(cp.abs(d), 1.5)
        cons = []
        if self.max_weight is not None:
            cons.append(cp.abs(w) <= self.max_weight)
        if self.dollar_neutral:
            cons.append(cp.sum(w) == 0)
        if self.gross is not None:
            cons.append(cp.norm1(w) <= self.gross)
        prob = cp.Problem(cp.Maximize(obj), cons)
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"portfolio problem: {prob.status}")
        return np.asarray(w.value)


def admm_l1(mu, cov, gamma, w0, c, rho: float | None = None, iters: int = 5000, tol: float = 1e-10):
    """The same problem with linear costs only, solved without a modelling layer: split w = z + w0,
    ridge step for w, soft threshold for z."""
    n = len(mu)
    rho = float(gamma * np.trace(cov) / n) if rho is None else rho
    k = np.linalg.inv(gamma * cov + rho * np.eye(n))
    z, u = np.zeros(n), np.zeros(n)
    w = w0.copy()
    for _ in range(iters):
        w = k @ (mu + rho * (z + w0 - u))
        v = w - w0 + u
        z_new = np.sign(v) * np.maximum(np.abs(v) - c / rho, 0)
        u += w - w0 - z_new
        done = np.abs(w - w0 - z_new).max() < tol and np.abs(z_new - z).max() < tol
        z = z_new
        if done:
            break
    return z + w0


def kkt_residual(p: Problem, w: np.ndarray, tol: float = 1e-7) -> float:
    """Distance of zero from the subdifferential, for problems without side constraints. Assets that
    trade must have zero marginal value net of cost; the rest must sit inside the no-trade band."""
    g = p.mu - p.gamma * p.cov @ w
    d = w - p.w0
    impact = 1.5 * p.impact * np.sqrt(np.abs(d)) if p.impact is not None else 0.0
    moved = np.abs(d) > tol
    r = np.where(
        moved, np.abs(g - np.sign(d) * (p.linear + impact)), np.maximum(np.abs(g) - p.linear, 0)
    )
    return float(r.max())


def min_cvar(returns: np.ndarray, alpha: float, mu_min: float | None = None, long_only=True):
    """Rockafellar-Uryasev: min over w, z of z + E[(-r'w - z)+] / (1 - alpha)."""
    t, n = returns.shape
    w, z = cp.Variable(n), cp.Variable()
    u = cp.Variable(t, nonneg=True)
    cons = [u >= -returns @ w - z, cp.sum(w) == 1]
    if long_only:
        cons.append(w >= 0)
    if mu_min is not None:
        cons.append(returns.mean(axis=0) @ w >= mu_min)
    prob = cp.Problem(cp.Minimize(z + cp.sum(u) / ((1 - alpha) * t)), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"CVaR problem: {prob.status}")
    return np.asarray(w.value), float(prob.value)
