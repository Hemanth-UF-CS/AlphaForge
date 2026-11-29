"""Avellaneda-Stoikov (2008) and the exact solution of the same control problem with an inventory
cap (Gueant, Lehalle and Fernandez-Tapia, 2013). docs/mathematical-foundations.md has the derivation.

Mid: dS = sigma dW. Fills at distance d from mid arrive at rate A exp(-k d). Utility is CARA with
risk aversion gamma over terminal wealth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Market:
    sigma: float = 2.0
    a: float = 140.0
    k: float = 1.5
    horizon: float = 1.0


def reservation(s, q, gamma, sigma, tau):
    return s - q * gamma * sigma**2 * tau


def optimal_spread(gamma, sigma, k, tau):
    """Total spread of the first-order solution."""
    return gamma * sigma**2 * tau + 2 / gamma * np.log1p(gamma / k)


def as_quotes(q, tau, gamma, m: Market):
    """Bid and ask distances from mid."""
    half = optimal_spread(gamma, m.sigma, m.k, tau) / 2
    shift = q * gamma * m.sigma**2 * tau
    return half + shift, half - shift


@dataclass
class Exact:
    """v' = M v backwards from v(T) = 1, where the value function is
    u = -exp(-gamma (x + q s)) v_q(t)^(-gamma/k). M is tridiagonal:
    M_qq = k gamma sigma^2 q^2 / 2, off-diagonals -eta, eta = A (1 + gamma/k)^-(1 + k/gamma)."""

    gamma: float
    market: Market
    cap: int = 30

    def __post_init__(self):
        g, m = self.gamma, self.market
        q = np.arange(-self.cap, self.cap + 1)
        eta = m.a * (1 + g / m.k) ** (-(1 + m.k / g))
        self.matrix = np.diag(0.5 * m.k * g * m.sigma**2 * q.astype(float) ** 2)
        self.matrix -= eta * (np.eye(len(q), k=1) + np.eye(len(q), k=-1))
        self.q = q

    def v(self, tau: float) -> np.ndarray:
        return expm(-self.matrix * tau) @ np.ones(len(self.q))

    def quotes(self, tau: float) -> tuple[np.ndarray, np.ndarray]:
        """Bid and ask distances for every inventory; inf where the cap forbids the side."""
        logv = np.log(self.v(tau))
        base = np.log1p(self.gamma / self.market.k) / self.gamma
        bid = np.full(len(self.q), np.inf)
        ask = np.full(len(self.q), np.inf)
        bid[:-1] = (logv[:-1] - logv[1:]) / self.market.k + base
        ask[1:] = (logv[1:] - logv[:-1]) / self.market.k + base
        return bid, ask

    def table(self, steps: int) -> tuple[np.ndarray, np.ndarray]:
        dt = self.market.horizon / steps
        step = expm(-self.matrix * dt)
        v = np.ones(len(self.q))
        bids, asks = np.empty((steps, len(self.q))), np.empty((steps, len(self.q)))
        base = np.log1p(self.gamma / self.market.k) / self.gamma
        for i in range(steps - 1, -1, -1):
            v = step @ v
            lv = np.log(v)
            bids[i], asks[i] = np.inf, np.inf
            bids[i, :-1] = (lv[:-1] - lv[1:]) / self.market.k + base
            asks[i, 1:] = (lv[1:] - lv[:-1]) / self.market.k + base
            v_scale = v.max()
            v = v / v_scale  # quotes depend on ratios only
        return bids, asks


def simulate(
    market: Market, quote, n_paths: int, steps: int, seed: int = 0, cap: int = 10**9
) -> dict[str, np.ndarray]:
    """`quote(i, q)` maps step and inventories to (bid, ask) distances. At most one fill a side a
    step, with probability 1 - exp(-rate dt)."""
    rng = np.random.default_rng(seed)
    dt = market.horizon / steps
    s = np.zeros(n_paths)
    x = np.zeros(n_paths)
    q = np.zeros(n_paths, int)
    for i in range(steps):
        b, a = quote(i, q)
        pb = 1 - np.exp(-market.a * np.exp(-market.k * b) * dt)
        pa = 1 - np.exp(-market.a * np.exp(-market.k * a) * dt)
        hit = (rng.random(n_paths) < pb) & (q < cap)
        lift = (rng.random(n_paths) < pa) & (q > -cap)
        x += lift * (s + np.where(np.isfinite(a), a, 0)) - hit * (
            s - np.where(np.isfinite(b), b, 0)
        )
        q += hit.astype(int) - lift.astype(int)
        s += market.sigma * np.sqrt(dt) * np.where(rng.random(n_paths) < 0.5, 1, -1)
    return {"pnl": x + q * s, "q": q}


def strategies(gamma: float, m: Market, steps: int, cap: int = 30) -> dict:
    dt = m.horizon / steps
    ex_b, ex_a = Exact(gamma, m, cap).table(steps)

    def inventory(i, q):
        return as_quotes(q, m.horizon - i * dt, gamma, m)

    def symmetric(i, q):
        h = optimal_spread(gamma, m.sigma, m.k, m.horizon - i * dt) / 2
        return np.full(len(q), h), np.full(len(q), h)

    def exact(i, q):
        j = np.clip(q, -cap, cap) + cap
        return ex_b[i, j], ex_a[i, j]

    return {"avellaneda-stoikov": inventory, "exact": exact, "symmetric": symmetric}


def certainty_equivalent(pnl: np.ndarray, gamma: float) -> float:
    """-log E exp(-gamma X) / gamma, computed stably."""
    z = -gamma * pnl
    top = z.max()
    return float(-(top + np.log(np.mean(np.exp(z - top)))) / gamma)
