"""What a replay produced, in dollars and ticks."""

from __future__ import annotations

from typing import Any

import numpy as np

from alphaforge.data.schema import Events
from alphaforge.features import sampling

DOLLAR = 1e4


def drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    e = np.concatenate([[0.0], equity])
    return float((np.maximum.accumulate(e) - e).max())


def markouts(ev: Events, fills: dict[str, np.ndarray], horizons_ns) -> np.ndarray:
    """Signed mid move after each fill, ticks: negative means the fill was adversely selected."""
    t = fills["ts"]
    base = sampling.mid_at(ev, t)
    sign = np.sign(fills["qty"])
    return np.stack(
        [sign * (sampling.mid_at(ev, t + h) - base) / 100.0 for h in horizons_ns], axis=1
    )


def summary(ev: Events, res: dict[str, Any]) -> dict[str, float]:
    f = res["fills"]
    qty = np.abs(f["qty"]).astype(float)
    shares = qty.sum()
    equity = res["equity2"] / 2 / DOLLAR
    out = {
        "net_pnl": res["final_equity"] / DOLLAR,
        "fees": res["fees"] / DOLLAR,
        "shares": float(shares),
        "fills": len(qty),
        "orders": res["orders"],
        "fill_ratio": float(qty[f["decision"] >= 0].sum()) / res["requested"]
        if res["requested"]
        else 0.0,
        "max_drawdown": drawdown(equity),
        "turnover": float((qty * f["price"]).sum() / DOLLAR),
        "max_position": int(np.abs(res["position"]).max(initial=0)),
        "unliquidated": res["unliquidated"],
    }
    if shares:
        sign = np.sign(f["qty"])
        # Cost against the mid when the decision was made, and its two parts: what the mid did while
        # the order travelled, and what was paid over the mid on arrival.
        total = sign * (f["price"] - f["decision_mid2"] / 2) / 100.0
        delay = sign * (f["mid2"] - f["decision_mid2"]) / 2 / 100.0
        out["shortfall_ticks"] = float((total * qty).sum() / shares)
        out["delay_ticks"] = float((delay * qty).sum() / shares)
        out["spread_paid_ticks"] = out["shortfall_ticks"] - out["delay_ticks"]
        mo = markouts(ev, f, (1_000_000_000, 10_000_000_000))
        for j, name in enumerate(("markout_1s", "markout_10s")):
            ok = np.isfinite(mo[:, j])
            if ok.any():
                out[name] = float((mo[ok, j] * qty[ok]).sum() / qty[ok].sum())
    return out


def pnl_by_block(
    res: dict[str, Any], ts: np.ndarray, t0: int, t1: int, block_ns: int
) -> np.ndarray:
    """Marked P&L (dollars, after fees) per block of clock time; the closing trade lands in the last
    block. Sums to net P&L."""
    n = int((t1 - t0) // block_ns) + 1
    equity = res["equity2"] / 2 / DOLLAR
    out = np.zeros(n)
    k = np.clip((ts - t0) // block_ns, 0, n - 1).astype(int)
    np.add.at(out, k, np.diff(equity, prepend=0.0))
    if len(equity):
        out[k[-1]] += res["final_equity"] / DOLLAR - equity[-1]
    return out
