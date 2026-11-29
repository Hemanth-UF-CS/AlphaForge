"""The replay backtester in plain Python, written from docs/execution-model.md rather than from the
C++. Same inputs, same outputs, a few hundred times slower."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from alphaforge.data.schema import Events

TARGET, QUOTE = 0, 1
PESSIMISTIC, EXACT, OPTIMISTIC = 0, 1, 2

DEFAULTS: dict[str, Any] = {
    "latency_ns": 0, "tick": 100, "fee_take": 0, "fee_make": 0, "lot": 100, "max_lots": 1,
    "policy": TARGET, "queue": EXACT, "threshold": 0.0, "cost_mult": 0.0, "unc_mult": 0.0,
    "risk_aversion": 0.0, "slip_ticks": -1, "half_spread": 1.0, "skew": 0.0, "alpha_weight": 0.0,
    "max_drawdown": 0, "close_at_touch": 0,
}  # fmt: skip


def best_target(held: int, mu: float, cost: float, risk: float, max_lots: int) -> int:
    """argmax over q of q mu - cost * opened(q) - risk q^2, smallest move on ties, then buying."""
    candidates = sorted(range(-max_lots, max_lots + 1), key=lambda q: (abs(q - held), q < held))

    def utility(q):
        if (q >= 0) == (held >= 0):
            opened = max(0, abs(q) - abs(held))
        else:
            opened = abs(q)
        return q * mu - opened * cost - risk * float(q) * q

    best, pick = -math.inf, held
    for q in candidates:
        u = utility(q)
        if u > best:
            best, pick = u, q
    return pick


class Replay:
    def __init__(self, ev: Events, idx, mu, sigma, unc, config: dict[str, Any]):
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown backtest option {unknown}")
        self.c = {**DEFAULTS, **config}
        self.ev, self.idx = ev, [int(i) for i in idx]
        self.mu, self.sigma, self.unc = mu, sigma, unc
        self.i = -1
        self.cash = self.pos = self.mid2 = self.fees = self.filled = 0
        self.orders = self.requested = self.rejected = 0
        self.fills: list[tuple] = []
        self.equity2: list[int] = []
        self.position: list[int] = []
        self.taker = None
        self.quote = {1: None, -1: None}  # resting order by side
        self.change = {1: None, -1: None}  # quote change in flight
        self.eaten = {1: {}, -1: {}}
        self.busy, self.peak, self.dead = -(1 << 62), 0, False

    def book(self, side: int) -> list[tuple[int, int]]:
        name = "bid" if side > 0 else "ask"
        px, sz = self.ev[f"{name}_px"][self.i], self.ev[f"{name}_sz"][self.i]
        return [(int(p), int(s)) for p, s in zip(px, sz) if p > 0]

    def best(self, side: int) -> int:
        b = self.book(side)
        return b[0][0] if b else 0

    def run(self) -> dict[str, Any]:
        k = 0
        for i in range(len(self.ev["ts"])):
            if k == len(self.idx):
                break
            self.deliver(int(self.ev["ts"][i]))
            self.i = i
            self.market_event()
            if self.idx[k] == i:
                if not self.dead:
                    self.decide(k)
                self.equity2.append(2 * self.cash + self.pos * self.mid2)
                self.position.append(self.pos)
                k += 1
        self.flatten()
        final = self.cash
        if self.pos:
            total = 2 * self.cash + self.pos * self.mid2
            final = int(total / 2)
        names = "ts event decision mid2 decision_mid2 price qty maker fee".split()
        cols = list(zip(*self.fills)) or [()] * len(names)
        return {
            "fills": {n: np.array(c, np.int64) for n, c in zip(names, cols)},
            "equity2": np.array(self.equity2, np.int64),
            "position": np.array(self.position, np.int32),
            "cash": self.cash, "fees": self.fees, "final_equity": final,
            "orders": self.orders, "requested": self.requested, "filled": self.filled,
            "rejected": self.rejected, "killed": int(self.dead), "unliquidated": self.pos,
        }  # fmt: skip

    # ---- what the exchange does ---------------------------------------------------------------

    def deliver(self, now: int) -> None:
        if self.i < 0:
            return
        if self.taker and self.taker["at"] < now:
            t, self.taker = self.taker, None
            self.requested += abs(t["qty"])
            self.take(t["qty"], t["limit"], t["at"], t["k"], t["mid2"])
        for side in (1, -1):
            ch = self.change[side]
            if ch and ch["at"] < now:
                self.change[side] = None
                self.place(side, ch)

    def take(self, qty, limit, at, k, mid2) -> None:
        side = -1 if qty > 0 else 1  # the side of the book consumed
        left = abs(qty)
        for price, size in self.book(side):
            if left == 0:
                break
            if limit and ((price > limit) if qty > 0 else (price < limit)):
                break
            free = size - self.eaten[side].get(price, 0)
            if free <= 0:
                continue
            n = min(free, left)
            self.eaten[side][price] = self.eaten[side].get(price, 0) + n
            left -= n
            self.fill(at, n if qty > 0 else -n, price, False, k, mid2)

    def fill(self, at, qty, price, maker, k, mid2) -> None:
        fee = (self.c["fee_make"] if maker else self.c["fee_take"]) * abs(qty)
        self.cash -= qty * price + fee
        self.fees += fee
        self.pos += qty
        self.filled += abs(qty)
        self.fills.append((at, self.i, k, self.mid2, mid2, price, qty, int(maker), fee))

    def place(self, side, ch) -> None:
        self.quote[side] = None
        price = ch["price"]
        if price == 0:
            return
        other = self.best(-side)
        if other and (side * (price - other) >= 0):
            self.rejected += 1
            return
        self.orders += 1
        self.requested += self.c["lot"]
        self.quote[side] = {
            "price": price, "rem": self.c["lot"], "ahead": dict(self.book(side)).get(price, 0),
            "entry": int(self.ev["seq"][self.i]), "k": ch["k"], "mid2": ch["mid2"],
        }  # fmt: skip

    def maker_fill(self, side, size) -> None:
        q = self.quote[side]
        n = min(q["rem"], size)
        if n <= 0:
            return
        self.fill(int(self.ev["ts"][self.i]), side * n, q["price"], True, q["k"], q["mid2"])
        q["rem"] -= n
        if q["rem"] == 0:
            self.quote[side] = None

    def market_event(self) -> None:
        ev, i = self.ev, self.i
        b, a = self.best(1), self.best(-1)
        if b and a:
            self.mid2 = b + a
        kind, side = chr(ev["type"][i]), int(ev["side"][i])
        price, size = int(ev["price"][i]), int(ev["size"][i])
        old_price, old_size, entry = (int(ev[k][i]) for k in ("old_price", "old_size", "entry_seq"))
        if kind in "AU":
            self.eaten[1 if side > 0 else -1].pop(price, None)
        if self.c["policy"] != QUOTE:
            return
        for mine in (1, -1):
            q = self.quote[mine]
            if not q:
                continue
            if kind in "EC" and side == mine:
                at = old_price if kind == "C" else price
                if mine * (at - q["price"]) < 0:
                    self.maker_fill(mine, size)
                elif at == q["price"]:
                    self.traded(mine, size, entry)
            elif kind in "XD" and side == mine and price == q["price"]:
                self.cancelled(mine, size, entry)
            elif kind == "U" and side == mine and old_price == q["price"]:
                self.cancelled(mine, old_size, entry)
            if kind in "AU" and side == -mine and mine * (q["price"] - price) >= 0:
                self.maker_fill(mine, size)
            q = self.quote[mine]
            if q and self.c["queue"] == PESSIMISTIC:
                q["ahead"] = min(q["ahead"], dict(self.book(mine)).get(q["price"], 0))

    def traded(self, side, size, entry) -> None:
        q, model = self.quote[side], self.c["queue"]
        if model == OPTIMISTIC:
            self.maker_fill(side, size)
        elif model == EXACT:
            if entry <= q["entry"]:
                q["ahead"] = max(0, q["ahead"] - size)
            else:
                self.maker_fill(side, size)
        else:
            used = min(q["ahead"], size)
            q["ahead"] -= used
            self.maker_fill(side, size - used)

    def cancelled(self, side, size, entry) -> None:
        q = self.quote[side]
        if self.c["queue"] != PESSIMISTIC and entry <= q["entry"]:
            q["ahead"] = max(0, q["ahead"] - size)

    # ---- what the trader does -----------------------------------------------------------------

    def decide(self, k: int) -> None:
        b, a = self.best(1), self.best(-1)
        if not b or not a:
            return
        equity2 = 2 * self.cash + self.pos * self.mid2
        self.peak = max(self.peak, equity2)
        limit = self.c["max_drawdown"]
        if limit > 0 and self.peak - equity2 > 2 * limit:
            self.dead, self.taker = True, None
            self.quote = {1: None, -1: None}
            self.change = {1: None, -1: None}
            self.flatten()
            return
        now = int(self.ev["ts"][self.i])
        if self.c["policy"] == TARGET:
            self.decide_target(k, now, b, a)
        else:
            self.decide_quote(k, now, b, a)

    def decide_target(self, k, now, b, a) -> None:
        c = self.c
        if self.taker or now < self.busy:
            return
        mag = max(0.0, abs(self.mu[k]) - c["unc_mult"] * self.unc[k])
        strong = mag > c["threshold"]
        if not strong and (c["risk_aversion"] == 0.0 or self.pos == 0):
            return
        mu = math.copysign(mag, self.mu[k]) if strong else 0.0
        cost = max(
            0.0, c["cost_mult"] * 2.0 * (0.5 * (a - b) / c["tick"] + c["fee_take"] / c["tick"])
        )
        held = int(self.pos / c["lot"])
        target = best_target(
            held, mu, cost, c["risk_aversion"] * (self.sigma[k] * self.sigma[k]), c["max_lots"]
        )
        qty = target * c["lot"] - self.pos
        if qty == 0:
            return
        self.orders += 1
        limit = 0
        if c["slip_ticks"] >= 0:
            slip = c["slip_ticks"] * c["tick"]
            limit = a + slip if qty > 0 else max(1, b - slip)
        self.taker = {
            "at": now + c["latency_ns"],
            "qty": qty,
            "limit": limit,
            "k": k,
            "mid2": self.mid2,
        }
        self.busy = now + 2 * c["latency_ns"]

    def decide_quote(self, k, now, b, a) -> None:
        c, tick = self.c, self.c["tick"]
        lots = self.pos / c["lot"]
        centre = (
            0.5 * self.mid2 / tick
            + c["alpha_weight"] * self.mu[k]
            - c["skew"] * self.sigma[k] * self.sigma[k] * lots
        )
        bid = min(math.floor(centre - c["half_spread"]) * tick, a - tick)
        ask = max(math.ceil(centre + c["half_spread"]) * tick, b + tick)
        cap = c["max_lots"] * c["lot"]
        if self.pos >= cap:
            bid = 0
        if self.pos <= -cap:
            ask = 0
        for side, price in ((1, max(bid, 0)), (-1, ask)):
            if self.change[side]:
                continue
            q = self.quote[side]
            if (q["price"] if q else 0) != price:
                self.change[side] = {
                    "at": now + c["latency_ns"], "price": price, "k": k, "mid2": self.mid2,
                }  # fmt: skip

    def flatten(self) -> None:
        if not self.pos or self.i < 0:
            return
        touch = self.best(1 if self.pos > 0 else -1)
        if self.c["close_at_touch"] and touch:
            self.fill(int(self.ev["ts"][self.i]), -self.pos, touch, False, -1, self.mid2)
        else:
            self.take(-self.pos, 0, int(self.ev["ts"][self.i]), -1, self.mid2)


def backtest(ev, idx, mu, sigma, unc, config) -> dict[str, Any]:
    return Replay(ev, idx, mu, sigma, unc, config).run()
