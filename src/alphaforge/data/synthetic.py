"""Zero-intelligence order flow (Cont, Stoikov and Talreja, 2010) written as real ITCH 5.0 bytes.

Because the output is ITCH, tests and the demo exercise the same path as market data. An optional
latent drift tilts the side of market orders; with `signal=0` the side is a fair coin, though queue
imbalance still carries mechanical information about the next price move, as in any queue model.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphaforge.data.schema import OPEN_NS


@dataclass
class ZIConfig:
    symbols: tuple[str, ...] = ("SYNA", "SYNB")
    events: int = 40_000  # per symbol
    seconds: float = 1200.0
    seed: int = 1
    mid: int = 1_000_000
    tick: int = 100
    signal: float = 0.0  # 0..1, tilt of market order side by the latent state
    signal_tau: float = 5.0  # seconds
    levels: int = 12


def _frame(payload: bytes) -> bytes:
    return struct.pack(">H", len(payload)) + payload


def _head(kind: bytes, locate: int, ts: int) -> bytes:
    return kind + struct.pack(">HH", locate, 0) + ts.to_bytes(6, "big")


class _Book:
    def __init__(self, cfg: ZIConfig, rng: np.random.Generator, locate: int):
        self.cfg, self.rng, self.locate = cfg, rng, locate
        self.queues = {1: {}, -1: {}}  # side -> price -> list of [ref, size]
        self.n = {1: 0, -1: 0}

    def best(self, side: int) -> int:
        q = self.queues[side]
        return (max(q) if side > 0 else min(q)) if q else 0

    def add(self, ref, side, price, size):
        self.queues[side].setdefault(price, []).append([ref, size])
        self.n[side] += 1

    def drop(self, side, price, k):
        q = self.queues[side][price]
        ref, size = q.pop(k)
        self.n[side] -= 1
        if not q:
            del self.queues[side][price]
        return ref, size


def generate(path: Path, cfg: ZIConfig) -> dict:
    """Writes a BinaryFILE ITCH file and returns {'state': latent drift samples per symbol}."""
    rng = np.random.default_rng(cfg.seed)
    out: list[tuple[int, bytes]] = []
    pre = OPEN_NS - 10_000_000_000
    stream = [_frame(_head(b"S", 0, pre) + b"O")]
    ref = 1
    latent = {}
    for loc, symbol in enumerate(cfg.symbols, 1):
        name = symbol.encode().ljust(8)
        stream.append(
            _frame(_head(b"R", loc, pre) + name + b"QN" + struct.pack(">I", 100) + b"NC" + b"Z  P N1" + struct.pack(">I", 0) + b"N")
        )
        stream.append(_frame(_head(b"H", loc, pre) + name + b"T" + b" " + b"    "))
        book = _Book(cfg, rng, loc)

        def add(ts, side, price, size, book=book, name=name, loc=loc):
            nonlocal ref
            body = struct.pack(">Q", ref) + (b"B" if side > 0 else b"S")
            body += struct.pack(">I", size) + name + struct.pack(">I", price)
            out.append((ts, _head(b"A", loc, ts) + body))
            book.add(ref, side, price, size)
            ref += 1

        for k in range(1, cfg.levels + 1):
            for side in (1, -1):
                for _ in range(3):
                    add(pre + 1000, side, cfg.mid - side * k * cfg.tick, int(rng.integers(1, 6)) * 100)

        gaps = rng.exponential(size=cfg.events)
        times = OPEN_NS + 1_000_000 + np.cumsum(gaps / gaps.sum() * cfg.seconds * 1e9).astype(np.int64)
        u = rng.random((cfg.events, 4))
        geo = rng.geometric(0.45, cfg.events)
        lots = rng.integers(1, 6, cfg.events)
        noise = rng.standard_normal(cfg.events)
        x, prev, states = 0.0, times[0], np.empty(cfg.events)
        match = 1
        for i in range(cfg.events):
            ts = int(times[i])
            a = np.exp(-(ts - prev) / (cfg.signal_tau * 1e9))
            x = a * x + np.sqrt(max(0.0, 1 - a * a)) * noise[i]
            prev = ts
            states[i] = x
            kind = u[i, 0]
            side = 1 if u[i, 1] < 0.5 else -1
            if kind < 0.52 or min(book.n.values()) < 10:
                opp = book.best(-side)
                price = opp - side * int(geo[i]) * cfg.tick
                add(ts, side, price, int(lots[i]) * 100)
            elif kind < 0.90:
                # Cancel an order at random, weighted by level population near the touch.
                prices = sorted(book.queues[side], reverse=side > 0)
                price = prices[min(int(u[i, 2] ** 2 * len(prices)), len(prices) - 1)]
                q = book.queues[side][price]
                k = int(u[i, 3] * len(q))
                r, size = q[k]
                if size > 100 and u[i, 3] < 0.15:
                    q[k][1] -= 100
                    out.append((ts, _head(b"X", loc, ts) + struct.pack(">QI", r, 100)))
                else:
                    book.drop(side, price, k)
                    out.append((ts, _head(b"D", loc, ts) + struct.pack(">Q", r)))
            elif kind < 0.93:
                price = book.best(side)
                r, size = book.drop(side, price, 0)
                new_price = price - side * cfg.tick * int(1 + 2 * u[i, 2])
                out.append((ts, _head(b"U", loc, ts) + struct.pack(">QQII", r, ref, size, new_price)))
                book.add(ref, side, new_price, size)
                ref += 1
            else:
                tilt = cfg.signal * np.tanh(x)
                aggressor = 1 if u[i, 1] < 0.5 * (1 + tilt) else -1
                resting = -aggressor
                left = int(lots[i]) * 100
                while left and book.n[resting] > 1:
                    price = book.best(resting)
                    q = book.queues[resting][price]
                    r, size = q[0]
                    take = min(size, left)
                    out.append((ts, _head(b"E", loc, ts) + struct.pack(">QIQ", r, take, match)))
                    match += 1
                    left -= take
                    if take == size:
                        book.drop(resting, price, 0)
                    else:
                        q[0][1] -= take
        latent[symbol] = (times.copy(), states)
    out.sort(key=lambda p: p[0])
    last = out[-1][0]
    opening = _frame(_head(b"S", 0, OPEN_NS) + b"Q")
    closing = _frame(_head(b"S", 0, last + 1) + b"M")
    before = [m for t, m in out if t < OPEN_NS]
    after = [m for t, m in out if t >= OPEN_NS]
    stream += [_frame(m) for m in before] + [opening] + [_frame(m) for m in after] + [closing]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(stream))
    return {"state": latent}
