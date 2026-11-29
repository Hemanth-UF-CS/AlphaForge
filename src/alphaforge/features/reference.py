"""Plain Python definitions of everything the native engine computes. Slow on purpose: this is the
version to read and the one the others are tested against."""

from __future__ import annotations

from collections import deque

import numpy as np

from alphaforge import _core
from alphaforge.data.schema import Events

INCS = (
    "ofi1 ofi2 ofi3 ofi4 ofi5 signed_vol trade_vol add_vol cancel_vol cancel_skew "
    "dmid dmid2 dmid_ofi ofi_sq depth1 count"
).split()
CLOCK = tuple(_core.CLOCK_WINDOWS)
EVENT = tuple(_core.EVENT_WINDOWS)


def level_ofi(prev: tuple, cur: tuple) -> int:
    """Cont, Kukanov and Stoikov (2014), eq. 1, for one level (bid px, bid sz, ask px, ask sz)."""
    pb0, qb0, pa0, qa0 = prev
    pb1, qb1, pa1, qa1 = cur
    pa0, pa1 = pa0 or 2**31, pa1 or 2**31
    e = 0
    if pb1 >= pb0:
        e += qb1
    if pb1 <= pb0:
        e -= qb0
    if pa1 <= pa0:
        e -= qa1
    if pa1 >= pa0:
        e += qa0
    return e


def increments(ev: Events) -> list[list[int]]:
    rows = []
    prev = None
    last_mid2 = 0
    for i in range(len(ev["ts"])):
        levels = [
            tuple(int(ev[k][i, m]) for k in ("bid_px", "bid_sz", "ask_px", "ask_sz"))
            for m in range(5)
        ]
        r = dict.fromkeys(INCS, 0)
        if prev is not None:
            for m in range(5):
                r[f"ofi{m + 1}"] = level_ofi(prev[m], levels[m])
        prev = levels
        kind, side, size = chr(ev["type"][i]), int(ev["side"][i]), int(ev["size"][i])
        if kind == "A":
            r["add_vol"] = size
        elif kind in "XD":
            r["cancel_vol"], r["cancel_skew"] = size, side * size
        elif kind == "U":
            old = int(ev["old_size"][i])
            r["add_vol"], r["cancel_vol"], r["cancel_skew"] = size, old, side * old
        elif kind in "EC":
            r["signed_vol"], r["trade_vol"] = -side * size, size
        elif kind == "P":
            r["trade_vol"] = size
        bp, bs, ap, as_ = levels[0]
        if bp and ap:
            mid2 = bp + ap
            if last_mid2:
                d = mid2 - last_mid2
                r["dmid"], r["dmid2"], r["dmid_ofi"] = d, d * d, d * r["ofi1"]
            last_mid2 = mid2
            r["depth1"] = bs + as_
        r["ofi_sq"] = r["ofi1"] ** 2
        r["count"] = 1
        rows.append([r[k] for k in INCS])
    return rows


def window_sums(ev: Events) -> np.ndarray:
    """[n, windows, increments]: sums over (t - w, t], or over the last k events."""
    inc = increments(ev)
    ts = ev["ts"].tolist()
    out = np.zeros((len(ts), len(CLOCK) + len(EVENT), len(INCS)), np.int64)
    for w, span in enumerate(CLOCK):
        window: deque[int] = deque()
        for i, t in enumerate(ts):
            window.append(i)
            while ts[window[0]] <= t - span:
                window.popleft()
            for j in range(len(INCS)):
                out[i, w, j] = sum(inc[k][j] for k in window)
    for w, span in enumerate(EVENT, len(CLOCK)):
        for i in range(len(ts)):
            for j in range(len(INCS)):
                out[i, w, j] = sum(inc[k][j] for k in range(max(0, i - span + 1), i + 1))
    return out
