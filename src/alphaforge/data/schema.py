"""The in-memory event table and the checks every source has to pass.

An `Events` dict holds one symbol-day as NumPy columns with fixed dtypes. Prices are integers in
1e-4 dollars, level arrays are [n, 10] with price 0 for a level that does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alphaforge import _core

DEPTH: int = _core.DEPTH
OPEN_NS = 34_200_000_000_000  # 09:30
CONTINUOUS = 1
NON_PRINTABLE = 2
TYPES = b"AXDECUPQH"

DTYPES = {
    "ts": np.int64,
    "seq": np.int64,
    "ref": np.int64,
    "entry_seq": np.int64,
    "price": np.int32,
    "size": np.int64,
    "old_price": np.int32,
    "old_size": np.int64,
    "flags": np.uint32,
    "type": np.uint8,
    "side": np.int8,
}
LEVEL_DTYPES = {"bid_px": np.int32, "bid_sz": np.int64, "ask_px": np.int32, "ask_sz": np.int64}

Events = dict[str, np.ndarray]


class SchemaError(ValueError):
    pass


def empty(n: int) -> Events:
    ev = {k: np.zeros(n, t) for k, t in DTYPES.items()}
    ev |= {k: np.zeros((n, DEPTH), t) for k, t in LEVEL_DTYPES.items()}
    return ev


def take(ev: Events, sel) -> Events:
    return {k: np.ascontiguousarray(v[sel]) for k, v in ev.items()}


@dataclass
class Quality:
    rows: int
    crossed: int = 0
    locked: int = 0
    one_sided: int = 0
    counts: dict[str, int] = field(default_factory=dict)


def validate(ev: Events) -> Quality:
    """Raises on anything structurally impossible, and counts what is merely unusual."""
    for name, dtype in (DTYPES | LEVEL_DTYPES).items():
        if name not in ev:
            raise SchemaError(f"missing column {name}")
        if ev[name].dtype != dtype:
            raise SchemaError(f"{name}: dtype {ev[name].dtype}, expected {np.dtype(dtype)}")
        if not ev[name].flags.c_contiguous:
            raise SchemaError(f"{name}: not contiguous")
    n = len(ev["ts"])
    for name in DTYPES:
        if ev[name].shape != (n,):
            raise SchemaError(f"{name}: shape {ev[name].shape}")
    for name in LEVEL_DTYPES:
        if ev[name].shape != (n, DEPTH):
            raise SchemaError(f"{name}: shape {ev[name].shape}")
    if n == 0:
        return Quality(0)
    if (np.diff(ev["ts"]) < 0).any():
        raise SchemaError("timestamps go backwards")
    if (np.diff(ev["seq"]) <= 0).any():
        raise SchemaError("sequence numbers are not increasing")
    if not np.isin(ev["type"], np.frombuffer(TYPES, np.uint8)).all():
        raise SchemaError("unknown event type")
    if not np.isin(ev["side"], (-1, 0, 1)).all():
        raise SchemaError("side out of range")
    if (ev["size"] < 0).any() or (ev["old_size"] < 0).any():
        raise SchemaError("negative size")
    for px, sz, sign in (("bid_px", "bid_sz", -1), ("ask_px", "ask_sz", 1)):
        p, s = ev[px], ev[sz]
        if ((p > 0) != (s > 0)).any():
            raise SchemaError(f"{px}: price and size disagree about which levels exist")
        present = p > 0
        if (present[:, 1:] & ~present[:, :-1]).any():
            raise SchemaError(f"{px}: gap in levels")
        both = present[:, 1:]
        if (both & (sign * (p[:, 1:] - p[:, :-1]) <= 0)).any():
            raise SchemaError(f"{px}: levels out of order")
    b, a = ev["bid_px"][:, 0], ev["ask_px"][:, 0]
    two = (b > 0) & (a > 0)
    types, counts = np.unique(ev["type"], return_counts=True)
    return Quality(
        rows=n,
        crossed=int((two & (b > a)).sum()),
        locked=int((two & (b == a)).sum()),
        one_sided=int((~two).sum()),
        counts={chr(t): int(c) for t, c in zip(types, counts)},
    )


def mid2(ev: Events) -> np.ndarray:
    """Bid plus ask in 1e-4 dollars, 0 where the book is one-sided."""
    b, a = ev["bid_px"][:, 0].astype(np.int64), ev["ask_px"][:, 0].astype(np.int64)
    return np.where((b > 0) & (a > 0), a + b, 0)
